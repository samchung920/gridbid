"""Aggregate runs into a leaderboard and poster figures.

Usage: uv run python scripts/leaderboard.py --tag main [--tag baselines ...]

Writes results/leaderboard/<tags>/: leaderboard.csv, per_window.csv, and figures:
  pct_of_oracle.png     % of RT-only oracle by operator (mean +/- std across windows x repeats)
  cost_vs_profit.png    API cost vs profit for LLM operators
  cumulative_<window>.png  cumulative profit for each run in a window
Also checks that no run beats the two-settlement oracle on its own window.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPIKE_DAY = "2025-01-15"  # RT max $2,259/MWh vs DAM max $78; see docs/experiment_plan.md
ORDER = ["rule_threshold", "rolling_optimizer_rt_only", "rolling_optimizer", "select_backtest", "chat_baseline", "llm_direct", "llm_data",
         "llm_forecast", "llm_optimizer", "llm_strategist", "oracle_rt_only", "oracle_two_settlement"]


def load(tags):
    rows = []
    for tag in tags:
        for p in (ROOT / "results" / "runs" / tag).glob("*/summary.json"):
            s = json.loads(p.read_text())
            s["dir"] = str(p.parent)
            rows.append(s)
    if not rows:
        raise SystemExit(f"no runs under results/runs/{tags}")
    df = pd.DataFrame(rows)
    df["family"] = df["operator"].str.replace(r"\[.*\]$", "", regex=True)
    df["label"] = np.where(df["model"].notna() & (df["model"].astype(str) != "None"),
                           df["family"] + " · " + df["model"].astype(str), df["family"])
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", nargs="+", required=True)
    args = ap.parse_args()
    df = load(args.tag)
    out = ROOT / "results" / "leaderboard" / "+".join(args.tag)
    out.mkdir(parents=True, exist_ok=True)

    key = ["window", "battery"]
    orc = df[df.family == "oracle_rt_only"].set_index(key)["net_profit"]
    orc2 = df[df.family == "oracle_two_settlement"].set_index(key)["net_profit"]
    df["pct_rt_oracle"] = 100 * df["net_profit"] / df.set_index(key).index.map(orc).to_numpy()
    df["oracle2"] = df.set_index(key).index.map(orc2).to_numpy()
    violations = df[df.net_profit > df.oracle2 + 1e-3]
    if len(violations):
        print("WARNING: runs beat the two-settlement oracle:\n", violations[["run_id", "net_profit", "oracle2"]])

    # Sensitivity (pre-registered): drop the 2025-01-15 real-time spike day from runs and oracles.
    def ex_spike(r):
        f = Path(r["dir"]) / "daily_profit.csv"
        if not f.exists():
            return r["net_profit"]
        d = pd.read_csv(f, index_col=0)["net"]
        return float(d.drop(SPIKE_DAY, errors="ignore").sum())
    df["net_ex_spike"] = df.apply(ex_spike, axis=1)
    orc_ex = df[df.family == "oracle_rt_only"].set_index(key)["net_ex_spike"]
    df["pct_rt_oracle_ex_spike"] = 100 * df["net_ex_spike"] / df.set_index(key).index.map(orc_ex).to_numpy()

    cost = df.get("usage_cost_usd", pd.Series(0.0, index=df.index)).fillna(0.0)
    df["api_cost"] = cost  # billed by the router (cache discounts included) where reported
    # list-price cost (no cache discount): comparable across runs made before and after billing was read
    df["api_list_cost"] = df.get("usage_list_cost_usd", pd.Series(float("nan"), index=df.index)).fillna(cost)
    df["profit_after_api"] = df["net_profit"] - cost
    agg = df.groupby(["label", "battery", "hourly"]).agg(
        runs=("net_profit", "size"),
        windows=("window", "nunique"),
        mean_profit=("net_profit", "mean"),
        pct_rt_oracle=("pct_rt_oracle", "mean"),
        pct_rt_oracle_std=("pct_rt_oracle", "std"),
        pct_rt_oracle_median=("pct_rt_oracle", "median"),
        pct_rt_oracle_ex_spike=("pct_rt_oracle_ex_spike", "mean"),
        per_kw_year=("profit_per_kw_year", "mean"),
        cycles_per_day=("cycles_per_day", "mean"),
        api_cost_total=("api_cost", "sum"),
        api_list_cost_total=("api_list_cost", "sum"),
        fallbacks=("usage_fallbacks", "sum") if "usage_fallbacks" in df else ("net_profit", "size"),
        invalid_replies=("usage_invalid_replies", "sum") if "usage_invalid_replies" in df else ("net_profit", "size"),
        tool_calls=("usage_tool_calls", "sum") if "usage_tool_calls" in df else ("net_profit", "size"),
        override_rate=("usage_override_rate", "mean") if "usage_override_rate" in df else ("net_profit", "size"),
    ).reset_index().sort_values("pct_rt_oracle", ascending=False)
    agg.to_csv(out / "leaderboard.csv", index=False)
    df.drop(columns=["dir"]).to_csv(out / "per_window.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(agg[["label", "battery", "runs", "windows", "pct_rt_oracle", "pct_rt_oracle_std", "pct_rt_oracle_median",
                   "pct_rt_oracle_ex_spike", "per_kw_year", "api_cost_total"]].to_string(index=False, float_format=lambda x: f"{x:,.1f}"))

    # % of oracle bar chart (excluding oracles themselves)
    a = agg[~agg.label.str.startswith("oracle") & (agg.label != "idle")].sort_values("pct_rt_oracle")
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(a) + 1.5))
    colors = ["0.55" if not lbl.startswith("llm") else "C0" for lbl in a.label]
    ax.barh(a.label, a.pct_rt_oracle, xerr=a.pct_rt_oracle_std.fillna(0), color=colors, capsize=3)
    ax.axvline(100, color="k", ls="--", lw=1)
    ax.set_xlabel("Profit as % of perfect-foresight (RT-only) oracle")
    ax.set_title("Battery operators on historical ERCOT prices (mean ± std over windows × repeats)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "pct_of_oracle.png", dpi=180)
    plt.close(fig)

    llm = df[df.family.str.startswith("llm")]
    if len(llm) and llm.api_cost.sum() > 0:
        g = llm.groupby("label").agg(cost=("api_cost", "mean"), pct=("pct_rt_oracle", "mean"))
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(g.cost, g.pct)
        for lbl, r in g.iterrows():
            ax.annotate(lbl, (r.cost, r.pct), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel("API cost per run (USD, log scale)")
        ax.set_ylabel("% of RT-only oracle profit")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "cost_vs_profit.png", dpi=180)
        plt.close(fig)

    for (win, bat), grp in df.groupby(["window", "battery"]):
        if grp.days.max() < 60:
            continue
        fig, ax = plt.subplots(figsize=(9, 5))
        for _, r in grp.iterrows():
            p = Path(r["dir"]) / "daily_profit.csv"
            if r.family == "idle" or not p.exists():
                continue
            d = pd.read_csv(p, index_col=0)["net"].cumsum() / 1e6
            ls = "--" if r.family.startswith("oracle") else "-"
            ax.plot(pd.to_datetime(d.index), d.values, ls=ls, lw=1.4, label=r.label + (f" r{r.rep}" if r.rep else ""))
        ax.set_ylabel("Cumulative net profit (million $)")
        ax.set_title(f"{win}, {bat}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f"cumulative_{win}_{bat}.png", dpi=180)
        plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
