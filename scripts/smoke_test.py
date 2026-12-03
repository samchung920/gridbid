"""Real-data smoke test. Writes results/smoke/report.md, summary.csv, and a figure.

Checks, on actual ERCOT HB_WEST prices:
  1. data completeness and price statistics (2024 dev, 2025 test)
  2. invariants: idle == $0, oracle LP == simulated oracle profit, nobody beats
     the oracle, physical limits never violated
  3. all baselines over the 2025 test window (Jan 1 - Dec 4)
  4. magnitude check against esrpy's published week (Oct 1-7 2025, 100 MW / 100 MWh)

Usage: uv run python scripts/smoke_test.py [--location HB_WEST]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from dataclasses import replace
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from gridbid.battery import BatterySpec
from gridbid.data.ercot import load_prices
from gridbid.operators.baselines import (
    IdleOperator, OracleOperator, RollingOptimizerOperator, ThresholdOperator)
from gridbid.sim import Simulator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "smoke"
TEST_START, TEST_END = date(2025, 1, 1), date(2025, 12, 4)


def baseline_ops():
    rt_only = RollingOptimizerOperator(use_dam=False)
    rt_only.name = "rolling_optimizer_rt_only"
    return [IdleOperator(), ThresholdOperator(), rt_only, RollingOptimizerOperator(),
            OracleOperator(use_dam=False), OracleOperator(use_dam=True)]


def check_invariants(name, op, res, spec, failures):
    L = res.ledger
    s = res.summary
    if not ((L["soc_end"] >= -1e-6) & (L["soc_end"] <= spec.energy_mwh + 1e-6)).all():
        failures.append(f"{name}: SOC out of bounds")
    if not ((L["charge_mw"] <= spec.power_mw + 1e-6) & (L["discharge_mw"] <= spec.power_mw + 1e-6)).all():
        failures.append(f"{name}: power limit exceeded")
    if not ((L["charge_mw"] == 0) | (L["discharge_mw"] == 0)).all():
        failures.append(f"{name}: simultaneous charge and discharge")
    if name == "idle" and s["net_profit"] != 0:
        failures.append("idle earned non-zero profit")
    if hasattr(op, "lp"):
        if abs(s["net_profit"] - op.lp.objective) > 1e-6 * max(1, abs(op.lp.objective)) + 1e-2:
            failures.append(f"{name}: LP objective {op.lp.objective:.2f} != simulated {s['net_profit']:.2f}")
        if op.lp.simultaneous_intervals:
            failures.append(f"{name}: LP used simultaneous charge/discharge in {op.lp.simultaneous_intervals} intervals")


def run_window(prices, spec, start, end, label, failures, ops=None):
    sim = Simulator(prices, spec, start, end)
    rows, ledgers = [], {}
    for op in ops or baseline_ops():
        t = time.time()
        res = sim.run(op)
        check_invariants(op.name, op, res, spec, failures)
        s = res.summary
        rows.append({"window": label, "operator": op.name, **{k: s[k] for k in (
            "days", "net_profit", "rev_dam", "rev_rt", "wear_cost", "profit_per_kw_year", "cycles_per_day",
            "curtailed_mwh", "dam_trimmed_hours", "rejected_bids", "operator_errors")}, "seconds": time.time() - t})
        ledgers[op.name] = res.ledger
    df = pd.DataFrame(rows)
    rt_bound = df.loc[df.operator == "oracle_rt_only", "net_profit"].iloc[0]
    two_bound = df.loc[df.operator == "oracle_two_settlement", "net_profit"].iloc[0]
    for _, r in df.iterrows():
        if r.net_profit > two_bound + 1e-3:
            failures.append(f"{label}: {r.operator} beat the two-settlement oracle")
        if r.operator in ("rule_threshold", "rolling_optimizer_rt_only") and r.net_profit > rt_bound + 1e-3:
            failures.append(f"{label}: {r.operator} beat the RT-only oracle")
    df["pct_of_rt_oracle"] = 100 * df.net_profit / rt_bound
    df["pct_of_two_settlement_oracle"] = 100 * df.net_profit / two_bound
    return df, ledgers


def price_stats(prices):
    rows = []
    for label, (a, b) in {"2024 (dev)": (date(2024, 1, 1), date(2024, 12, 31)),
                          "2025 test (Jan 1 - Dec 4)": (TEST_START, TEST_END)}.items():
        d = prices[(prices.local_date >= a) & (prices.local_date <= b)]
        daily_spread = d.groupby("local_date").dam_price.agg(lambda s: s.max() - s.min())
        rows.append({
            "period": label, "intervals": len(d),
            "rt_mean": d.rt_price.mean(), "rt_min": d.rt_price.min(), "rt_max": d.rt_price.max(),
            "rt_negative_pct": 100 * (d.rt_price < 0).mean(),
            "dam_mean": d.dam_price.mean(), "dam_max": d.dam_price.max(),
            "mean_daily_dam_spread": daily_spread.mean(),
            "rt_minus_dam_mean": (d.rt_price - d.dam_price).mean(),
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--location", default="HB_WEST")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    t0 = time.time()

    tests = subprocess.run(["uv", "run", "pytest", "-q"], cwd=ROOT, capture_output=True, text=True)
    test_line = tests.stdout.strip().splitlines()[-1] if tests.stdout.strip() else tests.stderr[-300:]
    if tests.returncode != 0:
        failures.append(f"unit tests failed: {test_line}")

    prices = load_prices(args.location, [2024, 2025])
    expected = (366 + 365) * 96
    if len(prices) != expected or prices.rt_price.isna().any() or prices.dam_price.isna().any():
        failures.append(f"data incomplete: {len(prices)} rows vs {expected}")
    stats = price_stats(prices)

    spec = BatterySpec()
    year_df, year_ledgers = run_window(prices, spec, TEST_START, TEST_END, "2025 test year", failures)

    # magnitude check vs esrpy (their week: Oct 1-7 2025, 100 MW / 100 MWh, RT only, no wear cost)
    esrpy_spec = replace(spec, name="100MW_100MWh_nowear", energy_mwh=100.0, degradation_cost_per_mwh=0.0)
    rt_only = RollingOptimizerOperator(use_dam=False)
    rt_only.name = "rolling_optimizer_rt_only"
    esr_df, _ = run_window(prices, esrpy_spec, date(2025, 10, 1), date(2025, 10, 7), "esrpy week",
                           failures, ops=[IdleOperator(), ThresholdOperator(), rt_only,
                                          OracleOperator(False), OracleOperator(True)])

    summary = pd.concat([year_df, esr_df], ignore_index=True)
    summary.to_csv(OUT / "summary.csv", index=False)
    stats.to_csv(OUT / "price_stats.csv", index=False)

    # figure: cumulative profit through the 2025 test year
    fig, ax = plt.subplots(figsize=(9, 5))
    styles = {"oracle_two_settlement": ("0.6", "--"), "oracle_rt_only": ("0.3", "--"),
              "rolling_optimizer": ("C0", "-"), "rolling_optimizer_rt_only": ("C1", "-"),
              "rule_threshold": ("C2", "-"), "idle": ("0.8", ":")}
    for name, L in year_ledgers.items():
        c, ls = styles.get(name, ("k", "-"))
        cum = L["net"].cumsum() / 1e6
        ax.plot(cum.index.tz_convert("US/Central"), cum.values, color=c, ls=ls, lw=1.6, label=name)
    ax.set_ylabel("Cumulative net profit (million $)")
    ax.set_xlabel("2025 (Central time)")
    ax.set_title(f"{args.location}, {spec.power_mw:.0f} MW / {spec.energy_mwh:.0f} MWh, energy only (preliminary)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "cumulative_profit_2025.png", dpi=160)

    fmt = lambda df: df.to_markdown(index=False, floatfmt=",.1f")  # noqa: E731
    status = "PASS" if not failures else "FAIL"
    md = [f"# Smoke test: {status}", "",
          f"Run {pd.Timestamp.now():%Y-%m-%d %H:%M}, location {args.location}, battery {spec.name} "
          f"({spec.power_mw:.0f} MW / {spec.energy_mwh:.0f} MWh, RTE {spec.round_trip_eff:.3f}, "
          f"wear ${spec.degradation_cost_per_mwh:.0f}/MWh). Total time {time.time() - t0:.0f}s.", "",
          f"Unit tests: {test_line}", "",
          "## Invariant failures", "", *(f"- {f}" for f in failures or ["none"]), "",
          "## Prices", "", fmt(stats), "",
          "## 2025 test year (Jan 1 - Dec 4)", "", fmt(year_df.drop(columns=["window"])), "",
          "## Magnitude check vs esrpy (Oct 1-7 2025, 100 MW / 100 MWh, no wear cost)", "",
          "esrpy (node RHESS2_ESS1, 5-minute, RT only): threshold $17,511, optimizer $18,430, perfect foresight $31,540.", "",
          fmt(esr_df.drop(columns=["window"])), "",
          "![cumulative profit](cumulative_profit_2025.png)", ""]
    (OUT / "report.md").write_text("\n".join(md))
    (OUT / "status.json").write_text(json.dumps({"status": status, "failures": failures}, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()
