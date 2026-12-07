"""Summary figures for the 2025 test weeks (tag main) and battery sizes (tag sizes).

  uv run python scripts/figures.py        # writes results/figures/*.png

Metric: net profit as % of the RT-only perfect-foresight profit, per week, averaged over
repeats, then averaged over weeks (same as the leaderboard's pct_rt_oracle).
"Normal weeks" excludes the two weeks with real-time price spikes (Jan and May 2025); this
split was chosen after seeing the results and is labeled as such.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import os

ROOT = Path(__file__).resolve().parents[1]
POSTER = os.environ.get("POSTER") == "1"  # POSTER=1: larger text, no titles/footnotes
OUT = ROOT / "results" / "figures" / ("poster" if POSTER else "")


def fs(x: float) -> float:
    return x * 1.45 if POSTER else x
SPIKE_WEEKS = ["01", "05"]
MONTH = {"01": "Jan*", "02": "Feb", "04": "Apr", "05": "May*", "07": "Jul", "08": "Aug", "10": "Oct", "11": "Nov"}

# reference palette (dataviz skill): categorical slots 1-3, ink, chrome
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MODEL_COLOR = {"luna": BLUE, "haiku": ORANGE, "sol": AQUA}
# marker + line style per model, so series stay distinct in grayscale print
MODEL_MARKER = {"luna": "o", "haiku": "s", "sol": "^"}
MODEL_LS = {"luna": "-", "haiku": "--", "sol": ":"}
MODEL_NAME = {"luna": "gpt-6-luna (cheap)", "haiku": "claude-haiku-5.5 (cheap)", "sol": "gpt-6.2-sol (frontier)"}
SHORT = {"gpt-6-luna": "luna", "claude-haiku-5.5": "haiku", "gpt-6.2-sol": "sol", "claude-sonnet-5.5": "sonnet"}
BASE_LABEL = {"opt": "Rolling optimizer (DAM+RT)", "opt_rt": "Rolling optimizer (RT only)",
              "select": "Backtest selector (no LLM)", "rule": "Threshold rule"}
LEVEL_LABEL = {"llm0": "L0", "llm1": "L1", "llm2": "L2", "llm3": "L3", "llm4": "L4", "chat": "Chat"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 14.5 if POSTER else 10, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": False, "figure.dpi": 150, "savefig.dpi": 200,
    "savefig.bbox": "tight", "svg.fonttype": "path", "figure.facecolor": "white", "axes.facecolor": "white",
})


def save(fig, name: str):
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.svg")


def load(tag: str) -> pd.DataFrame:
    rows = []
    for f in glob.glob(str(ROOT / "results" / "runs" / tag / "*" / "summary.json")):
        s = json.load(open(f))
        days = s.get("days") or 1
        cost = s.get("usage_list_cost_usd", s.get("usage_cost_usd", 0.0)) or 0.0
        rows.append(dict(kind=s["kind"], model=SHORT.get(s.get("model") or "", ""), window=s["window"],
                         rep=s.get("rep", 0), net=s["net_profit"], battery=s.get("battery"),
                         cost_day=cost / days, hours=s["energy_mwh"] / s["power_mw"],
                         per_kw_year=s.get("profit_per_kw_year")))
    return pd.DataFrame(rows)


def op_name(kind: str, model: str) -> str:
    if kind in BASE_LABEL:
        return BASE_LABEL[kind]
    if kind in LEVEL_LABEL and model:
        return f"{LEVEL_LABEL[kind]} · {model}"
    return kind


def weekly_pct(df: pd.DataFrame) -> pd.DataFrame:
    """% of RT oracle per (operator, week), averaged over repeats; plus per-rep values."""
    df = df.copy()
    df["week"] = df.window.str[-2:]
    oracle = df[df.kind == "oracle_rt"].groupby("week").net.mean()
    df["pct"] = 100 * df.net / df.week.map(oracle)
    df["op"] = [op_name(k, m) for k, m in zip(df.kind, df.model)]
    return df


def style_axis(ax, xgrid=False, ygrid=True):
    ax.tick_params(length=0)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, lw=0.8)
    if xgrid:
        ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_headline(d: pd.DataFrame):
    ops = ["Rolling optimizer (DAM+RT)", "L3 · luna", "L4 · sol", "L4 · luna", "L3 · haiku", "L3 · sol",
           "L4 · haiku", "Backtest selector (no LLM)", "L0 · sol", "L0 · luna", "Chat · sol", "Chat · luna",
           "Rolling optimizer (RT only)", "Threshold rule"]
    w = d[d.op.isin(ops)].groupby(["op", "week"]).pct.mean().unstack()
    normal = w.drop(columns=SPIKE_WEEKS).mean(axis=1)
    allw = w.mean(axis=1)
    order = normal.sort_values().index
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8, 6.2))
    h = 0.38
    ax.barh(y + h / 2, normal[order], h - 0.04, color=BLUE, label="6 normal weeks")
    ax.barh(y - h / 2, allw[order], h - 0.04, color=ORANGE, label="All 8 weeks (incl. 2 spike weeks)")
    for yi, v in zip(y, normal[order]):
        ax.text(v + 1.5, yi + h / 2, f"{v:.0f}", va="center", fontsize=fs(8), color=INK)
    for yi, v in zip(y, allw[order]):
        ax.text(max(v, 0) + 1.5, yi - h / 2, f"{v:.0f}", va="center", fontsize=fs(8), color=INK2)
    ax.set_yticks(y, order)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Net profit, % of perfect-foresight real-time profit (mean over weeks)")
    style_axis(ax, xgrid=True, ygrid=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False)
    if not POSTER:
        ax.set_title("With the optimizer as a tool, LLM agents come close to the optimizer;\n"
                 "plain chat and real-time-only trading stay near 55–60%", loc="left", fontsize=fs(11), color=INK, pad=26)
    if not POSTER:
        fig.text(0.0, -0.02, "2025 test weeks, HB_WEST, 100 MW / 200 MWh. LLM rows: L0 = no tools, L3 = optimizer tool, "
             "L4 = strategy + backtest tools.\nCheap models 3 repeats; Sol L3/L4 3 repeats, Sol L0 1 repeat. "
             "Normal/spike split chosen after seeing results.", fontsize=fs(7.5), color=INK2)
    save(fig, "1_headline")
    plt.close(fig)


def fig_ladder(d: pd.DataFrame):
    nd = d[~d.week.isin(SPIKE_WEEKS)]
    opt = nd[nd.kind == "opt"].groupby("week").pct.mean().mean()
    chat_sol = nd[(nd.kind == "chat") & (nd.model == "sol")].groupby("week").pct.mean().mean()
    levels = ["llm0", "llm1", "llm2", "llm3", "llm4"]
    fig, ax = plt.subplots(figsize=(7, 3.75) if POSTER else (7, 4.6))
    ax.axhline(opt, color=INK2, lw=1, ls="--")
    ax.text(-0.25, opt + 0.8, "Optimizer, no LLM", va="bottom", fontsize=fs(8), color=INK2)
    ax.axhline(chat_sol, color=INK2, lw=1, ls=":")
    ax.text(-0.25, chat_sol + 0.8, "Chat baseline (Sol), no tools", va="bottom", fontsize=fs(8), color=INK2)
    for m in ["luna", "haiku", "sol"]:
        means, lo, hi = [], [], []
        for lv in levels:
            sub = nd[(nd.kind == lv) & (nd.model == m)]
            per_rep = sub.groupby("rep").pct.mean()  # normal-week mean for each repeat
            means.append(sub.groupby("week").pct.mean().mean())
            lo.append(per_rep.min() if len(per_rep) > 1 else np.nan)
            hi.append(per_rep.max() if len(per_rep) > 1 else np.nan)
        x = np.arange(len(levels)) + {"luna": -0.08, "haiku": 0, "sol": 0.08}[m]
        c = MODEL_COLOR[m]
        ax.vlines(x, lo, hi, color=c, lw=1.2, alpha=0.6)
        ax.plot(x, means, color=c, lw=2, ls=MODEL_LS[m], marker=MODEL_MARKER[m], ms=7, mec="white", mew=1.5, label=MODEL_NAME[m])
    ax.set_xticks(range(5), ["L0\nno tools", "L1\n+data", "L2\n+forecast", "L3\n+optimizer", "L4\n+backtest"])
    ax.set_ylabel("% of perfect-foresight RT profit")
    ax.set_ylim(40 if POSTER else 50, 100)
    style_axis(ax)
    ax.legend(loc="lower right", frameon=False, fontsize=fs(8.5))
    if not POSTER:
        ax.set_title("Tools lift the weaker model most; with the optimizer, a cheap model\nmatches the frontier model "
                 "(6 normal weeks)", loc="left", fontsize=fs(11))
    if not POSTER:
        fig.text(0.0, -0.04, "Dots: mean over weeks and repeats. Whiskers: range of the 3 repeats (Sol L0–L2 had 1 repeat).",
             fontsize=fs(7.5), color=INK2)
    save(fig, "2_tool_ladder")
    plt.close(fig)


def fig_weeks(d: pd.DataFrame):
    ops = ["Rolling optimizer (DAM+RT)", "Rolling optimizer (RT only)", "Backtest selector (no LLM)", "Chat · sol",
           "L3 · luna", "L3 · haiku", "L3 · sol", "L4 · sol"]
    w = d[d.op.isin(ops)].groupby(["op", "week"]).pct.mean().unstack().reindex(ops)
    cmap = LinearSegmentedColormap.from_list("div", [RED, "#efefef", BLUE])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.imshow(w.clip(-100, 100).values, cmap=cmap, vmin=-100, vmax=100, aspect="auto")
    for i in range(w.shape[0]):
        for j in range(w.shape[1]):
            v = w.values[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=fs(8.5),
                    color="white" if abs(v) > 70 else INK)
    ax.set_xticks(range(w.shape[1]), [MONTH[c] for c in w.columns])
    ax.set_yticks(range(w.shape[0]), w.index)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, w.shape[1]), minor=True)
    ax.set_yticks(np.arange(-.5, w.shape[0]), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    if not POSTER:
        ax.set_title("Two spike weeks (*) decide the averages: selling day-ahead before a real-time\n"
                 "spike loses money, and real-time-only strategies come out ahead", loc="left", fontsize=fs(11))
    if not POSTER:
        fig.text(0.0, -0.03, "Cells: net profit as % of perfect-foresight RT profit that week (mean over repeats). "
             "Red = loss, blue = gain; color clipped at ±100%.", fontsize=fs(7.5), color=INK2)
    save(fig, "3_by_week")
    plt.close(fig)


# label offsets (points) where labels would collide
OFFSETS = {("luna", "llm2"): (-4, -13), ("haiku", "llm2"): (3, 6),
           ("sol", "llm2"): (6, 4), ("sol", "llm3"): (6, -11)}


def fig_cost(d: pd.DataFrame):
    nd = d[~d.week.isin(SPIKE_WEEKS) & d.model.isin(["luna", "haiku", "sol"])]
    g = nd.groupby(["model", "kind"]).agg(cost=("cost_day", "mean")).join(
        nd.groupby(["model", "kind", "week"]).pct.mean().groupby(["model", "kind"]).mean().rename("pct"))
    opt = d[(d.kind == "opt") & ~d.week.isin(SPIKE_WEEKS)].groupby("week").pct.mean().mean()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.5, 4.6), sharey=True, gridspec_kw={"width_ratios": [1.6, 1]})
    for ax, models in ((a1, ["luna", "haiku"]), (a2, ["sol"])):
        ax.axhline(opt, color=INK2, lw=1, ls="--")
        for m in models:
            sub = g.loc[m]
            ax.scatter(sub.cost * 100, sub.pct, s=60, color=MODEL_COLOR[m], marker=MODEL_MARKER[m], edgecolor="white", lw=1.5,
                       label=MODEL_NAME[m], zorder=3)
            for k, r in sub.iterrows():
                ax.annotate(LEVEL_LABEL[k], (r.cost * 100, r.pct), xytext=OFFSETS.get((m, k), (5, 3)),
                            textcoords="offset points", fontsize=fs(8), color=INK)
        style_axis(ax, xgrid=True)
    a1.text(0.205, opt + 0.8, "Optimizer, no LLM ($0)", fontsize=fs(8), color=INK2, va="bottom")
    a1.set_xlim(0.2, 0.7)
    a1.set_title("Cheap models", loc="left", fontsize=fs(9.5), color=INK2)
    a2.set_xscale("log")
    a2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    a2.set_xlim(0.8, 30)
    a2.set_title("Frontier model", loc="left", fontsize=fs(9.5), color=INK2)
    a1.set_ylim(45, 100)
    a1.set_ylabel("% of perfect-foresight RT profit")
    fig.supxlabel("API cost per simulated day, cents (list price; right panel log scale)",
                  fontsize=fs(9), color=INK2, y=-0.04 if POSTER else 0.02)
    h1, l1 = a1.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    if POSTER:
        fig.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3, frameon=False)
    else:
        a2.legend(h1 + h2, l1 + l2, loc="lower right", frameon=False, fontsize=fs(8.5))
    ratio = g.loc[("sol", "llm3"), "cost"] / g.loc[("luna", "llm3"), "cost"]
    if not POSTER:
        fig.suptitle(f"The best agent is among the cheapest: L3 with gpt-6-luna costs about "
                 f"${g.loc[('luna', 'llm3'), 'cost']:.3f}/day;\n"
                 f"the frontier model at L3 costs ~{ratio:.0f}× more without doing better (6 normal weeks)",
                 x=0.06, ha="left", fontsize=fs(11), y=1.03)
    if not POSTER:
        fig.text(0.06, -0.06, "For scale: perfect foresight earns about $4,000/day for this battery, so API cost is "
             "under 0.01% of profit for every configuration. Billed cost with caching is lower (Sol ~50%).",
             fontsize=fs(7.5), color=INK2)
    save(fig, "4_cost_vs_profit")
    plt.close(fig)


def fig_sizes():
    s = load("sizes")
    if s.empty:
        return
    kinds = [("oracle_rt", "Perfect foresight (RT only)", INK2), ("opt", "Rolling optimizer (DAM+RT)", BLUE),
             ("rule", "Threshold rule", ORANGE)]
    fig, ax = plt.subplots(figsize=(7.2, 4.0) if POSTER else (6, 4.2))
    for k, lbl, c in kinds:
        r = s[s.kind == k].sort_values("hours")
        ax.plot(r.hours, r.per_kw_year, color=c, lw=2, marker="o", ms=6, mec="white", mew=1.5,
                ls="--" if k == "oracle_rt" else "-")
        ax.annotate(f"{lbl}", (r.hours.iloc[-1], r.per_kw_year.iloc[-1]), xytext=(24, 0), textcoords="offset points",
                    va="center", fontsize=fs(8), color=INK)
        for x, y in zip(r.hours, r.per_kw_year):
            ax.annotate(f"${y:.0f}", (x, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=fs(7.5),
                        color=INK2)
    ax.set_xticks([1, 2, 4], ["1 h", "2 h", "4 h"])
    ax.set_xlim(0.7, 6.4)
    ax.set_ylim(0, None)
    ax.set_xlabel("Battery duration (100 MW)")
    ax.set_ylabel("Net profit, $/kW-year")
    style_axis(ax)
    if not POSTER:
        ax.set_title("Longer batteries earn more per kW, and the optimizer\ncaptures a larger share (full year 2025)",
                 loc="left", fontsize=fs(11))
    save(fig, "5_battery_size")
    plt.close(fig)


def fig_headroom(d: pd.DataFrame):
    """Part 2: how much room is there above the optimizer? Hindsight upper bounds (scripts/headroom.py)."""
    hr = pd.read_csv(ROOT / "results" / "headroom" / "fixed_terminal" / "headroom_pct.csv", index_col=0)
    skip = pd.read_csv(ROOT / "results" / "headroom" / "dam_skip_ceiling.csv", index_col=0)
    hr = hr[hr.index.str.startswith("wk2025")]
    hr["dam_skip"] = skip["dam_skip_ceiling"].reindex(hr.index)
    spike = hr.index.isin([f"wk2025-{m}" for m in SPIKE_WEEKS])
    w = d[d.op == "L3 · luna"].groupby("week").pct.mean()
    rows = [  # label, column, achieved?
        ("Perfect price forecast", "perfect_forecast", False),
        ("Best settings chosen each day", "best_knobs_daily", False),
        ("Best setting chosen each week", "best_knobs_week", False),
        ("Skip day-ahead on the right days", "dam_skip", False),
        ("Best fixed setting, tuned on 2024", "dev_tuned_const", True),
        ("Best LLM agent (L3 · luna)", None, True),
        ("Rolling optimizer", "opt", True),
    ]
    normal, allw = [], []
    for _, col, _ in rows:
        if col is None:
            normal.append(w.drop(index=SPIKE_WEEKS, errors="ignore").mean()); allw.append(w.mean())
        else:
            normal.append(hr.loc[~spike, col].mean()); allw.append(hr[col].mean())
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.4) if POSTER else (8, 4.4))
    h = 0.38
    for yi, (lab, col, real), nv, av in zip(y, rows, normal, allw):
        kw = {} if real else dict(hatch="///", edgecolor="white", linewidth=0)
        ax.barh(yi + h / 2, nv, h - 0.04, color=BLUE, alpha=1 if real else 0.55, **kw)
        ax.barh(yi - h / 2, av, h - 0.04, color=ORANGE, alpha=1 if real else 0.55, **kw)
        ax.text(nv + 1.2, yi + h / 2, f"{nv:.0f}", va="center", fontsize=fs(8), color=INK)
        ax.text(av + 1.2, yi - h / 2, f"{av:.0f}", va="center", fontsize=fs(8), color=INK2)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.axhline(2.5, color=AXIS, lw=1, ls="--")
    ax.text(150, 2.6, "\u2191 upper bounds\n(hindsight, hatched)", ha="right", va="bottom", fontsize=fs(7.5), color=INK2)
    ax.text(150, 2.4, "\u2193 achieved\n(no hindsight)", ha="right", va="top", fontsize=fs(7.5), color=INK2)
    ax.set_xlim(0, 150)
    ax.set_xticks([0, 20, 40, 60, 80, 100, 120])
    ax.set_xlabel("Net profit, % of perfect-foresight real-time profit (2025 test weeks)")
    style_axis(ax, xgrid=True, ygrid=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="6 normal weeks"), Patch(color=ORANGE, label="All 8 weeks")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False)
    if not POSTER:
        ax.set_title("Room above the optimizer exists only with hindsight", loc="left", fontsize=fs(11), color=INK,
                     pad=26)
        fig.text(0.0, -0.03, "Upper bounds use the actual prices to pick settings or forecasts. Settings: share of the "
                 "planned day-ahead position offered, morning/evening forecast multipliers, margin. No LLM.",
                 fontsize=fs(7.5), color=INK2)
    save(fig, "6_headroom")
    plt.close(fig)


def load_trust() -> pd.DataFrame:
    """Per L3 run: share of decisions that submitted the optimizer's plan, bid checks per decision."""
    rows = []
    for f in glob.glob(str(ROOT / "results" / "runs" / "main" / "llm3__*" / "summary.json")):
        s = json.load(open(f))
        tools = json.loads(s.get("usage_tools_by_name") or "{}")
        dec = s["decisions"] or 1
        rows.append(dict(model=SHORT[s["model"]], week=s["window"][-2:],
                         submit=100 * s["usage_optimizer_submits"] / dec,
                         checks=tools.get("check_bids", 0) / dec))
    return pd.DataFrame(rows)


def fig_trust(d: pd.DataFrame):
    """L3 agents: who used the optimizer's plan, what it earned, what it cost (6 normal weeks)."""
    t = load_trust()
    t = t[~t.week.isin(SPIKE_WEEKS)]
    nd = d[~d.week.isin(SPIKE_WEEKS)]
    models = ["luna", "haiku", "sol"]
    sub = [t[t.model == m].submit.mean() for m in models]
    pct = [nd[(nd.kind == "llm3") & (nd.model == m)].groupby("week").pct.mean().mean() for m in models]
    cost = [nd[(nd.kind == "llm3") & (nd.model == m)].cost_day.mean() * 100 for m in models]  # cents/day
    opt = nd[nd.kind == "opt"].groupby("week").pct.mean().mean()
    names = {"luna": "gpt-6-luna\n(cheap)", "haiku": "claude-haiku-5.5\n(cheap)", "sol": "gpt-6.2-sol\n(frontier)"}
    y = np.arange(len(models))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.15) if POSTER else (10.5, 3.6), sharey=True, gridspec_kw={"wspace": 0.28})
    panels = [(sub, "Submitted the optimizer's\nplan (% of decisions)", "{:.0f}%", 60),
              (pct, "Profit (% of perfect-\nforesight RT profit)", "{:.0f}", 110),
              (cost, "API cost\n(cents per day)", "{:.1f}¢", 20)]
    for ax, (vals, title, fmt, xmax) in zip(axes, panels):
        for yi, m, v in zip(y, models, vals):
            ax.barh(yi, v, 0.62, color=MODEL_COLOR[m], hatch="///" if m == "sol" else None,
                    edgecolor="white", linewidth=0)
            ax.text(v + xmax * 0.025, yi, fmt.format(v), va="center", fontsize=fs(9.5), color=INK, fontweight="bold",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=3)
        ax.set_xlim(0, xmax)
        ax.set_title(title, loc="left", fontsize=fs(9), color=INK2)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        style_axis(ax, ygrid=False)
    axes[1].axvline(opt, color=INK2, lw=1.2, ls="--", zorder=1)
    axes[1].text(opt, -0.45, f"optimizer {opt:.0f}", ha="center", va="top", fontsize=fs(8), color=INK2)
    axes[0].set_yticks(y, [names[m] for m in models])
    save(fig, "7_trust")
    plt.close(fig)


def fig_scoreboard(d: pd.DataFrame):
    """Simplified headline for the poster: a few operators, normal vs all weeks."""
    rows = [("Rolling optimizer (no LLM)", "Rolling optimizer (DAM+RT)"),
            ("L3 · luna (cheap) + optimizer tool", "L3 · luna"),
            ("L3 · haiku (cheap) + optimizer tool", "L3 · haiku"),
            ("L3 · sol (frontier) + optimizer tool", "L3 · sol"),
            ("L0 · luna, no tools", "L0 · luna"),
            ("Frontier model in plain chat (sol)", "Chat · sol"),
            ("Simple threshold rule", "Threshold rule")]
    w = d.groupby(["op", "week"]).pct.mean().unstack()
    normal = w.drop(columns=SPIKE_WEEKS).mean(axis=1)
    allw = w.mean(axis=1)
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(12, 3.05) if POSTER else (8, 4.8))
    h = 0.38
    for yi, (lab, op) in zip(y, rows):
        ax.barh(yi + h / 2, normal[op], h - 0.04, color=BLUE)
        ax.barh(yi - h / 2, allw[op], h - 0.04, color=ORANGE, hatch="///", edgecolor="white", linewidth=0)
        ax.text(normal[op] + 1.2, yi + h / 2, f"{normal[op]:.0f}", va="center", fontsize=fs(8.5), color=INK,
                fontweight="bold")
        ax.text(allw[op] + 1.2, yi - h / 2, f"{allw[op]:.0f}", va="center", fontsize=fs(8.5), color=INK2)
    ax.axvline(normal[rows[0][1]], color=INK2, lw=1, ls="--")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Net profit, % of perfect-foresight real-time profit")
    style_axis(ax, xgrid=True, ygrid=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="6 normal weeks"),
                       Patch(facecolor=ORANGE, hatch="///", edgecolor="white", label="All 8 weeks (incl. 2 spike weeks)")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False)
    save(fig, "8_scoreboard")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = weekly_pct(load("main"))
    fig_trust(d)
    fig_scoreboard(d)
    fig_headline(d)
    fig_ladder(d)
    fig_weeks(d)
    fig_cost(d)
    fig_sizes()
    fig_headroom(d)
    # numbers behind the figures
    w = d.groupby(["op", "week"]).pct.mean().unstack()
    t = pd.DataFrame({"normal_weeks": w.drop(columns=SPIKE_WEEKS).mean(axis=1), "all_weeks": w.mean(axis=1),
                      "median_week": w.median(axis=1)}).round(1).sort_values("normal_weeks", ascending=False)
    t.to_csv(OUT / "summary_table.csv")
    print(t.to_string())


if __name__ == "__main__":
    main()
