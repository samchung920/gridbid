"""Hindsight ceiling for one daily yes/no decision: offer the optimizer's day-ahead plan, or skip
day-ahead for that day (greedy day by day, each choice scored by profit through the next day).

  uv run python scripts/dam_skip_ceiling.py   -> results/headroom/dam_skip_ceiling.csv
"""
import json
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import headroom as H  # noqa: E402


def main():
    spec = H.BatterySpec.from_yaml(H.ROOT / "configs" / "battery_100mw_200mwh.yaml")
    orc = {r["window"]: r["oracle_rt"] for r in json.load(open(H.OUT / "fixed_terminal" / "headroom.json"))}
    P = {y: H.load_prices("HB_WEST", [y - 1, y]) for y in (2024, 2025)}
    rows = []
    for name, s, e in H.windows("test_weeks") + H.windows("dev_weeks"):
        prices, days, chosen, off = P[s.year], [s + timedelta(days=i) for i in range(7)], {}, []
        for i, d in enumerate(days):
            hz, best, bv = days[min(i + 1, 6)], None, -1e18
            for f in [1.0, 0.0]:
                v, _ = H._sim(prices, spec, s, hz, H.KnobOptimizer({**chosen, d: {"dam_frac": f}}))
                if v > bv + 1e-6:
                    best, bv = f, v
            chosen[d] = {"dam_frac": best}
            if best == 0.0:
                off.append(str(d)[5:])
        v, _ = H._sim(prices, spec, s, e, H.KnobOptimizer(chosen))
        rows.append(dict(window=name, dam_skip_ceiling=round(100 * v / orc[name], 1), days_skipped=len(off),
                         which=",".join(off)))
    df = pd.DataFrame(rows).set_index("window")
    df.to_csv(H.OUT / "dam_skip_ceiling.csv")
    print(df.to_string())


if __name__ == "__main__":
    main()
