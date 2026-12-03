"""Settlement by hand, end-to-end invariants, and the leakage scramble test."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from gridbid.battery import BatterySpec
from gridbid.data.synthetic import make_prices
from gridbid.market import BidCurve, Segment
from gridbid.operators.baselines import (
    IdleOperator, OracleOperator, RollingOptimizerOperator, ThresholdOperator)
from gridbid.sim import TZ, Operator, Simulator, local_ts

SPEC = BatterySpec()
D = date(2025, 7, 10)


# ---------------------------------------------------------------- settlement by hand
class FixedOperator(Operator):
    """DAM: sell `dam_mw` in local hour 18. RT: discharge `rt_mw` in local hour 18."""

    name = "fixed"

    def __init__(self, dam_mw, rt_mw):
        self.dam_mw, self.rt_mw = dam_mw, rt_mw

    def _h18(self, obs):
        return [h for h in obs.target_hours if h.tz_convert(TZ).hour == 18 and h.tz_convert(TZ).date() == obs.delivery_day]

    def dam_bids(self, obs):
        return {h: BidCurve.self_schedule(self.dam_mw) for h in self._h18(obs)}

    def rt_bids(self, obs):
        return {h: BidCurve.self_schedule(self.rt_mw) for h in self._h18(obs)}


def toy_prices():
    return make_prices(date(2025, 7, 9), 2,
                       rt=lambda t: 100.0 if t.hour == 18 else 0.0,
                       dam=lambda h: 50.0)


def test_settlement_matches_hand_calculation():
    sim = Simulator(toy_prices(), SPEC, D, D)
    # DAM sell 50 @ $50 for 1h = 2500; deliver 50 -> RT deviation 0; wear 50 MWh * $10 = 500
    s = sim.run(FixedOperator(50, 50)).summary
    assert s["rev_dam"] == pytest.approx(2500)
    assert s["rev_rt"] == pytest.approx(0)
    assert s["wear_cost"] == pytest.approx(500)
    assert s["net_profit"] == pytest.approx(2000)
    # deliver 80 instead: extra 30 MW sold in RT at $100 for 1h = 3000; wear 800
    s = sim.run(FixedOperator(50, 80)).summary
    assert s["rev_rt"] == pytest.approx(3000)
    assert s["net_profit"] == pytest.approx(2500 + 3000 - 800)
    # sell 50 day-ahead but deliver nothing: buy back 50 in RT at $100 = -5000
    s = sim.run(FixedOperator(50, 0)).summary
    assert s["net_profit"] == pytest.approx(2500 - 5000)


def test_physical_limit_curtails_delivery():
    # 100 MWh stored can deliver at most 93 MWh; discharging 100 MW for 1h gets curtailed
    sim = Simulator(toy_prices(), SPEC, D, D)
    r = sim.run(FixedOperator(0, 100))
    assert r.ledger["discharge_mw"].sum() * 0.25 == pytest.approx(93.0)
    assert r.summary["curtailed_mwh"] == pytest.approx(7.0)
    assert r.ledger["soc_end"].min() >= 0


# ---------------------------------------------------------------- end-to-end invariants
@pytest.fixture(scope="module")
def runs():
    prices = make_prices(date(2025, 6, 20), 16, seed=3)
    sim = Simulator(prices, SPEC, date(2025, 6, 28), date(2025, 7, 4))
    ops = [IdleOperator(), ThresholdOperator(), RollingOptimizerOperator(),
           RollingOptimizerOperator(use_dam=False), OracleOperator(False), OracleOperator(True)]
    for i, op in enumerate(ops):
        if isinstance(op, RollingOptimizerOperator) and not op.use_dam:
            op.name = "rolling_optimizer_rt_only"
    return {op.name: (op, sim.run(op)) for op in ops}


def test_idle_earns_zero(runs):
    assert runs["idle"][1].summary["net_profit"] == 0.0


def test_oracle_lp_matches_simulated_profit(runs):
    for name in ("oracle_rt_only", "oracle_two_settlement"):
        op, r = runs[name]
        assert op.lp.simultaneous_intervals == 0
        assert r.summary["net_profit"] == pytest.approx(op.lp.objective, rel=1e-6, abs=1e-3)
        assert r.summary["curtailed_mwh"] == pytest.approx(0, abs=1e-6)


def test_nobody_beats_the_oracle(runs):
    rt_bound = runs["oracle_rt_only"][1].summary["net_profit"]
    two_bound = runs["oracle_two_settlement"][1].summary["net_profit"]
    assert rt_bound <= two_bound + 1e-6
    for name in ("rule_threshold", "rolling_optimizer_rt_only"):
        assert runs[name][1].summary["net_profit"] <= rt_bound + 1e-6
    for name, (_, r) in runs.items():
        assert r.summary["net_profit"] <= two_bound + 1e-6, name


def test_physical_invariants_hold_in_every_run(runs):
    for name, (_, r) in runs.items():
        L = r.ledger
        assert (L["soc_end"] >= -1e-9).all() and (L["soc_end"] <= SPEC.energy_mwh + 1e-9).all(), name
        assert (L["charge_mw"] <= SPEC.power_mw + 1e-9).all() and (L["discharge_mw"] <= SPEC.power_mw + 1e-9).all()
        assert ((L["charge_mw"] == 0) | (L["discharge_mw"] == 0)).all(), name


# ---------------------------------------------------------------- leakage scramble test
class PeekingOperator(Operator):
    """Deliberately cheats by reading tomorrow's RT prices from the raw frame.
    The scramble test must catch it (proves the test has teeth)."""

    name = "peeking"

    def on_start(self, sim):
        self.raw = sim.window

    def rt_bids(self, obs):
        future = self.raw["rt_price"]
        future = future[future.index >= obs.now]
        hi = round(float(future.iloc[:96].quantile(0.75)), 2)
        return {h: BidCurve(sell=[Segment(min(hi, 9000.0), 100.0)]) for h in obs.target_hours}


def scramble_after(prices: pd.DataFrame, T: pd.Timestamp, seed=99) -> pd.DataFrame:
    """Replace every price that is unpublished at T (and not already realized) with noise."""
    rng = np.random.default_rng(seed)
    out = prices.copy()
    rt_mask = (out.index >= T) & (out["rt_publish"] > T)
    dam_mask = out["dam_publish"] > T
    out.loc[rt_mask, "rt_price"] = rng.normal(500, 300, rt_mask.sum())
    out.loc[dam_mask, "dam_price"] = rng.normal(500, 300, dam_mask.sum())
    return out


def decisions_until(result, T):
    return [(d["time"], d["kind"], round(d["soc"], 9), d["bids"]) for d in result.decisions if d["time"] <= T]


def leak_check(op_factory, T):
    prices = make_prices(date(2025, 6, 20), 16, seed=5)
    start, end = date(2025, 6, 28), date(2025, 7, 4)
    a = Simulator(prices, SPEC, start, end).run(op_factory())
    b = Simulator(scramble_after(prices, T), SPEC, start, end).run(op_factory())
    return decisions_until(a, T), decisions_until(b, T)


T_CHECK = local_ts(date(2025, 7, 1), 14, 30)


@pytest.mark.parametrize("factory", [ThresholdOperator, RollingOptimizerOperator,
                                     lambda: RollingOptimizerOperator(use_dam=False)])
def test_no_leakage(factory):
    a, b = leak_check(factory, T_CHECK)
    assert len(a) > 5
    assert a == b


def test_scramble_test_catches_a_cheater():
    a, b = leak_check(PeekingOperator, T_CHECK)
    assert a != b
