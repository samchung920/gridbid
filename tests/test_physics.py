"""Battery physics: the limits the user asked for, checked directly and by fuzzing."""

import numpy as np
import pytest

from gridbid.battery import Battery, BatterySpec

DT = 0.25
SPEC = BatterySpec()  # 100 MW / 200 MWh, 0.93 / 0.93


def test_round_numbers():
    assert SPEC.power_mw == 100 and SPEC.energy_mwh == 200
    assert SPEC.soc_min == 0 and SPEC.soc_max == 200
    assert SPEC.round_trip_eff == pytest.approx(0.8649)


def test_charge_rate_limit():
    b = Battery(SPEC, soc=0.0)
    r = b.step(-150.0, DT)  # ask for 150 MW of charging
    assert r.charge_mw == 100.0 and r.discharge_mw == 0.0
    assert r.curtailed_mw == pytest.approx(50.0)
    assert b.soc == pytest.approx(100 * 0.93 * DT)


def test_discharge_rate_limit():
    b = Battery(SPEC, soc=200.0)
    r = b.step(250.0, DT)
    assert r.discharge_mw == 100.0 and r.curtailed_mw == pytest.approx(150.0)
    assert b.soc == pytest.approx(200 - 100 * DT / 0.93)


def test_cannot_exceed_capacity():
    b = Battery(SPEC, soc=199.0)
    r = b.step(-100.0, DT)
    assert r.charge_mw == pytest.approx(1.0 / (0.93 * DT))
    assert b.soc == pytest.approx(200.0)
    r = b.step(-100.0, DT)  # full: nothing more goes in
    assert r.charge_mw == 0.0 and b.soc == pytest.approx(200.0)


def test_cannot_go_negative():
    b = Battery(SPEC, soc=1.0)
    r = b.step(100.0, DT)
    assert r.discharge_mw == pytest.approx(1.0 * 0.93 / DT)
    assert b.soc == pytest.approx(0.0)
    r = b.step(100.0, DT)  # empty: nothing more comes out
    assert r.discharge_mw == 0.0 and b.soc == pytest.approx(0.0)


def test_one_hour_full_charge_from_empty():
    b = Battery(SPEC, soc=0.0)
    for _ in range(4):
        b.step(-100.0, DT)
    assert b.soc == pytest.approx(93.0)  # 100 MWh from the grid -> 93 MWh stored


def test_cycle_limit():
    spec = BatterySpec(max_cycles_per_day=0.5)  # at most 100 MWh discharged per day
    b = Battery(spec, soc=200.0)
    out = sum(b.step(100.0, DT).discharge_mw * DT for _ in range(12))
    assert out == pytest.approx(100.0)
    b.new_day()
    assert b.step(100.0, DT).discharge_mw > 0


def test_invalid_specs_rejected():
    with pytest.raises(ValueError):
        BatterySpec(power_mw=-1)
    with pytest.raises(ValueError):
        BatterySpec(charge_eff=1.2)
    with pytest.raises(ValueError):
        BatterySpec(initial_soc_frac=1.5)


def test_fuzz_invariants_and_energy_balance():
    rng = np.random.default_rng(1)
    b = Battery(SPEC)
    soc0 = b.soc
    charged = discharged = 0.0
    for req in rng.uniform(-300, 300, 20_000):
        r = b.step(float(req), DT)
        assert 0.0 <= r.charge_mw <= SPEC.power_mw
        assert 0.0 <= r.discharge_mw <= SPEC.power_mw
        assert r.charge_mw == 0.0 or r.discharge_mw == 0.0
        assert SPEC.soc_min <= b.soc <= SPEC.soc_max
        charged += r.charge_mw * DT
        discharged += r.discharge_mw * DT
    expected = soc0 + 0.93 * charged - discharged / 0.93
    assert b.soc == pytest.approx(expected, abs=1e-6)
