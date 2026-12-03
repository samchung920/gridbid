"""Battery physics. The simulator, not the operator, enforces every limit here.

Sign convention (grid side, MW):
  charge    c >= 0  : power drawn from the grid
  discharge d >= 0  : power injected to the grid
  net = d - c       : positive means selling energy

State of charge (MWh, stored energy):
  soc[t+1] = soc[t] + eta_c * c * dt - d * dt / eta_d
  0 <= soc_min <= soc <= soc_max <= energy_mwh
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

TOL = 1e-6


@dataclass(frozen=True)
class BatterySpec:
    name: str = "100MW_200MWh"
    power_mw: float = 100.0  # max charge rate = max discharge rate (grid side)
    energy_mwh: float = 200.0  # nameplate usable energy
    soc_min_frac: float = 0.0  # stored energy can never go below this
    soc_max_frac: float = 1.0  # ... or above this
    charge_eff: float = 0.93  # grid -> storage
    discharge_eff: float = 0.93  # storage -> grid (round trip = 0.8649)
    initial_soc_frac: float = 0.5
    degradation_cost_per_mwh: float = 10.0  # $ per MWh discharged to grid
    max_cycles_per_day: float | None = None  # optional warranty-style limit

    def __post_init__(self):
        if self.power_mw <= 0 or self.energy_mwh <= 0:
            raise ValueError("power and energy must be positive")
        if not 0 <= self.soc_min_frac < self.soc_max_frac <= 1:
            raise ValueError("need 0 <= soc_min_frac < soc_max_frac <= 1")
        if not (0 < self.charge_eff <= 1 and 0 < self.discharge_eff <= 1):
            raise ValueError("efficiencies must be in (0, 1]")
        if not self.soc_min_frac <= self.initial_soc_frac <= self.soc_max_frac:
            raise ValueError("initial SOC outside limits")

    @property
    def soc_min(self) -> float:
        return self.soc_min_frac * self.energy_mwh

    @property
    def soc_max(self) -> float:
        return self.soc_max_frac * self.energy_mwh

    @property
    def initial_soc(self) -> float:
        return self.initial_soc_frac * self.energy_mwh

    @property
    def round_trip_eff(self) -> float:
        return self.charge_eff * self.discharge_eff

    @property
    def duration_h(self) -> float:
        return self.energy_mwh / self.power_mw

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "BatterySpec":
        return cls(**yaml.safe_load(Path(path).read_text()))


@dataclass
class StepResult:
    charge_mw: float
    discharge_mw: float
    soc_start: float
    soc_end: float
    requested_net_mw: float
    curtailed_mw: float  # |requested - delivered|, from power or SOC limits


class Battery:
    """Stateful battery. `step` turns a requested net MW into a feasible dispatch."""

    def __init__(self, spec: BatterySpec, soc: float | None = None):
        self.spec = spec
        self.soc = spec.initial_soc if soc is None else soc
        self.discharged_mwh_today = 0.0
        self._check_soc()

    def _check_soc(self):
        s = self.spec
        if not (s.soc_min - TOL <= self.soc <= s.soc_max + TOL):
            raise AssertionError(f"SOC {self.soc} outside [{s.soc_min}, {s.soc_max}]")

    def max_charge_mw(self, dt_h: float) -> float:
        s = self.spec
        headroom = (s.soc_max - self.soc) / (s.charge_eff * dt_h)
        return max(0.0, min(s.power_mw, headroom))

    def max_discharge_mw(self, dt_h: float) -> float:
        s = self.spec
        available = (self.soc - s.soc_min) * s.discharge_eff / dt_h
        limit = min(s.power_mw, available)
        if s.max_cycles_per_day is not None:
            budget = s.max_cycles_per_day * s.energy_mwh - self.discharged_mwh_today
            limit = min(limit, max(0.0, budget) / dt_h)
        return max(0.0, limit)

    def new_day(self):
        self.discharged_mwh_today = 0.0

    def step(self, requested_net_mw: float, dt_h: float) -> StepResult:
        s = self.spec
        soc0 = self.soc
        if requested_net_mw >= 0:
            d = min(requested_net_mw, self.max_discharge_mw(dt_h))
            c = 0.0
        else:
            c = min(-requested_net_mw, self.max_charge_mw(dt_h))
            d = 0.0
        self.soc = soc0 + s.charge_eff * c * dt_h - d * dt_h / s.discharge_eff
        # clamp float noise only; real violations raise
        if s.soc_min - TOL <= self.soc < s.soc_min:
            self.soc = s.soc_min
        if s.soc_max < self.soc <= s.soc_max + TOL:
            self.soc = s.soc_max
        self._check_soc()
        assert 0 <= c <= s.power_mw + TOL and 0 <= d <= s.power_mw + TOL
        assert c == 0 or d == 0, "simultaneous charge and discharge"
        self.discharged_mwh_today += d * dt_h
        delivered = d - c
        return StepResult(c, d, soc0, self.soc, requested_net_mw, abs(requested_net_mw - delivered))
