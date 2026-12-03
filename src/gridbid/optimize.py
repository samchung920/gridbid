"""Linear-programming dispatch (HiGHS via scipy). Used by the oracle and the
rolling optimizer, and exposed to LLM agents as a tool.

Decision variables over N 15-minute intervals and H hours:
  c_t, d_t in [0, P]          charge / discharge MW (grid side)
  s_t in [soc_min, soc_max]   stored energy at the END of interval t
  a_j in [-P, P]              DAM award in hour j (sell positive), optional
  lo_k                        per-day lower edge of the DAM deliverability band

  s_t = s_{t-1} + eta_c * c_t * dt - d_t * dt / eta_d
  DAM: cumulative position L_j = -sum_{i<=j in day k} a_i must stay inside
       [lo_k, lo_k + E] together with L = 0 at midnight (same rule as
       market.trim_dam_awards).

Objective (maximize):
  sum_t (d_t - c_t) * rt_t * dt - wear * d_t * dt + sum_j a_j * (dam_j - sum_{t in j} rt_t * dt)
which is exactly the two-settlement profit used by the simulator.

No binary variables: with a positive wear cost, charging and discharging in
the same interval is never profitable at the prices in the data, and the
oracle check in the smoke test verifies that this held.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from .battery import BatterySpec


@dataclass
class LPResult:
    charge: np.ndarray
    discharge: np.ndarray
    soc: np.ndarray
    dam: np.ndarray  # hourly awards (zeros if DAM disabled)
    objective: float
    status: str
    simultaneous_intervals: int

    @property
    def net(self) -> np.ndarray:
        return self.discharge - self.charge


def solve_dispatch(
    spec: BatterySpec,
    rt_prices: np.ndarray,
    soc0: float,
    dt_h: float = 0.25,
    dam_prices: np.ndarray | None = None,
    hour_of_interval: np.ndarray | None = None,
    day_of_hour: np.ndarray | None = None,
    terminal_soc_min: float | None = None,
    wear_cost: float | None = None,
    power_limits: np.ndarray | None = None,
) -> LPResult:
    """Maximize profit for known (or forecast) prices.

    rt_prices: per interval. If dam_prices is given (per hour), the LP also
    chooses DAM awards; hour_of_interval maps each interval to its hour index
    and day_of_hour maps each hour to a day index (for the deliverability rule).
    power_limits: optional per-interval cap on |net| (e.g. hours already
    committed elsewhere); defaults to the power rating.
    """
    rt = np.asarray(rt_prices, float)
    n = len(rt)
    P, E = spec.power_mw, spec.energy_mwh
    ec, ed = spec.charge_eff, spec.discharge_eff
    wear = spec.degradation_cost_per_mwh if wear_cost is None else wear_cost
    use_dam = dam_prices is not None
    H = len(dam_prices) if use_dam else 0
    K = int(day_of_hour.max()) + 1 if use_dam else 0
    nv = 3 * n + H + K
    ic, id_, is_ = 0, n, 2 * n
    ia, ilo = 3 * n, 3 * n + H

    cost = np.zeros(nv)  # linprog minimizes
    cost[ic:ic + n] = rt * dt_h
    cost[id_:id_ + n] = -rt * dt_h + wear * dt_h
    if use_dam:
        hour_rt = np.bincount(hour_of_interval, weights=rt * dt_h, minlength=H)
        cost[ia:ia + H] = -(np.asarray(dam_prices, float) - hour_rt)

    pl = np.full(n, P) if power_limits is None else np.minimum(P, power_limits)
    bounds = [(0, x) for x in pl] + [(0, x) for x in pl] + [(spec.soc_min, spec.soc_max)] * n
    band = E / ec  # DAM deliverability band (grid-side MWh), same as market.trim_dam_awards caller
    bounds += [(-P, P)] * H + [(-band, 0)] * K

    # SOC dynamics (equalities)
    r = np.arange(n)
    rows = np.concatenate([r, r, r, r[1:]])
    cols = np.concatenate([is_ + r, ic + r, id_ + r, is_ + r[1:] - 1])
    vals = np.concatenate([np.ones(n), np.full(n, -ec * dt_h), np.full(n, dt_h / ed), -np.ones(n - 1)])
    A_eq = sp.csr_matrix((vals, (rows, cols)), shape=(n, nv))
    b_eq = np.zeros(n)
    b_eq[0] = soc0

    ub_rows, ub_cols, ub_vals, b_ub = [], [], [], []
    row = 0
    if terminal_soc_min is not None:
        ub_rows.append(row); ub_cols.append(is_ + n - 1); ub_vals.append(-1.0)
        b_ub.append(-min(terminal_soc_min, spec.soc_max)); row += 1
    if use_dam:
        # L_j = -sum_{i<=j, same day} a_i ; need lo_k <= L_j <= lo_k + E
        for k in range(K):
            hours = np.where(day_of_hour == k)[0]
            for m, j in enumerate(hours):
                prefix = hours[: m + 1]
                # -sum a - lo <= E   and   sum a + lo <= 0
                ub_rows += [row] * (len(prefix) + 1); ub_cols += list(ia + prefix) + [ilo + k]
                ub_vals += [-1.0] * len(prefix) + [-1.0]; b_ub.append(band); row += 1
                ub_rows += [row] * (len(prefix) + 1); ub_cols += list(ia + prefix) + [ilo + k]
                ub_vals += [1.0] * len(prefix) + [1.0]; b_ub.append(0.0); row += 1
    A_ub_base = sp.csr_matrix((ub_vals, (ub_rows, ub_cols)), shape=(row, nv))
    b_ub_base = np.array(b_ub, float)

    # Solve as an LP first. If the solution charges and discharges in the same
    # interval (only ever profitable at negative prices with low wear cost),
    # add a binary z_t for those intervals (c_t <= P z_t, d_t <= P (1 - z_t))
    # and re-solve as a MILP, repeating until no interval does both.
    binary_t = np.zeros(0, dtype=int)
    for _ in range(10):
        nb = len(binary_t)
        cost_full = np.concatenate([cost, np.zeros(nb)])
        bounds_full = bounds + [(0, 1)] * nb
        A_ub, b_full = A_ub_base, b_ub_base
        A_eq_full = A_eq
        if nb:
            k = np.arange(nb)
            zc = nv + k
            rows_b = np.concatenate([2 * k, 2 * k, 2 * k + 1, 2 * k + 1])
            cols_b = np.concatenate([ic + binary_t, zc, id_ + binary_t, zc])
            vals_b = np.concatenate([np.ones(nb), -pl[binary_t], np.ones(nb), pl[binary_t]])
            extra = sp.csr_matrix((vals_b, (rows_b, cols_b)), shape=(2 * nb, nv + nb))
            A_ub = sp.vstack([sp.hstack([A_ub_base, sp.csr_matrix((row, nb))]), extra]).tocsr()
            # row 2k: c_t - P z <= 0 ; row 2k+1: d_t + P z <= P
            b_extra = np.column_stack([np.zeros(nb), pl[binary_t]]).ravel()
            b_full = np.concatenate([b_ub_base, b_extra])
            A_eq_full = sp.hstack([A_eq, sp.csr_matrix((n, nb))]).tocsr()
        integrality = np.concatenate([np.zeros(nv), np.ones(nb)]) if nb else None
        res = linprog(cost_full, A_ub=A_ub if A_ub.shape[0] else None, b_ub=b_full if A_ub.shape[0] else None,
                      A_eq=A_eq_full, b_eq=b_eq, bounds=bounds_full, method="highs", integrality=integrality)
        if res.status != 0:
            raise RuntimeError(f"LP failed: {res.message}")
        x = res.x
        c, d = x[ic:ic + n], x[id_:id_ + n]
        both = np.where((c > 1e-6) & (d > 1e-6))[0]
        if len(both) == 0:
            break
        binary_t = np.union1d(binary_t, both)
    simult = int(np.sum((c > 1e-6) & (d > 1e-6)))
    return LPResult(c, d, x[is_:is_ + n], x[ia:ia + H] if use_dam else np.zeros(0), -res.fun, res.message, simult)
