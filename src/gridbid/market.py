"""Bid curves, price-taker clearing, and the day-ahead deliverability rule.

A bid curve covers one hour and has up to MAX_SEGMENTS buy segments and up to
MAX_SEGMENTS sell segments:

  sell (price p, mw q): "discharge q MW if the clearing price is >= p"
  buy  (price p, mw q): "charge   q MW if the clearing price is <= p"

The battery is a price taker: the historical clearing price is unaffected by
its bids. A curve is valid when total sell MW <= power rating, total buy MW <=
power rating, and the highest buy price is below the lowest sell price, so a
single price can never clear both a buy and a sell.

Price bounds follow ERCOT's offer floor / cap order of magnitude. A sell at
PRICE_FLOOR always clears ("self-schedule discharge"); a buy at PRICE_CAP
always clears ("self-schedule charge").
"""

from __future__ import annotations

from dataclasses import dataclass, field

PRICE_FLOOR = -1000.0
PRICE_CAP = 10000.0
MAX_SEGMENTS = 3


class BidError(ValueError):
    pass


@dataclass(frozen=True)
class Segment:
    price: float
    mw: float


@dataclass
class BidCurve:
    buy: list[Segment] = field(default_factory=list)
    sell: list[Segment] = field(default_factory=list)

    # ---- construction helpers -------------------------------------------------
    @classmethod
    def idle(cls) -> "BidCurve":
        return cls()

    @classmethod
    def self_schedule(cls, net_mw: float) -> "BidCurve":
        """Price-insensitive: always discharge (net>0) or always charge (net<0)."""
        if net_mw > 0:
            return cls(sell=[Segment(PRICE_FLOOR, net_mw)])
        if net_mw < 0:
            return cls(buy=[Segment(PRICE_CAP, -net_mw)])
        return cls()

    @classmethod
    def from_dict(cls, d: dict) -> "BidCurve":
        def segs(key):
            out = []
            for item in d.get(key, []) or []:
                if isinstance(item, dict):
                    out.append(Segment(float(item["price"]), float(item["mw"])))
                else:
                    out.append(Segment(float(item[0]), float(item[1])))
            return out

        return cls(buy=segs("buy"), sell=segs("sell"))

    def to_dict(self) -> dict:
        return {
            "buy": [{"price": s.price, "mw": s.mw} for s in self.buy],
            "sell": [{"price": s.price, "mw": s.mw} for s in self.sell],
        }

    # ---- validation -------------------------------------------------------------
    def validate(self, power_mw: float) -> "BidCurve":
        for side in (self.buy, self.sell):
            if len(side) > MAX_SEGMENTS:
                raise BidError(f"at most {MAX_SEGMENTS} segments per side")
            for s in side:
                if not (PRICE_FLOOR <= s.price <= PRICE_CAP):
                    raise BidError(f"price {s.price} outside [{PRICE_FLOOR}, {PRICE_CAP}]")
                if s.mw < 0:
                    raise BidError("segment MW must be >= 0")
        if sum(s.mw for s in self.sell) > power_mw + 1e-6:
            raise BidError(f"total sell MW exceeds power rating {power_mw}")
        if sum(s.mw for s in self.buy) > power_mw + 1e-6:
            raise BidError(f"total buy MW exceeds power rating {power_mw}")
        if self.buy and self.sell:
            if max(s.price for s in self.buy) >= min(s.price for s in self.sell):
                raise BidError("highest buy price must be below lowest sell price")
        return self

    # ---- clearing ---------------------------------------------------------------
    def cleared_net_mw(self, price: float) -> float:
        """Net MW (sell positive) that clears at `price`."""
        sell = sum(s.mw for s in self.sell if price >= s.price)
        buy = sum(s.mw for s in self.buy if price <= s.price)
        return sell - buy


def trim_dam_awards(awards_mw: list[float], power_mw: float, energy_mwh: float) -> tuple[list[float], int]:
    """Day-ahead deliverability rule ("no naked day-ahead positions").

    A day's DAM position must look deliverable by the battery on its own: the
    cumulative energy position implied by the hourly awards (MWh, grid side,
    starting at 0 at midnight) may not swing by more than the battery's energy
    capacity E. Awards are processed in hour order and an hour that would
    break the rule is cut back to the largest amount that keeps the swing
    within E. Returns (awards, number of hours trimmed).

    This stops an operator from, for example, selling 100 MW in all 24 hours
    (2,400 MWh) with a 200 MWh battery, while still allowing day-ahead
    positions that are later settled against real-time prices. The rule
    ignores conversion losses so that the oracle LP can enforce exactly the
    same rule with linear constraints.
    """
    out: list[float] = []
    level = lo = hi = 0.0  # cumulative MWh sold so far (negative = bought)
    trimmed = 0
    for a in awards_mw:
        a = max(-power_mw, min(power_mw, float(a)))
        new = level - a  # selling lowers the stored-energy level
        if max(hi, new) - min(lo, new) > energy_mwh + 1e-9:
            a = max(0.0, level - (hi - energy_mwh)) if a > 0 else -max(0.0, (lo + energy_mwh) - level)
            new = level - a
            trimmed += 1
        level = new
        lo, hi = min(lo, level), max(hi, level)
        out.append(a)
    return out, trimmed
