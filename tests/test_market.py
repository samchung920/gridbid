"""Bid validation, price-taker clearing, and the DAM deliverability rule."""

import pytest

from gridbid.market import PRICE_CAP, PRICE_FLOOR, BidCurve, BidError, Segment, trim_dam_awards


def curve():
    return BidCurve(buy=[Segment(10, 60), Segment(-5, 40)], sell=[Segment(50, 30), Segment(200, 70)])


@pytest.mark.parametrize(
    "price,expected",
    [(-10, -100), (-5, -100), (0, -60), (10, -60), (10.01, 0), (49.99, 0), (50, 30), (199, 30), (200, 100), (5000, 100)],
)
def test_clearing(price, expected):
    assert curve().validate(100).cleared_net_mw(price) == pytest.approx(expected)


def test_self_schedule_always_clears():
    assert BidCurve.self_schedule(40).cleared_net_mw(PRICE_FLOOR) == 40
    assert BidCurve.self_schedule(-40).cleared_net_mw(PRICE_CAP) == -40
    assert BidCurve.idle().cleared_net_mw(123) == 0


@pytest.mark.parametrize(
    "bad",
    [
        BidCurve(sell=[Segment(10, 60), Segment(20, 60)]),  # 120 MW > 100 MW rating
        BidCurve(buy=[Segment(10, 101)]),
        BidCurve(buy=[Segment(50, 10)], sell=[Segment(50, 10)]),  # buy price not below sell price
        BidCurve(sell=[Segment(1, 1)] * 4),  # too many segments
        BidCurve(sell=[Segment(20000, 10)]),  # above price cap
        BidCurve(sell=[Segment(10, -5)]),  # negative MW
    ],
)
def test_invalid_curves_rejected(bad):
    with pytest.raises(BidError):
        bad.validate(100)


def test_round_trip_dict():
    c = curve()
    assert BidCurve.from_dict(c.to_dict()).to_dict() == c.to_dict()
    assert BidCurve.from_dict({"buy": [[10, 5]], "sell": [[90, 5]]}).validate(100).cleared_net_mw(95) == 5


def test_dam_trim_blocks_naked_selling():
    awards, trimmed = trim_dam_awards([100.0] * 24, power_mw=100, energy_mwh=200)
    assert sum(awards) == pytest.approx(200.0)  # only one battery's worth can be sold
    assert awards[:2] == [100.0, 100.0] and trimmed == 22


def test_dam_trim_allows_cycling():
    pattern = [-100, -100, 0, 100, 100, 0] * 4  # charge 200 then sell 200, four times
    awards, trimmed = trim_dam_awards(pattern, power_mw=100, energy_mwh=200)
    assert trimmed == 0 and awards == pattern


def test_dam_trim_caps_power():
    awards, _ = trim_dam_awards([250.0, -250.0], power_mw=100, energy_mwh=200)
    assert awards == [100.0, -100.0]
