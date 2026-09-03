import math

from stockbot.config import RiskConfig
from stockbot.risk import kelly_fraction, position_size, r_multiple, round_price, round_shares, stop_and_target


def test_fixed_risk_formula():
    risk = RiskConfig(risk_per_trade_pct=1.0, max_position_pct=100.0)
    # 10k equity, 1% = $100 risk, $2 stop distance -> 50 shares
    assert position_size(10_000, 50.0, 2.0, risk) == 50.0


def test_position_capped_by_max_position_and_buying_power():
    risk = RiskConfig(risk_per_trade_pct=5.0, max_position_pct=25.0)
    # uncapped would be 500/1 = 500 shares = $25k notional; cap = 25% of 10k = $2.5k -> 50 shares
    assert position_size(10_000, 50.0, 1.0, risk) == 50.0
    assert position_size(10_000, 50.0, 1.0, risk, buying_power=1_000) == 20.0


def test_zero_when_stop_invalid():
    risk = RiskConfig()
    assert position_size(10_000, 50.0, 0.0, risk) == 0.0
    assert position_size(10_000, 50.0, float("nan"), risk) == 0.0
    assert position_size(0.0, 50.0, 1.0, risk) == 0.0


def test_fractional_and_whole_share_rounding():
    assert round_shares(12.9) == 12.0
    assert round_shares(12.9876, fractional=True) == 12.987
    assert round_shares(-1) == 0.0


def test_drawdown_throttle_halves_risk():
    risk = RiskConfig(risk_per_trade_pct=1.0, max_position_pct=100.0, dd_throttle_pct=10.0, dd_throttle_factor=0.5)
    assert position_size(10_000, 10.0, 1.0, risk, drawdown_pct=12.0) == 50.0
    assert position_size(10_000, 10.0, 1.0, risk, drawdown_pct=5.0) == 100.0


def test_kelly():
    assert math.isclose(kelly_fraction(0.6, 1.0), 0.2)
    assert kelly_fraction(0.3, 1.0) == 0.0
    risk = RiskConfig(sizing_model="kelly", kelly_fraction=0.5, risk_per_trade_pct=1.0, max_position_pct=100.0)
    # quarter... half-Kelly of 0.2 = 10%, but capped at 5x the base risk (5%) -> $500 / $1 = 500 shares
    assert position_size(10_000, 10.0, 1.0, risk, win_rate=0.6, payoff=1.0) == 500.0


def test_r_multiple_and_levels():
    assert r_multiple(100, 110, 95, "long") == 2.0
    assert r_multiple(100, 105, 110, "short") == -0.5
    assert stop_and_target(100, 5, 10, "long") == (95, 110)
    assert stop_and_target(100, 5, None, "short") == (105, None)


def test_round_price():
    assert round_price(123.456) == 123.46
    assert round_price(0.12345) == 0.1235
