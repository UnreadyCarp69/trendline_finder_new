import numpy as np
import pandas as pd
import pytest

from stockbot.strategies import STRATEGIES, get_strategy, list_strategies, parse_params
from stockbot.strategies.base import SIGNAL_COLUMNS


@pytest.mark.parametrize("name", sorted(STRATEGIES))
def test_signals_have_required_columns(name, short_bars):
    sig = get_strategy(name).signals(short_bars)
    for col in SIGNAL_COLUMNS:
        assert col in sig.columns and sig[col].dtype == bool
    assert "stop_distance" in sig.columns and "target_distance" in sig.columns and "atr" in sig.columns
    assert len(sig) == len(short_bars)


@pytest.mark.parametrize("name", sorted(STRATEGIES))
def test_no_lookahead(name, bars):
    """Signals on a prefix of the data must equal the same rows computed on the full history."""
    k = 700
    strategy = get_strategy(name)
    full = strategy.signals(bars)
    prefix = strategy.signals(bars.iloc[:k])
    for col in SIGNAL_COLUMNS:
        assert full[col].iloc[:k].tolist() == prefix[col].tolist(), f"{name}.{col} looks ahead"
    np.testing.assert_allclose(full["stop_distance"].iloc[:k].fillna(-1).to_numpy(),
                               prefix["stop_distance"].fillna(-1).to_numpy())


def test_every_strategy_produces_some_signal(bars):
    for name in STRATEGIES:
        sig = get_strategy(name).signals(bars)
        assert sig["long_entry"].sum() + sig["short_entry"].sum() > 0, f"{name} never fires on synthetic data"


def test_unknown_param_rejected():
    with pytest.raises(ValueError):
        get_strategy("mean_reversion", bogus=1)
    with pytest.raises(ValueError):
        get_strategy("does_not_exist")


def test_parse_params_types():
    p = parse_params("a=1,b=2.5,c=true,d=below,e=False")
    assert p == {"a": 1, "b": 2.5, "c": True, "d": "below", "e": False}
    assert parse_params("") == {}


def test_regime_filter_blocks_longs(bars):
    strategy = get_strategy("breakout", vol_mult=0.0, trend_len=0)
    off = pd.Series(False, index=bars.index)
    sig = strategy.signals(bars, regime=off)
    assert sig["long_entry"].sum() == 0
    assert sig["short_entry"].sum() > 0  # shorts only allowed in risk-off


def test_mean_reversion_engulfing_rule():
    idx = pd.date_range("2024-01-01", periods=260, freq="B", tz="America/New_York")
    close = np.full(260, 100.0)
    close[200:250] = np.linspace(100, 70, 50)          # sell-off -> RSI < 30 and price under the EMA
    open_ = close.copy()
    open_[249] = close[249] + 0.5                         # bar 249 is a red candle ...
    open_[250] = close[249] - 0.2                         # ... bar 250 opens below its close ...
    close[250] = open_[249] + 1.0                         # ... and closes above its open (engulfing)
    close[251:] = close[250]
    open_[251:] = close[250]
    df = pd.DataFrame({"open": open_, "high": np.maximum(open_, close) + 0.3, "low": np.minimum(open_, close) - 0.3,
                       "close": close, "volume": 1e6}, index=idx)
    sig = get_strategy("mean_reversion").signals(df)
    assert bool(sig["long_entry"].iloc[250])
    assert sig["long_entry"].sum() == 1


def test_list_strategies_has_descriptions():
    assert all(desc for _, desc in list_strategies())
