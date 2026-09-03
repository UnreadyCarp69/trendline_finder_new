import numpy as np
import pandas as pd

from stockbot import indicators as ind


def _df(closes, opens=None):
    closes = np.asarray(closes, dtype=float)
    opens = closes if opens is None else np.asarray(opens, dtype=float)
    idx = pd.date_range("2024-01-01", periods=len(closes), freq="B", tz="America/New_York")
    return pd.DataFrame({"open": opens, "high": np.maximum(opens, closes) + 0.5,
                         "low": np.minimum(opens, closes) - 0.5, "close": closes, "volume": 1000.0}, index=idx)


def test_sma_and_ema_basic():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    assert ind.sma(s, 3).tolist()[2:] == [2.0, 3.0, 4.0]
    assert np.isnan(ind.sma(s, 3).iloc[1])
    e = ind.ema(s, 3)
    assert np.isnan(e.iloc[1]) and e.iloc[-1] > e.iloc[-2]


def test_rsi_bounds_and_extremes():
    up = pd.Series(np.arange(1, 60, dtype=float))
    r = ind.rsi(up, 14)
    assert r.dropna().between(0, 100).all()
    assert r.iloc[-1] == 100.0
    down = pd.Series(np.arange(60, 1, -1, dtype=float))
    assert ind.rsi(down, 14).iloc[-1] < 1.0


def test_atr_positive_and_warmup():
    df = _df(np.linspace(100, 120, 50))
    a = ind.atr(df, 14)
    assert np.isnan(a.iloc[12]) and a.iloc[-1] > 0


def test_engulfing_patterns():
    # bar 1 red (open 12 close 10), bar 2 opens at 10 and closes above 12 -> bullish engulfing
    df = _df(closes=[11, 10, 13], opens=[10, 12, 10])
    bull = ind.bullish_engulfing(df)
    assert bull.tolist() == [False, False, True]
    df2 = _df(closes=[10, 12, 9], opens=[11, 10, 12])
    assert ind.bearish_engulfing(df2).tolist() == [False, False, True]


def test_cross_helpers():
    a = pd.Series([1.0, 2.0, 3.0, 2.0, 1.0])
    b = pd.Series([2.0, 2.0, 2.0, 2.0, 2.0])
    assert ind.cross_above(a, b).tolist() == [False, False, True, False, False]
    assert ind.cross_below(a, b).tolist() == [False, False, False, False, True]


def test_donchian_excludes_current_bar():
    df = _df(np.array([1, 2, 3, 4, 10, 5, 6], dtype=float))
    d = ind.donchian(df, 3)
    # upper at index 4 is the max high of bars 1..3, not including the spike at bar 4
    assert d["dc_upper"].iloc[4] == df["high"].iloc[1:4].max()


def test_adx_and_bollinger_shapes(bars):
    a = ind.adx(bars, 14)
    assert set(a.columns) == {"plus_di", "minus_di", "adx"}
    assert a["adx"].dropna().between(0, 100).all()
    b = ind.bollinger(bars["close"], 20, 2.0)
    valid = b.dropna()
    assert (valid["bb_upper"] >= valid["bb_mid"]).all() and (valid["bb_lower"] <= valid["bb_mid"]).all()
