"""Technical indicators in pure pandas (no TA-Lib), matching Pine Script conventions where sensible."""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, length: int) -> pd.Series:
    return series.rolling(length, min_periods=length).mean()


def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False, min_periods=length).mean()


def rma(series: pd.Series, length: int) -> pd.Series:
    """Wilder's moving average (Pine `ta.rma`)."""
    return series.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()


def rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = rma(gain, length)
    avg_loss = rma(loss, length)
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    out = out.where(avg_loss != 0.0, 100.0)
    out[avg_gain.isna() | avg_loss.isna()] = np.nan
    return out


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    ranges = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()],
        axis=1,
    )
    tr = ranges.max(axis=1)
    tr.iloc[0] = df["high"].iloc[0] - df["low"].iloc[0]
    return tr


def atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    return rma(true_range(df), length)


def adx(df: pd.DataFrame, length: int = 14) -> pd.DataFrame:
    """Returns a DataFrame with columns plus_di, minus_di, adx."""
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    tr_smooth = rma(true_range(df), length)
    plus_di = 100.0 * rma(plus_dm, length) / tr_smooth
    minus_di = 100.0 * rma(minus_dm, length) / tr_smooth
    denom = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / denom
    return pd.DataFrame({"plus_di": plus_di, "minus_di": minus_di, "adx": rma(dx, length)})


def bollinger(close: pd.Series, length: int = 20, mult: float = 2.0) -> pd.DataFrame:
    mid = sma(close, length)
    std = close.rolling(length, min_periods=length).std(ddof=0)
    return pd.DataFrame({"bb_mid": mid, "bb_upper": mid + mult * std, "bb_lower": mid - mult * std})


def donchian(df: pd.DataFrame, length: int = 20) -> pd.DataFrame:
    """Channel of the *previous* `length` bars (excludes the current bar so breakouts are detectable)."""
    upper = df["high"].rolling(length, min_periods=length).max().shift(1)
    lower = df["low"].rolling(length, min_periods=length).min().shift(1)
    return pd.DataFrame({"dc_upper": upper, "dc_lower": lower, "dc_mid": (upper + lower) / 2.0})


def bullish_engulfing(df: pd.DataFrame) -> pd.Series:
    """Prior bar red, current opens at/below prior close and closes above prior open."""
    o, c = df["open"], df["close"]
    po, pc = o.shift(1), c.shift(1)
    return ((o <= pc) & (c > po) & (po > pc)).fillna(False)


def bearish_engulfing(df: pd.DataFrame) -> pd.Series:
    o, c = df["open"], df["close"]
    po, pc = o.shift(1), c.shift(1)
    return ((o >= pc) & (c < po) & (po < pc)).fillna(False)


def cross_above(a: pd.Series, b: pd.Series) -> pd.Series:
    return ((a > b) & (a.shift(1) <= b.shift(1))).fillna(False)


def cross_below(a: pd.Series, b: pd.Series) -> pd.Series:
    return ((a < b) & (a.shift(1) >= b.shift(1))).fillna(False)


def zscore(series: pd.Series, length: int = 20) -> pd.Series:
    mean = series.rolling(length, min_periods=length).mean()
    std = series.rolling(length, min_periods=length).std(ddof=0).replace(0.0, np.nan)
    return (series - mean) / std


def roc(series: pd.Series, length: int = 10) -> pd.Series:
    return series.pct_change(length) * 100.0


def dollar_volume(df: pd.DataFrame, length: int = 20) -> pd.Series:
    return (df["close"] * df["volume"]).rolling(length, min_periods=1).mean()


def slope(series: pd.Series, length: int = 10) -> pd.Series:
    """Percent change over `length` bars, a cheap slope proxy for trend direction."""
    return (series / series.shift(length) - 1.0) * 100.0
