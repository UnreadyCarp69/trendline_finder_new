"""EMA crossover / pullback trend following with an ADX strength filter."""
from __future__ import annotations

import pandas as pd

from ..indicators import adx, cross_above, cross_below, ema
from .base import Strategy


class TrendFollowing(Strategy):
    name = "trend_following"
    description = "Fast/slow EMA cross (or pullback resume) above the 200 EMA with ADX confirmation; ATR stop x2 / target x6."
    default_params = {
        "fast_len": 20,
        "slow_len": 50,
        "trend_len": 200,
        "adx_len": 14,
        "adx_min": 20.0,
        "entry_mode": "cross",     # cross | pullback
        "sl_mult": 2.0,
        "tp_mult": 6.0,
    }
    param_grid = {
        "fast_len": [10, 20],
        "slow_len": [50, 100],
        "adx_min": [15.0, 20.0, 25.0],
        "entry_mode": ["cross", "pullback"],
        "sl_mult": [1.5, 2.0, 3.0],
        "tp_mult": [0.0, 4.0, 6.0],
    }

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.p
        close = df["close"]
        df["ema_fast"] = ema(close, int(p["fast_len"]))
        df["ema_slow"] = ema(close, int(p["slow_len"]))
        df["ema_trend"] = ema(close, int(p["trend_len"]))
        df["adx"] = adx(df, int(p["adx_len"]))["adx"]
        strong = df["adx"] > float(p["adx_min"])
        up_trend = (close > df["ema_trend"]) & (df["ema_fast"] > df["ema_slow"])
        down_trend = (close < df["ema_trend"]) & (df["ema_fast"] < df["ema_slow"])

        if str(p["entry_mode"]) == "pullback":
            # price dipped below the fast EMA and reclaimed it while the trend is intact
            df["long_entry"] = cross_above(close, df["ema_fast"]) & up_trend & strong
            df["short_entry"] = cross_below(close, df["ema_fast"]) & down_trend & strong
        else:
            df["long_entry"] = cross_above(df["ema_fast"], df["ema_slow"]) & (close > df["ema_trend"]) & strong
            df["short_entry"] = cross_below(df["ema_fast"], df["ema_slow"]) & (close < df["ema_trend"]) & strong
        df["long_exit"] = cross_below(df["ema_fast"], df["ema_slow"])
        df["short_exit"] = cross_above(df["ema_fast"], df["ema_slow"])
        return df
