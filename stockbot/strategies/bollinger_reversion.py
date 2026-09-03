"""Bollinger Band snap-back: buy closes below the lower band with RSI oversold, exit at the mid band."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import bollinger, cross_above, cross_below, ema, rsi
from .base import Strategy


class BollingerReversion(Strategy):
    name = "bollinger_reversion"
    description = "Close outside the Bollinger band + RSI extreme, in the direction of the 200 EMA; exit at mid band."
    default_params = {
        "bb_len": 20,
        "bb_std": 2.0,
        "rsi_len": 14,
        "rsi_oversold": 30,
        "rsi_overbought": 70,
        "trend_len": 200,          # 0 disables the trend filter
        "exit_at_mid": True,
        "sl_mult": 2.0,
        "tp_mult": 0.0,            # 0 = no fixed target, rely on the mid-band exit
    }
    param_grid = {
        "bb_len": [20, 30],
        "bb_std": [2.0, 2.5],
        "rsi_oversold": [25, 30, 35],
        "trend_len": [0, 200],
        "sl_mult": [1.5, 2.0, 3.0],
    }

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.p
        close = df["close"]
        bands = bollinger(close, int(p["bb_len"]), float(p["bb_std"]))
        df[["bb_mid", "bb_upper", "bb_lower"]] = bands[["bb_mid", "bb_upper", "bb_lower"]]
        df["rsi"] = rsi(close, int(p["rsi_len"]))
        if int(p["trend_len"]) > 0:
            df["ema_trend"] = ema(close, int(p["trend_len"]))
            up, down = close > df["ema_trend"], close < df["ema_trend"]
        else:
            up = down = pd.Series(True, index=df.index)
        df["long_entry"] = (close < df["bb_lower"]) & (df["rsi"] < p["rsi_oversold"]) & up
        df["short_entry"] = (close > df["bb_upper"]) & (df["rsi"] > p["rsi_overbought"]) & down
        if p["exit_at_mid"]:
            df["long_exit"] = cross_above(close, df["bb_mid"])
            df["short_exit"] = cross_below(close, df["bb_mid"])
        return df
