"""Donchian channel breakout with volume confirmation and a shorter channel exit."""
from __future__ import annotations

import pandas as pd

from ..indicators import donchian, ema, sma
from .base import Strategy


class Breakout(Strategy):
    name = "breakout"
    description = "Close above the N-bar high on above-average volume (above the 200 EMA); exit on the M-bar low."
    default_params = {
        "channel_len": 20,
        "exit_len": 10,
        "vol_mult": 1.2,           # volume must exceed vol_mult x 20-bar average (0 disables)
        "trend_len": 200,          # 0 disables
        "sl_mult": 2.0,
        "tp_mult": 0.0,            # breakouts usually run: no fixed target, use the channel exit / trailing stop
    }
    param_grid = {
        "channel_len": [20, 55],
        "exit_len": [10, 20],
        "vol_mult": [0.0, 1.2, 1.5],
        "sl_mult": [1.5, 2.0, 3.0],
        "tp_mult": [0.0, 4.0],
    }

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.p
        close = df["close"]
        chan = donchian(df, int(p["channel_len"]))
        exit_chan = donchian(df, int(p["exit_len"]))
        df["dc_upper"], df["dc_lower"] = chan["dc_upper"], chan["dc_lower"]
        df["exit_upper"], df["exit_lower"] = exit_chan["dc_upper"], exit_chan["dc_lower"]
        if float(p["vol_mult"]) > 0:
            vol_ok = df["volume"] > sma(df["volume"], 20) * float(p["vol_mult"])
        else:
            vol_ok = pd.Series(True, index=df.index)
        if int(p["trend_len"]) > 0:
            df["ema_trend"] = ema(close, int(p["trend_len"]))
            up, down = close > df["ema_trend"], close < df["ema_trend"]
        else:
            up = down = pd.Series(True, index=df.index)
        df["long_entry"] = (close > df["dc_upper"]) & vol_ok & up
        df["short_entry"] = (close < df["dc_lower"]) & vol_ok & down
        df["long_exit"] = close < df["exit_lower"]
        df["short_exit"] = close > df["exit_upper"]
        return df
