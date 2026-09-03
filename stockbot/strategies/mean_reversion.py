"""EMA200 + RSI + engulfing-candle mean reversion with ATR stop / target.

This is the strategy family used in the "AI trading bot" videos this project mirrors, ported from
Pine Script to pandas and made stock-friendly (regime and liquidity filters come from the base class).
"""
from __future__ import annotations

import pandas as pd

from ..indicators import bearish_engulfing, bullish_engulfing, ema, rsi
from .base import Strategy


class MeanReversion(Strategy):
    name = "mean_reversion"
    description = "Engulfing reversal after an RSI extreme, relative to the 200 EMA; ATR stop x3 / target x5."
    default_params = {
        "ema_len": 200,
        "rsi_len": 14,
        "rsi_oversold": 30,
        "rsi_overbought": 70,
        "use_engulfing": True,     # False = enter when RSI crosses back through the threshold
        "trend_side": "below",     # below (original: buy extremes under the EMA) | above | any
        "exit_rsi": 0,             # >0 = also exit longs when RSI rises above this (shorts mirror)
        "sl_mult": 3.0,
        "tp_mult": 5.0,
    }
    param_grid = {
        "ema_len": [100, 200],
        "rsi_oversold": [25, 30, 35],
        "use_engulfing": [True, False],
        "trend_side": ["below", "above", "any"],
        "sl_mult": [2.0, 3.0],
        "tp_mult": [3.0, 5.0, 8.0],
    }

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.p
        close = df["close"]
        df["ema"] = ema(close, int(p["ema_len"]))
        df["rsi"] = rsi(close, int(p["rsi_len"]))
        prev_rsi = df["rsi"].shift(1)

        side = str(p["trend_side"]).lower()
        if side == "below":
            long_side, short_side = close < df["ema"], close > df["ema"]
        elif side == "above":
            long_side, short_side = close > df["ema"], close < df["ema"]
        else:
            long_side = short_side = pd.Series(True, index=df.index)

        if p["use_engulfing"]:
            long_trigger = bullish_engulfing(df) & (prev_rsi < p["rsi_oversold"])
            short_trigger = bearish_engulfing(df) & (prev_rsi > p["rsi_overbought"])
        else:
            long_trigger = (prev_rsi < p["rsi_oversold"]) & (df["rsi"] >= p["rsi_oversold"])
            short_trigger = (prev_rsi > p["rsi_overbought"]) & (df["rsi"] <= p["rsi_overbought"])

        df["long_entry"] = long_trigger & long_side
        df["short_entry"] = short_trigger & short_side
        exit_rsi = float(p["exit_rsi"])
        if exit_rsi > 0:
            df["long_exit"] = df["rsi"] > exit_rsi
            df["short_exit"] = df["rsi"] < (100.0 - exit_rsi)
        return df
