"""Trendline breakout: buy when price closes above a resistance trendline joining recent swing highs.

Trendlines come from this repository's own extrema-joining algorithm (see stockbot/trendlines.py).
For every bar the lines are computed on a trailing window that ends at that bar, so the backtest never
sees the future; live trading runs the same code on the latest window.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..trendlines import find_trendlines
from .base import Strategy


class TrendlineBreakout(Strategy):
    name = "trendline_breakout"
    description = "Close breaks above a multi-touch resistance trendline (or bounces off support); ATR stop x2 / target x4."
    default_params = {
        "lookback": 250,
        "extrema_window": 5,
        "touch_requirement": 3,
        "touch_tolerance_factor": 0.08,
        "ma_duration": 20,
        "breakout_tolerance_factor": 0.0,
        "live_fraction": 0.6,        # only lines whose last touch is in the latest part of the window
        "recompute_every": 5,        # recompute lines every N bars (1 = every bar, slower)
        "confirm_pct": 0.0,          # close must exceed the line by this percent
        "use_support_bounce": False, # also buy bounces off a support line
        "exit_on_reclaim": False,    # exit if price closes back below the broken line
        "sl_mult": 2.0,
        "tp_mult": 4.0,
    }
    param_grid = {
        "extrema_window": [4, 6, 9],
        "touch_requirement": [3, 4],
        "touch_tolerance_factor": [0.05, 0.08, 0.12],
        "confirm_pct": [0.0, 0.5],
        "sl_mult": [1.5, 2.0, 3.0],
        "tp_mult": [3.0, 4.0, 6.0],
    }

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.p
        n = len(df)
        high = df["high"].to_numpy(dtype=float)
        low = df["low"].to_numpy(dtype=float)
        close = df["close"].to_numpy(dtype=float)
        open_ = df["open"].to_numpy(dtype=float)
        lookback = int(p["lookback"])
        live_from = int(lookback * float(p["live_fraction"]))
        every = max(1, int(p["recompute_every"]))
        confirm = 1.0 + float(p["confirm_pct"]) / 100.0
        tol = float(p["touch_tolerance_factor"])
        kwargs = dict(
            extrema_window=int(p["extrema_window"]),
            touch_requirement=int(p["touch_requirement"]),
            touch_tolerance_factor=tol,
            ma_duration=int(p["ma_duration"]),
            breakout_tolerance_factor=float(p["breakout_tolerance_factor"]),
        )

        long_entry = np.zeros(n, dtype=bool)
        short_entry = np.zeros(n, dtype=bool)
        long_exit = np.zeros(n, dtype=bool)
        short_exit = np.zeros(n, dtype=bool)
        res_level = np.full(n, np.nan)
        sup_level = np.full(n, np.nan)

        res_lines: list = []
        sup_lines: list = []
        offset = 0
        broken_line = None      # (offset, line) of the last line we broke, for exit_on_reclaim
        for t in range(lookback - 1, n):
            if (t - (lookback - 1)) % every == 0:
                offset = t - lookback + 1
                w = slice(offset, t + 1)
                res_all, _ = find_trendlines(high[w], low[w], close[w], "resistance", **kwargs)
                sup_all, _ = find_trendlines(high[w], low[w], close[w], "support", **kwargs)
                res_lines = [ln for ln in res_all if ln.end >= live_from]
                sup_lines = [ln for ln in sup_all if ln.end >= live_from]
            x = t - offset
            if x <= 0:
                continue

            nearest_res = np.inf
            for ln in res_lines:
                y_now, y_prev = ln.value_at(x), ln.value_at(x - 1)
                if y_now > close[t] and y_now < nearest_res:
                    nearest_res = y_now
                if close[t] > y_now * confirm and close[t - 1] <= y_prev:
                    long_entry[t] = True
                    res_level[t] = y_now
                    broken_line = (offset, ln)
            if np.isfinite(nearest_res) and np.isnan(res_level[t]):
                res_level[t] = nearest_res

            nearest_sup = -np.inf
            for ln in sup_lines:
                y_now, y_prev = ln.value_at(x), ln.value_at(x - 1)
                if y_now < close[t] and y_now > nearest_sup:
                    nearest_sup = y_now
                if p["use_support_bounce"]:
                    band = abs(y_now) * max(tol, 0.005)
                    if low[t] <= y_now + band and close[t] > y_now and close[t] > open_[t]:
                        long_entry[t] = True
                        sup_level[t] = y_now
                if close[t] < y_now / confirm and close[t - 1] >= y_prev:
                    short_entry[t] = True
                    sup_level[t] = y_now
            if np.isfinite(nearest_sup) and np.isnan(sup_level[t]):
                sup_level[t] = nearest_sup

            if p["exit_on_reclaim"] and broken_line is not None:
                b_off, ln = broken_line
                if close[t] < ln.value_at(t - b_off):
                    long_exit[t] = True
                    broken_line = None

        df["long_entry"] = long_entry
        df["short_entry"] = short_entry
        df["long_exit"] = long_exit
        df["short_exit"] = short_exit
        df["resistance"] = res_level
        df["support"] = sup_level
        return df
