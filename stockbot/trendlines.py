"""Support / resistance trendline detection.

Adapted from this repository's ``trendline_generator_new.py`` (the original crypto trendline finder)
into a parameterised, reusable function so it can drive a stock strategy without lookahead:
call it on a window of bars that ends at the bar you are evaluating.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Trendline:
    start: int          # index of the first extremum on the line (relative to the window)
    end: int            # index of the last extremum on the line
    y_start: float
    y_end: float
    kind: str           # "support" | "resistance"
    touches: int

    @property
    def slope(self) -> float:
        return (self.y_end - self.y_start) / (self.end - self.start)

    def value_at(self, x: float) -> float:
        return self.y_start + self.slope * (x - self.start)


def find_extrema(values: np.ndarray, window: int, kind: str) -> list[int]:
    """Indices that are the min (support) / max (resistance) of their +/- window neighbourhood."""
    n = len(values)
    out = []
    for j in range(n):
        lb = max(0, j - window)
        ub = min(n, j + window + 1)
        seg = values[lb:ub]
        if kind == "support":
            if seg.min() == values[j]:
                out.append(j)
        else:
            if seg.max() == values[j]:
                out.append(j)
    return out


def _tolerance(close: np.ndarray, ma_duration: int, touch_tolerance_factor: float) -> float:
    """dy = fraction of the close's deviation from its rolling mean (same recipe as the original)."""
    n = len(close)
    if n <= ma_duration:
        return touch_tolerance_factor * float(np.std(close)) if n > 1 else 0.0
    avg = float(np.sum(close[:ma_duration])) / ma_duration
    sm = 0.0
    for i in range(ma_duration, n):
        sm += (close[i] - avg) ** 2
        avg = (avg * ma_duration - close[i - ma_duration] + close[i]) / ma_duration
    std_dev = (sm / (n - ma_duration)) ** 0.5
    return touch_tolerance_factor * std_dev


def find_trendlines(
    high,
    low,
    close,
    kind: str = "support",
    extrema_window: int = 5,
    touch_requirement: int = 3,
    touch_tolerance_factor: float = 0.08,
    ma_duration: int = 20,
    breakout_tolerance_factor: float = 0.0,
) -> tuple[list[Trendline], list[int]]:
    """Return (trendlines, extrema_indices) for one side of the market.

    A line is kept when it joins at least ``touch_requirement`` extrema (endpoints included) within a
    vertical tolerance ``dy`` and no more than ``breakout_tolerance_factor`` of the spanned candles
    close beyond it. Only the longest valid line from each starting extremum is returned.
    """
    if kind not in ("support", "resistance"):
        raise ValueError("kind must be 'support' or 'resistance'")
    high = np.asarray(high, dtype=float)
    low = np.asarray(low, dtype=float)
    close = np.asarray(close, dtype=float)
    values = low if kind == "support" else high
    dy = _tolerance(close, ma_duration, touch_tolerance_factor)

    extrema: list[int] = []
    end_for_start: dict[int, int] = {}
    touches_for_start: dict[int, int] = {}

    for j in range(len(values)):
        lb = max(0, j - extrema_window)
        ub = min(len(values), j + extrema_window + 1)
        seg = values[lb:ub]
        is_ext = (seg.min() == values[j]) if kind == "support" else (seg.max() == values[j])
        if not is_ext:
            continue
        extrema.append(j)
        covered: set[int] = set()
        for ii, i in enumerate(extrema):
            if i == j:
                break
            if i in covered:
                continue
            y0 = values[i] - dy
            y1 = values[i] + dy
            slope = (values[j] - values[i]) / (j - i)
            current = []
            breakouts = 0
            for k in extrema[ii:]:
                lo_line = y0 + (k - i) * slope
                hi_line = y1 + (k - i) * slope
                if lo_line <= values[k] <= hi_line:
                    current.append(k)
                if kind == "support" and lo_line > values[k]:
                    breakouts += 1
                if kind == "resistance" and hi_line < values[k]:
                    breakouts += 1
            if breakouts <= (j - i + 1) * breakout_tolerance_factor and len(current) >= touch_requirement:
                end_for_start[i] = j
                touches_for_start[i] = len(current)
                covered.update(current)

    lines = [
        Trendline(start=i, end=j, y_start=float(values[i]), y_end=float(values[j]), kind=kind,
                  touches=touches_for_start[i])
        for i, j in end_for_start.items()
    ]
    lines.sort(key=lambda t: (t.start, t.end))
    return lines, extrema
