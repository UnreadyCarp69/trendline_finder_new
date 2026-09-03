"""Market regime filter: only take longs when the broad market (SPY by default) is healthy.

This is the 'trade selection' improvement: it rejects marginal setups when the index is below its
long-term average, which is where most long mean-reversion and breakout trades in stocks fail.
"""
from __future__ import annotations

import pandas as pd

from .indicators import sma


def market_regime(benchmark: pd.DataFrame, fast_len: int = 50, slow_len: int = 200,
                  require_fast_above_slow: bool = False) -> pd.DataFrame:
    """Return a DataFrame with `risk_on` (bool) plus the moving averages used."""
    close = benchmark["close"]
    fast = sma(close, fast_len)
    slow = sma(close, slow_len)
    risk_on = close > slow
    if require_fast_above_slow:
        risk_on = risk_on & (fast > slow)
    risk_on = risk_on.where(slow.notna(), other=True)  # unknown regime (not enough history) = allowed
    return pd.DataFrame({"risk_on": risk_on.astype(bool), "bench_close": close, "sma_fast": fast, "sma_slow": slow})


def align_regime(regime: pd.Series, index: pd.Index, intraday: bool = False) -> pd.Series:
    """As-of align a (daily) regime series to another index. For intraday bars use yesterday's regime
    so today's not-yet-closed benchmark bar is never consulted (no lookahead)."""
    series = regime.astype(bool)
    if intraday:
        series = series.shift(1).fillna(True).astype(bool)
    aligned = series.reindex(series.index.union(index)).ffill().reindex(index)
    return aligned.fillna(True).astype(bool)
