"""Market data: Yahoo Finance (free, for research), Alpaca (live), CSV files and synthetic series.

All loaders return a DataFrame with a tz-aware DatetimeIndex (America/New_York) and lowercase
columns: open, high, low, close, volume.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ET

INTERVALS = ("1m", "5m", "15m", "30m", "1h", "1d", "1wk")
YF_INTERVALS = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m", "1h": "1h", "1d": "1d", "1wk": "1wk"}
ALPACA_INTERVALS = {"1m": "1Min", "5m": "5Min", "15m": "15Min", "30m": "30Min", "1h": "1Hour",
                    "1d": "1Day", "1wk": "1Week"}
BARS_PER_YEAR = {"1m": 252 * 390, "5m": 252 * 78, "15m": 252 * 26, "30m": 252 * 13, "1h": 252 * 7,
                 "1d": 252, "1wk": 52}
BARS_PER_DAY = {"1m": 390, "5m": 78, "15m": 26, "30m": 13, "1h": 7, "1d": 1, "1wk": 0.2}


def normalize_interval(interval: str) -> str:
    key = str(interval).strip().lower()
    aliases = {"1min": "1m", "5min": "5m", "15min": "15m", "30min": "30m", "60m": "1h", "1hour": "1h",
               "60min": "1h", "1day": "1d", "d": "1d", "daily": "1d", "1w": "1wk", "1week": "1wk", "w": "1wk"}
    key = aliases.get(key, key)
    if key not in INTERVALS:
        raise ValueError(f"Unsupported interval '{interval}'. Use one of {INTERVALS}")
    return key


def interval_to_timedelta(interval: str) -> timedelta:
    return {"1m": timedelta(minutes=1), "5m": timedelta(minutes=5), "15m": timedelta(minutes=15),
            "30m": timedelta(minutes=30), "1h": timedelta(hours=1), "1d": timedelta(days=1),
            "1wk": timedelta(weeks=1)}[normalize_interval(interval)]


def bars_per_year(interval: str) -> int:
    return BARS_PER_YEAR[normalize_interval(interval)]


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase columns, float dtypes, ET timezone, sorted & de-duplicated index."""
    out = df.copy()
    out.columns = [str(c).strip().lower().replace(" ", "_") for c in out.columns]
    rename = {"adj_close": "adj_close", "vol": "volume", "timestamp": "time", "date": "time", "datetime": "time",
              "t": "time", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}
    out = out.rename(columns={k: v for k, v in rename.items() if k in out.columns})
    if "time" in out.columns:
        out["time"] = pd.to_datetime(out["time"], utc=True)
        out = out.set_index("time")
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index, utc=True)
    if out.index.tz is None:
        out.index = out.index.tz_localize(ET)
    else:
        out.index = out.index.tz_convert(ET)
    out.index.name = "time"
    if "volume" not in out.columns:
        out["volume"] = 0.0
    keep = ["open", "high", "low", "close", "volume"]
    missing = [c for c in keep if c not in out.columns]
    if missing:
        raise ValueError(f"OHLCV data is missing columns: {missing}")
    out = out[keep].astype(float)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.dropna(subset=["close"])
    return out


def load_csv(path: str | Path) -> pd.DataFrame:
    return normalize_ohlcv(pd.read_csv(path))


YF_MAX_DAYS = {"1m": 29, "5m": 59, "15m": 59, "30m": 59, "1h": 729, "1d": None, "1wk": None}


def fetch_yfinance(symbol: str, interval: str = "1d", start=None, end=None, period: str | None = None) -> pd.DataFrame:
    """Download bars from Yahoo Finance (adjusted prices). Intraday history is limited by Yahoo:
    ~30 days for 1m, 60 days for 5m-30m, 730 days for 1h."""
    import yfinance as yf  # imported lazily so research works without network deps loaded at import

    iv = normalize_interval(interval)
    yf_iv = YF_INTERVALS[iv]
    today = pd.Timestamp.now(tz=ET).normalize()
    max_days = YF_MAX_DAYS[iv]
    if start is None:
        if period and period != "max":
            days = _period_to_days(period)
        elif max_days is not None:
            days = max_days
        else:
            days = None
        start_ts = today - pd.Timedelta(days=days) if days is not None else None
    else:
        start_ts = pd.Timestamp(start)
        if start_ts.tzinfo is None:
            start_ts = start_ts.tz_localize(ET)
    if max_days is not None:
        floor = today - pd.Timedelta(days=max_days)
        if start_ts is None or start_ts < floor:
            start_ts = floor
    end_ts = None
    if end is not None:
        end_ts = pd.Timestamp(end)
        if end_ts.tzinfo is None:
            end_ts = end_ts.tz_localize(ET)
        end_ts = end_ts + pd.Timedelta(days=1)   # yfinance's end is exclusive

    ticker = yf.Ticker(symbol)
    kwargs = dict(interval=yf_iv, auto_adjust=True, actions=False)
    if start_ts is None:
        kwargs["period"] = "max"
    else:
        kwargs["start"] = start_ts.strftime("%Y-%m-%d")
    if end_ts is not None:
        kwargs["end"] = end_ts.strftime("%Y-%m-%d")
    df = ticker.history(**kwargs)
    if df is None or df.empty:
        raise ValueError(f"No data returned from Yahoo Finance for {symbol} ({yf_iv})")
    return normalize_ohlcv(df)


def _period_to_days(period: str) -> int:
    text = period.strip().lower()
    units = {"d": 1, "w": 7, "wk": 7, "mo": 30, "y": 365}
    for suffix in ("wk", "mo", "d", "w", "y"):
        if text.endswith(suffix):
            return int(float(text[: -len(suffix)]) * units[suffix])
    raise ValueError(f"Unsupported period '{period}'")


def drop_incomplete_bar(df: pd.DataFrame, interval: str, now: datetime | None = None) -> pd.DataFrame:
    """Remove the last bar if it has not closed yet (live data feeds return the forming bar)."""
    if df.empty:
        return df
    now = pd.Timestamp(now or pd.Timestamp.now(tz=ET))
    if now.tzinfo is None:
        now = now.tz_localize(ET)
    now = now.tz_convert(ET)
    last = df.index[-1]
    iv = normalize_interval(interval)
    if iv == "1d":
        bar_close = last.normalize() + pd.Timedelta(hours=16)
    elif iv == "1wk":
        bar_close = (last.normalize() + pd.Timedelta(days=4 - last.weekday())) + pd.Timedelta(hours=16)
    else:
        bar_close = last + interval_to_timedelta(iv)
    if now < bar_close:
        return df.iloc[:-1]
    return df


def synthetic_ohlcv(n: int = 1000, seed: int = 42, start: str = "2015-01-01", freq: str = "B",
                    start_price: float = 100.0, drift: float = 0.0004, vol: float = 0.015,
                    regime: str = "mixed") -> pd.DataFrame:
    """Random-walk OHLCV bars for tests and offline demos.

    ``regime`` = "mixed" alternates trending and mean-reverting stretches so every strategy gets signals.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start=start, periods=n, freq=freq, tz=ET) + pd.Timedelta(hours=9, minutes=30)
    noise = rng.normal(0.0, vol, size=n)
    rets = np.empty(n)
    block = 120
    for t in range(n):
        phase = (t // block) % 4 if regime == "mixed" else 0
        prev = rets[t - 1] if t > 0 else 0.0
        if phase == 0:        # steady up-trend
            rets[t] = drift + 0.0012 + 0.15 * prev + noise[t]
        elif phase == 1:      # mean-reverting chop
            rets[t] = drift - 0.45 * prev + noise[t]
        elif phase == 2:      # down-trend
            rets[t] = drift - 0.0010 + 0.15 * prev + noise[t]
        else:                 # quiet drift
            rets[t] = drift + 0.6 * noise[t]
    close = start_price * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[start_price], close[:-1]]) * (1 + rng.normal(0, vol / 4, size=n))
    spread = np.abs(rng.normal(0, vol * 0.8, size=n)) * close
    high = np.maximum(open_, close) + spread
    low = np.maximum(np.minimum(open_, close) - spread, 0.01)
    volume = rng.integers(500_000, 5_000_000, size=n).astype(float)
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)
    df.index.name = "time"
    return df


class DataLoader:
    """Single entry point used by the CLI, backtester and live trader.

    source: "auto" (Alpaca when a broker is supplied, else Yahoo), "yfinance", "alpaca", "csv", "synthetic".
    """

    def __init__(self, source: str = "auto", broker=None, cache_dir: str | Path | None = "data_cache",
                 use_cache: bool = True, csv_dir: str | Path = "data"):
        self.source = source
        self.broker = broker
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.use_cache = use_cache and self.cache_dir is not None
        self.csv_dir = Path(csv_dir)
        self._memory: dict[str, pd.DataFrame] = {}

    def _resolved_source(self) -> str:
        if self.source == "auto":
            return "alpaca" if self.broker is not None else "yfinance"
        return self.source

    def _cache_path(self, key: str) -> Path:
        digest = hashlib.md5(key.encode()).hexdigest()[:10]
        safe = key.replace("/", "_").replace(":", "-")
        return self.cache_dir / f"{safe}-{digest}.csv"

    def get(self, symbol: str, interval: str = "1d", start=None, end=None, lookback_bars: int | None = None,
            period: str | None = None) -> pd.DataFrame:
        symbol = symbol.upper()
        interval = normalize_interval(interval)
        source = self._resolved_source()
        key = f"{source}-{symbol}-{interval}-{start}-{end}-{period}-{lookback_bars}"
        if key in self._memory:
            return self._memory[key].copy()

        cacheable = self.use_cache and source in ("yfinance", "alpaca") and end is not None
        if cacheable:
            path = self._cache_path(key)
            if path.exists():
                df = load_csv(path)
                self._memory[key] = df
                return df.copy()

        if source == "synthetic":
            df = synthetic_ohlcv(n=lookback_bars or 1500, seed=abs(hash(symbol)) % (2 ** 31))
        elif source == "csv":
            df = load_csv(self.csv_dir / f"{symbol}.csv")
            if start is not None:
                df = df[df.index >= pd.Timestamp(start, tz=ET)]
            if end is not None:
                df = df[df.index <= pd.Timestamp(end, tz=ET)]
        elif source == "alpaca":
            if self.broker is None:
                raise ValueError("Alpaca data source needs a broker instance")
            df = self.broker.get_bars(symbol, interval, start=start, end=end, limit=lookback_bars)
        elif source == "yfinance":
            if lookback_bars and start is None and end is None and period is None:
                period = _period_for_lookback(interval, lookback_bars)
            df = fetch_yfinance(symbol, interval, start=start, end=end, period=period)
        else:
            raise ValueError(f"Unknown data source '{source}'")

        if lookback_bars:
            df = df.iloc[-lookback_bars:]
        if cacheable:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            df.to_csv(self._cache_path(key))
        self._memory[key] = df
        return df.copy()


def _period_for_lookback(interval: str, bars: int) -> str:
    """Calendar days (as a 'Nd' period) needed to cover `bars` bars, including weekends and holidays."""
    per_day = BARS_PER_DAY[interval]
    days = int(bars / per_day * 1.6) + 5
    return "max" if days > 3650 else f"{days}d"
