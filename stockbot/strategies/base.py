"""Strategy base class. A strategy turns OHLCV bars into signal columns:

    long_entry, short_entry, long_exit, short_exit   (bool)
    stop_distance, target_distance                   (price units, ATR multiples by default)

Everything downstream (backtester, live trader, webhook) only relies on those columns, exactly like
a TradingView alert that carries the stop and take-profit with it.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..indicators import atr, dollar_volume

SIGNAL_COLUMNS = ("long_entry", "short_entry", "long_exit", "short_exit")

COMMON_PARAMS: dict[str, Any] = {
    "atr_len": 14,
    "sl_mult": 3.0,            # stop = entry -/+ atr * sl_mult
    "tp_mult": 5.0,            # target = entry +/- atr * tp_mult (0 disables the target)
    "min_atr_pct": 0.0,        # skip dead stocks: require ATR / close * 100 >= this
    "min_dollar_volume": 0.0,  # skip illiquid stocks: 20-bar avg dollar volume >= this
}


def parse_params(text: str | None) -> dict:
    """Parse 'a=1,b=2.5,c=true,d=below' into typed values."""
    out: dict[str, Any] = {}
    if not text:
        return out
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            raise ValueError(f"Bad param '{chunk}', expected key=value")
        key, raw = chunk.split("=", 1)
        out[key.strip()] = coerce(raw.strip())
    return out


def coerce(raw: str):
    low = raw.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    try:
        if "." in raw or "e" in low:
            return float(raw)
        return int(raw)
    except ValueError:
        return raw


class Strategy:
    name: str = "base"
    description: str = ""
    default_params: dict[str, Any] = {}
    param_grid: dict[str, list] = {}

    def __init__(self, **params: Any):
        merged = {**COMMON_PARAMS, **self.default_params}
        unknown = set(params) - set(merged)
        if unknown:
            raise ValueError(f"{self.name}: unknown params {sorted(unknown)}. Valid: {sorted(merged)}")
        merged.update(params)
        self.p = merged

    # ---- to implement in subclasses -------------------------------------------------------------
    def compute(self, df: pd.DataFrame) -> pd.DataFrame:  # pragma: no cover - abstract
        raise NotImplementedError

    # ---- shared pipeline --------------------------------------------------------------------------
    def signals(self, df: pd.DataFrame, regime: pd.Series | None = None) -> pd.DataFrame:
        out = df.copy()
        if "atr" not in out.columns:
            out["atr"] = atr(out, int(self.p["atr_len"]))
        out = self.compute(out)
        if "atr" not in out.columns:
            out["atr"] = atr(out, int(self.p["atr_len"]))
        for col in SIGNAL_COLUMNS:
            if col not in out.columns:
                out[col] = False
            out[col] = out[col].fillna(False).astype(bool)
        if "stop_distance" not in out.columns:
            out["stop_distance"] = out["atr"] * float(self.p["sl_mult"])
        if "target_distance" not in out.columns:
            tp = float(self.p["tp_mult"])
            out["target_distance"] = out["atr"] * tp if tp > 0 else np.nan

        valid = out["stop_distance"].notna() & (out["stop_distance"] > 0)
        if self.p["min_atr_pct"] and self.p["min_atr_pct"] > 0:
            valid &= (out["atr"] / out["close"] * 100.0) >= float(self.p["min_atr_pct"])
        if self.p["min_dollar_volume"] and self.p["min_dollar_volume"] > 0:
            valid &= dollar_volume(out, 20) >= float(self.p["min_dollar_volume"])
        out["long_entry"] = out["long_entry"] & valid
        out["short_entry"] = out["short_entry"] & valid

        if regime is not None:
            risk_on = regime.reindex(out.index).fillna(True).astype(bool)
            out["risk_on"] = risk_on
            out["long_entry"] = out["long_entry"] & risk_on
            out["short_entry"] = out["short_entry"] & ~risk_on
        return out

    def latest(self, df: pd.DataFrame, regime: pd.Series | None = None) -> dict:
        """Signal state on the last (completed) bar - what the live trader acts on."""
        sig = self.signals(df, regime)
        row = sig.iloc[-1]
        return {
            "time": sig.index[-1],
            "close": float(row["close"]),
            "atr": float(row["atr"]) if pd.notna(row["atr"]) else None,
            "long_entry": bool(row["long_entry"]),
            "short_entry": bool(row["short_entry"]),
            "long_exit": bool(row["long_exit"]),
            "short_exit": bool(row["short_exit"]),
            "stop_distance": float(row["stop_distance"]) if pd.notna(row["stop_distance"]) else None,
            "target_distance": float(row["target_distance"]) if pd.notna(row["target_distance"]) else None,
            "risk_on": bool(row["risk_on"]) if "risk_on" in sig.columns else None,
        }

    def describe(self) -> str:
        params = ", ".join(f"{k}={v}" for k, v in sorted(self.p.items()))
        return f"{self.name}({params})"

    def __repr__(self) -> str:
        return self.describe()
