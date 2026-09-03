"""Charts: equity + drawdown, trade charts on candles (mplfinance), portfolio curves."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def plot_equity(result, path: str | Path, title: str | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    eq = result.equity
    peak = eq.cummax()
    dd = (eq - peak) / peak * 100.0
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(eq.index, eq.values, color="#1f77b4", lw=1.4)
    ax1.axhline(result.initial_capital, color="grey", lw=0.8, ls="--")
    m = result.metrics
    ax1.set_title(title or f"{result.symbol} {result.interval} {result.strategy}: net {m['net_profit_pct']:.1f}%  "
                           f"PF {m['profit_factor']:.2f}  maxDD {m['max_drawdown_pct']:.1f}%  trades {m['trades']}")
    ax1.set_ylabel("Equity ($)")
    ax1.grid(alpha=0.3)
    ax2.fill_between(dd.index, dd.values, 0, color="#d62728", alpha=0.4)
    ax2.set_ylabel("Drawdown %")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_trades(result, path: str | Path, last_bars: int = 250) -> Path:
    import mplfinance as mpf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sig = result.signals.iloc[-last_bars:].copy()
    df = sig[["open", "high", "low", "close", "volume"]].rename(columns=str.capitalize)
    df.index = df.index.tz_localize(None)

    entries = pd.Series(np.nan, index=df.index)
    exits = pd.Series(np.nan, index=df.index)
    for t in result.trades:
        et = pd.Timestamp(t.entry_time).tz_localize(None) if pd.Timestamp(t.entry_time).tzinfo else pd.Timestamp(t.entry_time)
        if et in entries.index:
            entries[et] = t.entry_price
        if t.exit_time is not None:
            xt = pd.Timestamp(t.exit_time)
            xt = xt.tz_localize(None) if xt.tzinfo else xt
            if xt in exits.index:
                exits[xt] = t.exit_price
    apds = []
    if entries.notna().any():
        apds.append(mpf.make_addplot(entries, type="scatter", markersize=90, marker="^", color="g"))
    if exits.notna().any():
        apds.append(mpf.make_addplot(exits, type="scatter", markersize=90, marker="v", color="r"))
    overlays = {"ema": "#ff7f0e", "ema_fast": "#2ca02c", "ema_slow": "#9467bd", "ema_trend": "#8c564b",
                "bb_upper": "#7f7f7f", "bb_lower": "#7f7f7f", "bb_mid": "#bcbd22", "dc_upper": "#17becf",
                "dc_lower": "#17becf", "resistance": "#d62728", "support": "#2ca02c"}
    for col, color in overlays.items():
        if col in sig.columns and sig[col].notna().sum() > 2:
            series = sig[col].copy()
            series.index = df.index
            apds.append(mpf.make_addplot(series, color=color, width=0.9))
    kwargs = dict(type="candle", style="yahoo", volume=True, figsize=(18, 9), tight_layout=True,
                  title=f"{result.symbol} {result.interval} - {result.strategy}", warn_too_much_data=10_000,
                  savefig=dict(fname=str(path), dpi=110))
    if apds:
        kwargs["addplot"] = apds
    mpf.plot(df, **kwargs)
    return path


def plot_portfolio(portfolio: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    curves: pd.DataFrame = portfolio["curves"]
    total: pd.Series = portfolio["equity"]
    fig, ax = plt.subplots(figsize=(14, 7))
    for col in curves.columns:
        norm = curves[col] / curves[col].iloc[0] * 100.0
        ax.plot(norm.index, norm.values, lw=0.9, alpha=0.7, label=col)
    ax.plot(total.index, (total / total.iloc[0] * 100.0).values, lw=2.2, color="black", label="portfolio")
    m = portfolio["metrics"]
    ax.set_title(f"Portfolio: net {m['net_profit_pct']:.1f}%  maxDD {m['max_drawdown_pct']:.1f}%  sharpe {m['sharpe']:.2f}  "
                 f"verdict {portfolio['verdict']}")
    ax.set_ylabel("Equity (start = 100)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
