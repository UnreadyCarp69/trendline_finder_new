"""Performance metrics and the five-level research verdict.

Verdict ladder (same labels the research workflow this bot mirrors uses):
    Reject -> Watchlist -> Incubate -> Candidate -> Production Candidate
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

VERDICTS = ["Reject", "Watchlist", "Incubate", "Candidate", "Production Candidate"]


@dataclass
class VerdictThresholds:
    # Reject if any of these fail
    reject_min_trades: int = 20
    reject_max_drawdown_pct: float = 30.0
    # Watchlist unless all of these pass
    watch_min_profit_factor: float = 1.2
    watch_max_drawdown_pct: float = 20.0
    # Candidate needs all of these
    cand_min_profit_factor: float = 1.3
    cand_min_trades: int = 50
    cand_min_sharpe: float = 0.5
    # Production Candidate needs all of these plus robustness evidence
    prod_min_profit_factor: float = 1.5
    prod_max_drawdown_pct: float = 15.0
    prod_min_trades: int = 100
    prod_min_sharpe: float = 1.0
    prod_min_pct_profitable_symbols: float = 0.6
    prod_min_oos_profit_factor: float = 1.1

    def to_dict(self) -> dict:
        return asdict(self)


def max_drawdown(equity: pd.Series) -> tuple[float, int]:
    """Max drawdown in percent (positive number) and its longest duration in bars."""
    if equity is None or len(equity) == 0:
        return 0.0, 0
    values = equity.to_numpy(dtype=float)
    peaks = np.maximum.accumulate(values)
    dd = (values - peaks) / np.where(peaks == 0, 1.0, peaks)
    max_dd = max(0.0, float(-dd.min() * 100.0)) if len(dd) else 0.0
    duration = longest = 0
    for x in dd:
        duration = duration + 1 if x < 0 else 0
        longest = max(longest, duration)
    return max_dd, int(longest)


def _annualized_sharpe(returns: np.ndarray, periods_per_year: int) -> float:
    if len(returns) < 2:
        return 0.0
    std = returns.std(ddof=1)
    if std == 0 or not np.isfinite(std):
        return 0.0
    return float(returns.mean() / std * np.sqrt(periods_per_year))


def _annualized_sortino(returns: np.ndarray, periods_per_year: int) -> float:
    if len(returns) < 2:
        return 0.0
    downside = returns[returns < 0]
    if len(downside) == 0:
        return float("inf") if returns.mean() > 0 else 0.0
    dstd = np.sqrt(np.mean(downside ** 2))
    if dstd == 0:
        return 0.0
    return float(returns.mean() / dstd * np.sqrt(periods_per_year))


def compute_metrics(trades: list, equity: pd.Series, initial_capital: float, bars_per_year: int = 252) -> dict:
    trades = [t for t in trades if getattr(t, "is_closed", True)]
    pnls = np.array([t.pnl for t in trades], dtype=float)
    rs = np.array([t.r for t in trades], dtype=float)
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    gross_profit = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(-losses.sum()) if len(losses) else 0.0
    final_equity = float(equity.iloc[-1]) if len(equity) else initial_capital
    net = final_equity - initial_capital
    max_dd, dd_dur = max_drawdown(equity)
    rets = equity.pct_change().dropna().to_numpy(dtype=float) if len(equity) > 1 else np.array([])
    years = len(equity) / bars_per_year if bars_per_year and len(equity) else 0.0
    cagr = ((final_equity / initial_capital) ** (1.0 / years) - 1.0) * 100.0 if years > 0 and final_equity > 0 else 0.0
    bars_in_trade = int(sum(getattr(t, "bars", 0) for t in trades))
    long_pnl = float(sum(t.pnl for t in trades if t.side == "long"))
    short_pnl = float(sum(t.pnl for t in trades if t.side == "short"))
    reasons: dict[str, int] = {}
    for t in trades:
        reasons[t.reason] = reasons.get(t.reason, 0) + 1

    metrics = {
        "initial_capital": float(initial_capital),
        "final_equity": final_equity,
        "net_profit": float(net),
        "net_profit_pct": float(net / initial_capital * 100.0) if initial_capital else 0.0,
        "cagr_pct": float(cagr),
        "trades": int(len(trades)),
        "wins": int(len(wins)),
        "losses": int(len(losses)),
        "win_rate_pct": float(len(wins) / len(trades) * 100.0) if trades else 0.0,
        "profit_factor": float(gross_profit / gross_loss) if gross_loss > 0 else (float("inf") if gross_profit > 0 else 0.0),
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "avg_trade": float(pnls.mean()) if len(pnls) else 0.0,
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "payoff_ratio": float(wins.mean() / -losses.mean()) if len(wins) and len(losses) and losses.mean() != 0 else 0.0,
        "expectancy_r": float(rs.mean()) if len(rs) else 0.0,
        "best_trade": float(pnls.max()) if len(pnls) else 0.0,
        "worst_trade": float(pnls.min()) if len(pnls) else 0.0,
        "max_drawdown_pct": float(max_dd),
        "max_drawdown_bars": int(dd_dur),
        "sharpe": _annualized_sharpe(rets, bars_per_year),
        "sortino": _annualized_sortino(rets, bars_per_year),
        "return_over_max_dd": float((net / initial_capital * 100.0) / max_dd) if max_dd > 0 else (float("inf") if net > 0 else 0.0),
        "exposure_pct": float(bars_in_trade / len(equity) * 100.0) if len(equity) else 0.0,
        "avg_bars_in_trade": float(bars_in_trade / len(trades)) if trades else 0.0,
        "fees_paid": float(sum(t.fees for t in trades)),
        "long_trades": int(sum(1 for t in trades if t.side == "long")),
        "short_trades": int(sum(1 for t in trades if t.side == "short")),
        "long_pnl": long_pnl,
        "short_pnl": short_pnl,
        "exit_reasons": reasons,
        "bars": int(len(equity)),
        "years": float(years),
    }
    # outlier dependence: share of net profit coming from the single best trade
    metrics["best_trade_share_pct"] = float(metrics["best_trade"] / net * 100.0) if net > 0 else 0.0
    return metrics


def verdict(metrics: dict, robustness: dict | None = None, thresholds: VerdictThresholds | None = None) -> tuple[str, list[str]]:
    """Classify a backtest. ``robustness`` may carry pct_profitable_symbols and oos_profit_factor."""
    th = thresholds or VerdictThresholds()
    reasons: list[str] = []
    pf = metrics.get("profit_factor", 0.0)
    dd = metrics.get("max_drawdown_pct", 100.0)
    n = metrics.get("trades", 0)
    sharpe = metrics.get("sharpe", 0.0)
    net = metrics.get("net_profit", 0.0)

    if n < th.reject_min_trades:
        reasons.append(f"only {n} trades (< {th.reject_min_trades})")
    if net <= 0:
        reasons.append("net profit is not positive")
    if pf < 1.0:
        reasons.append(f"profit factor {pf:.2f} < 1.0")
    if dd > th.reject_max_drawdown_pct:
        reasons.append(f"max drawdown {dd:.1f}% > {th.reject_max_drawdown_pct}%")
    if reasons:
        return "Reject", reasons

    if pf < th.watch_min_profit_factor:
        reasons.append(f"profit factor {pf:.2f} < {th.watch_min_profit_factor}")
    if dd > th.watch_max_drawdown_pct:
        reasons.append(f"max drawdown {dd:.1f}% > {th.watch_max_drawdown_pct}%")
    if metrics.get("expectancy_r", 0.0) <= 0:
        reasons.append("expectancy per trade is not positive")
    if metrics.get("best_trade_share_pct", 0.0) > 50.0:
        reasons.append("more than half the profit comes from one trade")
    if reasons:
        return "Watchlist", reasons

    if pf < th.cand_min_profit_factor:
        reasons.append(f"profit factor {pf:.2f} < {th.cand_min_profit_factor}")
    if n < th.cand_min_trades:
        reasons.append(f"{n} trades < {th.cand_min_trades}")
    if sharpe < th.cand_min_sharpe:
        reasons.append(f"sharpe {sharpe:.2f} < {th.cand_min_sharpe}")
    if reasons:
        return "Incubate", reasons

    if pf < th.prod_min_profit_factor:
        reasons.append(f"profit factor {pf:.2f} < {th.prod_min_profit_factor}")
    if dd > th.prod_max_drawdown_pct:
        reasons.append(f"max drawdown {dd:.1f}% > {th.prod_max_drawdown_pct}%")
    if n < th.prod_min_trades:
        reasons.append(f"{n} trades < {th.prod_min_trades}")
    if sharpe < th.prod_min_sharpe:
        reasons.append(f"sharpe {sharpe:.2f} < {th.prod_min_sharpe}")
    if not robustness:
        reasons.append("no robustness evidence yet (run `robustness` across symbols and `optimize` for out-of-sample)")
    else:
        pct = robustness.get("pct_profitable_symbols")
        if pct is not None and pct < th.prod_min_pct_profitable_symbols:
            reasons.append(f"only {pct*100:.0f}% of symbols profitable (< {th.prod_min_pct_profitable_symbols*100:.0f}%)")
        oos = robustness.get("oos_profit_factor")
        if oos is not None and oos < th.prod_min_oos_profit_factor:
            reasons.append(f"out-of-sample profit factor {oos:.2f} < {th.prod_min_oos_profit_factor}")
    if reasons:
        return "Candidate", reasons
    return "Production Candidate", ["passes every robustness gate - forward test on paper before any real money"]


def _fmt(value, kind: str = "num") -> str:
    if value is None:
        return "-"
    if isinstance(value, float) and not np.isfinite(value):
        return "inf"
    if kind == "pct":
        return f"{value:.2f}%"
    if kind == "money":
        return f"${value:,.2f}"
    if kind == "int":
        return f"{int(value)}"
    return f"{value:.2f}"


def format_metrics(metrics: dict, title: str = "") -> str:
    rows = [
        ("Net profit", _fmt(metrics["net_profit"], "money"), "Net profit %", _fmt(metrics["net_profit_pct"], "pct")),
        ("CAGR", _fmt(metrics["cagr_pct"], "pct"), "Final equity", _fmt(metrics["final_equity"], "money")),
        ("Trades", _fmt(metrics["trades"], "int"), "Win rate", _fmt(metrics["win_rate_pct"], "pct")),
        ("Profit factor", _fmt(metrics["profit_factor"]), "Payoff ratio", _fmt(metrics["payoff_ratio"])),
        ("Avg trade", _fmt(metrics["avg_trade"], "money"), "Expectancy (R)", _fmt(metrics["expectancy_r"])),
        ("Max drawdown", _fmt(metrics["max_drawdown_pct"], "pct"), "DD length (bars)", _fmt(metrics["max_drawdown_bars"], "int")),
        ("Sharpe", _fmt(metrics["sharpe"]), "Sortino", _fmt(metrics["sortino"])),
        ("Return / MaxDD", _fmt(metrics["return_over_max_dd"]), "Exposure", _fmt(metrics["exposure_pct"], "pct")),
        ("Long / short", f"{metrics['long_trades']} / {metrics['short_trades']}", "Fees paid", _fmt(metrics["fees_paid"], "money")),
        ("Best trade", _fmt(metrics["best_trade"], "money"), "Worst trade", _fmt(metrics["worst_trade"], "money")),
    ]
    lines = []
    if title:
        lines.append(title)
        lines.append("-" * len(title))
    for a, b, c, d in rows:
        lines.append(f"{a:<16}{b:>14}    {c:<18}{d:>12}")
    if metrics.get("exit_reasons"):
        lines.append("Exits: " + ", ".join(f"{k}={v}" for k, v in sorted(metrics["exit_reasons"].items())))
    return "\n".join(lines)


def objective_value(metrics: dict, objective: str = "return_over_dd") -> float:
    """Scalar used to rank parameter sets during optimization."""
    if metrics["trades"] == 0:
        return -1e9
    if objective == "return_over_dd":
        val = metrics["return_over_max_dd"]
        return val if np.isfinite(val) else metrics["net_profit_pct"]
    if objective == "profit_factor":
        pf = metrics["profit_factor"]
        return pf if np.isfinite(pf) else 10.0
    if objective == "sharpe":
        return metrics["sharpe"]
    if objective == "net_profit":
        return metrics["net_profit_pct"]
    if objective == "expectancy":
        return metrics["expectancy_r"] * np.sqrt(metrics["trades"])
    raise ValueError(f"Unknown objective '{objective}'")
