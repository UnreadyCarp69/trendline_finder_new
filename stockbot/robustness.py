"""Cross-symbol robustness matrix and portfolio-level backtests (basket of non-correlated bots)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import run_backtest
from .config import ExecutionConfig, PortfolioConfig, RiskConfig
from .metrics import compute_metrics, verdict
from .regime import align_regime, market_regime
from .strategies import get_strategy

MATRIX_COLUMNS = ["symbol", "interval", "trades", "net_profit_pct", "profit_factor", "max_drawdown_pct", "sharpe",
                  "win_rate_pct", "expectancy_r", "verdict"]


def regime_series(loader, benchmark: str, index: pd.Index, interval: str, start=None, end=None) -> pd.Series | None:
    """Daily market regime aligned to `index`; None when the benchmark cannot be loaded."""
    if not benchmark:
        return None
    try:
        bench = loader.get(benchmark, "1d", start=start, end=end)
    except Exception as exc:  # pragma: no cover - network dependent
        print(f"[regime] could not load {benchmark}: {exc}. Continuing without a regime filter.")
        return None
    intraday = interval not in ("1d", "1wk")
    return align_regime(market_regime(bench)["risk_on"], index, intraday=intraday)


def run_matrix(loader, strategy_name: str, params: dict, symbols: list[str], intervals: list[str] | None = None,
               execution: ExecutionConfig | None = None, risk: RiskConfig | None = None,
               initial_capital: float = 10_000.0, start=None, end=None, benchmark: str | None = "SPY",
               use_regime: bool = True) -> tuple[pd.DataFrame, dict]:
    intervals = intervals or ["1d"]
    rows = []
    results = {}
    for interval in intervals:
        for symbol in symbols:
            try:
                df = loader.get(symbol, interval, start=start, end=end)
            except Exception as exc:
                print(f"[matrix] {symbol} {interval}: data error: {exc}")
                continue
            regime = regime_series(loader, benchmark, df.index, interval, start, end) if use_regime else None
            strategy = get_strategy(strategy_name, **params)
            res = run_backtest(df, strategy, execution, risk, initial_capital, symbol, interval, regime)
            m = res.metrics
            label, _ = verdict(m)
            rows.append({"symbol": symbol, "interval": interval, "trades": m["trades"],
                         "net_profit_pct": m["net_profit_pct"], "profit_factor": m["profit_factor"],
                         "max_drawdown_pct": m["max_drawdown_pct"], "sharpe": m["sharpe"],
                         "win_rate_pct": m["win_rate_pct"], "expectancy_r": m["expectancy_r"], "verdict": label})
            results[(symbol, interval)] = res
    table = pd.DataFrame(rows, columns=MATRIX_COLUMNS)
    summary = summarize_matrix(table)
    summary["results"] = results
    return table, summary


def summarize_matrix(table: pd.DataFrame) -> dict:
    if table.empty:
        return {"pct_profitable_symbols": 0.0, "median_profit_factor": 0.0, "worst_drawdown_pct": 0.0,
                "mean_sharpe": 0.0, "total_trades": 0, "robustness_score": 0.0}
    traded = table[table["trades"] > 0]
    pct_profitable = float((traded["net_profit_pct"] > 0).mean()) if len(traded) else 0.0
    pfs = traded["profit_factor"].replace(np.inf, 5.0)
    median_pf = float(pfs.median()) if len(pfs) else 0.0
    worst_dd = float(table["max_drawdown_pct"].max())
    mean_sharpe = float(traded["sharpe"].mean()) if len(traded) else 0.0
    score = (40.0 * pct_profitable
             + 30.0 * float(np.clip((median_pf - 1.0) / 0.5, 0.0, 1.0))
             + 30.0 * float(np.clip(1.0 - worst_dd / 30.0, 0.0, 1.0)))
    return {"pct_profitable_symbols": pct_profitable, "median_profit_factor": median_pf,
            "worst_drawdown_pct": worst_dd, "mean_sharpe": mean_sharpe, "total_trades": int(table["trades"].sum()),
            "symbols_tested": int(len(table)), "symbols_with_trades": int(len(traded)),
            "robustness_score": round(score, 1)}


def format_matrix(table: pd.DataFrame, summary: dict) -> str:
    if table.empty:
        return "No symbols could be tested."
    lines = [f"{'symbol':<8}{'tf':<5}{'trades':>7}{'net%':>9}{'PF':>7}{'maxDD%':>8}{'sharpe':>8}{'win%':>7}{'exp R':>7}  verdict"]
    for _, r in table.iterrows():
        pf = "inf" if not np.isfinite(r["profit_factor"]) else f"{r['profit_factor']:.2f}"
        lines.append(f"{r['symbol']:<8}{r['interval']:<5}{int(r['trades']):>7}{r['net_profit_pct']:>9.1f}{pf:>7}"
                     f"{r['max_drawdown_pct']:>8.1f}{r['sharpe']:>8.2f}{r['win_rate_pct']:>7.1f}{r['expectancy_r']:>7.2f}  {r['verdict']}")
    lines.append("")
    lines.append(f"Profitable symbols: {summary['pct_profitable_symbols']*100:.0f}%   median PF: {summary['median_profit_factor']:.2f}   "
                 f"worst DD: {summary['worst_drawdown_pct']:.1f}%   mean Sharpe: {summary['mean_sharpe']:.2f}   "
                 f"robustness score: {summary['robustness_score']}/100")
    return "\n".join(lines)


def portfolio_backtest(cfg: PortfolioConfig, loader, start=None, end=None) -> dict:
    """Backtest every enabled bot with its own capital slice and combine into one portfolio curve."""
    bots = cfg.enabled_bots
    if not bots:
        raise ValueError("No enabled bots in the portfolio config")
    default_slice = cfg.initial_capital / len(bots)
    per_bot = {}
    curves = []
    for bot in bots:
        df = loader.get(bot.symbol, bot.interval, start=start, end=end)
        regime = regime_series(loader, cfg.benchmark, df.index, bot.interval, start, end) if cfg.regime_for(bot) else None
        capital = bot.capital or default_slice
        res = run_backtest(df, get_strategy(bot.strategy, **bot.params), cfg.execution_for(bot), cfg.risk, capital,
                           bot.symbol, bot.interval, regime)
        per_bot[bot.name] = res
        daily = res.equity.resample("1D").last().dropna()
        daily.name = bot.name
        curves.append(daily)
    combined = pd.concat(curves, axis=1).sort_index().ffill().bfill()
    combined = combined[combined.index.dayofweek < 5]
    total = combined.sum(axis=1)
    total.name = "portfolio"
    initial = float(sum((b.capital or default_slice) for b in bots))
    all_trades = [t for res in per_bot.values() for t in res.trades]
    metrics = compute_metrics(all_trades, total, initial, 252)
    rets = combined.pct_change().dropna()
    correlation = rets.corr() if len(rets) > 2 else pd.DataFrame()
    label, reasons = verdict(metrics)
    return {"per_bot": per_bot, "equity": total, "curves": combined, "metrics": metrics,
            "correlation": correlation, "verdict": label, "verdict_reasons": reasons, "initial_capital": initial}
