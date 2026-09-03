"""Command line interface: python -m stockbot <command> [options]"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .alerts import Notifier
from .backtest import run_backtest
from .broker.paper import PaperBroker
from .config import Credentials, ExecutionConfig, PortfolioConfig, RiskConfig
from .data import DataLoader, drop_incomplete_bar, normalize_interval
from .execution import OrderEngine
from .metrics import verdict
from .optimize import format_optimization, optimize, walk_forward
from .robustness import format_matrix, portfolio_backtest, regime_series, run_matrix
from .strategies import get_strategy, list_strategies, parse_params, strategy_class

log = logging.getLogger("stockbot")


# ---- argument helpers -------------------------------------------------------------------------------
def add_data_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--source", default=None, help="auto | yfinance | alpaca | csv | synthetic (default: env DATA_SOURCE or auto)")
    p.add_argument("--start", default=None, help="start date YYYY-MM-DD")
    p.add_argument("--end", default=None, help="end date YYYY-MM-DD")
    p.add_argument("--no-cache", action="store_true", help="do not cache downloaded bars under data_cache/")
    p.add_argument("--benchmark", default=None, help="regime benchmark symbol (default SPY)")
    p.add_argument("--no-regime", action="store_true", help="disable the market regime filter")


def add_exec_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=None, help="portfolio YAML whose risk/execution sections become the defaults")
    p.add_argument("--capital", type=float, default=None, help="starting capital (default 10000)")
    p.add_argument("--risk-pct", type=float, default=None, help="risk per trade in %% of equity")
    p.add_argument("--max-position-pct", type=float, default=None)
    p.add_argument("--allow-shorts", action="store_true")
    p.add_argument("--slippage-bps", type=float, default=None)
    p.add_argument("--commission-per-share", type=float, default=None)
    p.add_argument("--commission-pct", type=float, default=None)
    p.add_argument("--fill", choices=["next_open", "close"], default=None)
    p.add_argument("--tp-tiers", default=None, help='partial take profits, e.g. "1:0.5,2:0.25" = 50%% at 1R, 25%% at 2R')
    p.add_argument("--breakeven-r", type=float, default=None, help="move stop to entry after this many R")
    p.add_argument("--trail-mult", type=float, default=None, help="ATR trailing stop multiple")
    p.add_argument("--max-bars", type=int, default=None, help="time stop in bars")
    p.add_argument("--cooldown", type=int, default=None, help="bars to wait after a losing trade")


def parse_tp_tiers(text: str | None) -> list:
    if not text:
        return []
    tiers = []
    for chunk in text.split(","):
        r, frac = chunk.split(":")
        tiers.append([float(r), float(frac)])
    return tiers


def parse_grid(text: str | None) -> dict | None:
    """'a=1|2|3,b=x|y' -> {'a': [1,2,3], 'b': ['x','y']}"""
    if not text:
        return None
    from .strategies.base import coerce
    grid = {}
    for chunk in text.split(","):
        key, values = chunk.split("=", 1)
        grid[key.strip()] = [coerce(v.strip()) for v in values.split("|")]
    return grid


def load_portfolio(args) -> PortfolioConfig | None:
    path = getattr(args, "config", None)
    return PortfolioConfig.load(path) if path else None


def exec_from_args(args, base: ExecutionConfig | None = None) -> ExecutionConfig:
    cfg = ExecutionConfig.from_dict(base.to_dict() if base else None)
    mapping = {"slippage_bps": "slippage_bps", "commission_per_share": "commission_per_share",
               "commission_pct": "commission_pct", "fill": "fill", "breakeven_r": "breakeven_r",
               "trail_mult": "trail_mult", "max_bars": "max_bars", "cooldown": "cooldown_bars"}
    for arg, field in mapping.items():
        value = getattr(args, arg, None)
        if value is not None:
            setattr(cfg, field, value)
    if getattr(args, "tp_tiers", None):
        cfg.tp_tiers = parse_tp_tiers(args.tp_tiers)
    return cfg


def risk_from_args(args, base: RiskConfig | None = None) -> RiskConfig:
    cfg = RiskConfig.from_dict(base.to_dict() if base else None)
    if getattr(args, "risk_pct", None) is not None:
        cfg.risk_per_trade_pct = args.risk_pct
    if getattr(args, "max_position_pct", None) is not None:
        cfg.max_position_pct = args.max_position_pct
    if getattr(args, "allow_shorts", False):
        cfg.allow_shorts = True
    return cfg


def build_broker(args, creds: Credentials, capital: float = 100_000.0):
    """PaperBroker for --dry-run or when no Alpaca keys exist; otherwise Alpaca paper (or live with --live)."""
    dry = getattr(args, "dry_run", False)
    if dry or not creds.has_alpaca:
        if not dry:
            log.warning("no ALPACA_API_KEY/ALPACA_SECRET_KEY found - using the local paper broker")
        return PaperBroker(equity=capital), True
    from .broker.alpaca import AlpacaBroker
    want_live = getattr(args, "live", False)
    paper = True
    if want_live:
        if creds.alpaca_paper:
            log.warning("--live requested but ALPACA_PAPER is not 'false'; staying on the PAPER endpoint")
        else:
            paper = False
            log.warning("*** LIVE TRADING with real money on Alpaca ***")
    return AlpacaBroker(creds.alpaca_key, creds.alpaca_secret, paper=paper, data_feed=creds.alpaca_data_feed), paper


def build_loader(args, creds: Credentials, broker=None) -> DataLoader:
    source = getattr(args, "source", None) or creds.data_source or "auto"
    if source == "auto" and broker is not None and getattr(broker, "name", "") != "alpaca":
        broker = None
    return DataLoader(source=source, broker=broker, use_cache=not getattr(args, "no_cache", False))


def get_regime(args, loader, index, interval, portfolio: PortfolioConfig | None = None):
    if getattr(args, "no_regime", False):
        return None
    if portfolio is not None and not portfolio.regime_filter:
        return None
    benchmark = getattr(args, "benchmark", None) or (portfolio.benchmark if portfolio else "SPY")
    return regime_series(loader, benchmark, index, interval, getattr(args, "start", None), getattr(args, "end", None))


def _print_json(data) -> None:
    print(json.dumps(data, indent=2, default=str))


def _finite(value) -> float | str:
    return value if isinstance(value, (int, float)) and np.isfinite(value) else str(value)


# ---- commands -------------------------------------------------------------------------------------
def cmd_strategies(args) -> int:
    for name, desc in list_strategies():
        cls = strategy_class(name)
        print(f"{name:<22} {desc}")
        print(f"{'':<22} params: {cls().p}")
    return 0


def cmd_backtest(args) -> int:
    creds = Credentials.from_env()
    portfolio = load_portfolio(args)
    loader = build_loader(args, creds)
    interval = normalize_interval(args.interval)
    params = parse_params(args.params)
    strategy = get_strategy(args.strategy, **params)
    df = loader.get(args.symbol, interval, start=args.start, end=args.end)
    regime = get_regime(args, loader, df.index, interval, portfolio)
    execution = exec_from_args(args, portfolio.execution if portfolio else None)
    risk = risk_from_args(args, portfolio.risk if portfolio else None)
    capital = args.capital or (portfolio.initial_capital if portfolio else 10_000.0)
    result = run_backtest(df, strategy, execution, risk, capital, args.symbol.upper(), interval, regime)
    if args.json:
        _print_json(result.to_dict())
    else:
        print(f"Data: {len(df)} bars {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}   "
              f"regime filter: {'on' if regime is not None else 'off'}   execution: {execution.to_dict()}")
        print(result.summary())
        if args.trades and result.trades:
            with pd.option_context("display.width", 200, "display.max_columns", 30):
                print(result.trades_df().to_string(index=False))
    if args.plot:
        from .plotting import plot_equity, plot_trades
        base = Path(args.plot_dir) / f"{args.symbol.upper()}_{interval}_{strategy.name}"
        print("saved", plot_equity(result, base.with_name(base.name + "_equity.png")))
        print("saved", plot_trades(result, base.with_name(base.name + "_trades.png")))
    return 0


def cmd_optimize(args) -> int:
    creds = Credentials.from_env()
    portfolio = load_portfolio(args)
    loader = build_loader(args, creds)
    interval = normalize_interval(args.interval)
    base_params = parse_params(args.params)
    cls = strategy_class(args.strategy)
    df = loader.get(args.symbol, interval, start=args.start, end=args.end)
    regime = get_regime(args, loader, df.index, interval, portfolio)
    execution = exec_from_args(args, portfolio.execution if portfolio else None)
    risk = risk_from_args(args, portfolio.risk if portfolio else None)
    capital = args.capital or (portfolio.initial_capital if portfolio else 10_000.0)
    grid = parse_grid(args.grid)

    def progress(i, n):
        if i % 10 == 0 or i == n:
            print(f"  {i}/{n} parameter sets", file=sys.stderr, end="\r")

    common = dict(base_params=base_params, grid=grid, execution=execution, risk=risk, initial_capital=capital,
                  symbol=args.symbol.upper(), interval=interval, regime=regime, objective=args.objective,
                  max_combos=args.max_combos)
    if args.walk_forward:
        wf = walk_forward(df, cls, n_windows=args.walk_forward, is_frac=args.is_frac, **common)
        print(f"Anchored walk-forward, {wf['summary']['windows']} windows:")
        for w in wf["windows"]:
            o = w["oos"]
            print(f"  window {w['window']}: train to {w['train_end']:%Y-%m-%d}, test to {w['test_end']:%Y-%m-%d}  "
                  f"OOS trades {int(o['trades'])} net {o['net_profit_pct']:.1f}% PF {_finite(round(o['profit_factor'], 2))} "
                  f"DD {o['max_drawdown_pct']:.1f}%  params {w['params']}")
        print(f"Summary: {wf['summary']}")
        if args.json:
            _print_json({"summary": wf["summary"], "windows": wf["windows"]})
        return 0
    table = optimize(df, cls, is_frac=args.is_frac, progress=progress, **common)
    print()
    print(f"Optimized {len(table)} parameter sets on {args.symbol.upper()} {interval} "
          f"(in-sample {int(args.is_frac*100)}% / out-of-sample {int((1-args.is_frac)*100)}%), objective={args.objective}")
    print(format_optimization(table, top=args.top))
    if not table.empty and table.iloc[0]["objective_is"] <= -1e8:
        print("\nNo parameter set produced enough in-sample trades to rank (see min_trades); widen the history, "
              "loosen the filters or try another strategy.")
    elif not table.empty:
        best = table.iloc[0]
        print(f"\nBest in-sample params: {best['params']}")
        oos_label, oos_reasons = verdict({k.replace('oos_', ''): best[k] for k in table.columns if k.startswith('oos_')}
                                         | {"net_profit": best["oos_net_profit_pct"], "best_trade_share_pct": 0.0})
        print(f"Out-of-sample verdict for them: {oos_label} ({'; '.join(oos_reasons)})")
        print("Re-run `backtest` with those params, then `robustness` across other symbols before trusting them.")
    if args.json:
        _print_json(table.head(args.top).to_dict(orient="records"))
    return 0


def cmd_robustness(args) -> int:
    creds = Credentials.from_env()
    portfolio = load_portfolio(args)
    loader = build_loader(args, creds)
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    intervals = [normalize_interval(i) for i in args.intervals.split(",")]
    execution = exec_from_args(args, portfolio.execution if portfolio else None)
    risk = risk_from_args(args, portfolio.risk if portfolio else None)
    capital = args.capital or (portfolio.initial_capital if portfolio else 10_000.0)
    benchmark = args.benchmark or (portfolio.benchmark if portfolio else "SPY")
    table, summary = run_matrix(loader, args.strategy, parse_params(args.params), symbols, intervals, execution, risk,
                                capital, args.start, args.end, benchmark, use_regime=not args.no_regime)
    print(format_matrix(table, summary))
    if not table.empty:
        # aggregate verdict: pooled metrics across the matrix plus the cross-symbol evidence
        results = summary["results"]
        all_trades = [t for r in results.values() for t in r.trades]
        eq = pd.concat([r.equity / r.initial_capital for r in results.values()], axis=1).ffill().bfill().mean(axis=1) * capital
        from .metrics import compute_metrics
        from .data import bars_per_year
        pooled = compute_metrics(all_trades, eq, capital, bars_per_year(intervals[0]))
        label, reasons = verdict(pooled, {"pct_profitable_symbols": summary["pct_profitable_symbols"]})
        print(f"\nPooled: trades {pooled['trades']}, PF {_finite(round(pooled['profit_factor'], 2))}, "
              f"avg-equity maxDD {pooled['max_drawdown_pct']:.1f}%, sharpe {pooled['sharpe']:.2f}")
        print(f"Verdict: {label} ({'; '.join(reasons)})")
    if args.json:
        summary = {k: v for k, v in summary.items() if k != "results"}
        _print_json({"matrix": table.to_dict(orient="records"), "summary": summary})
    return 0


def cmd_portfolio(args) -> int:
    creds = Credentials.from_env()
    cfg = PortfolioConfig.load(args.config)
    loader = build_loader(args, creds)
    if args.source:
        loader.source = args.source
    result = portfolio_backtest(cfg, loader, args.start, args.end)
    print(f"Portfolio '{cfg.name}': {len(result['per_bot'])} bots, capital ${result['initial_capital']:,.0f}")
    print(f"{'bot':<34}{'trades':>7}{'net%':>9}{'PF':>7}{'maxDD%':>8}{'sharpe':>8}  verdict")
    for name, res in result["per_bot"].items():
        m = res.metrics
        label, _ = res.verdict()
        print(f"{name:<34}{m['trades']:>7}{m['net_profit_pct']:>9.1f}{_finite(round(m['profit_factor'], 2)):>7}"
              f"{m['max_drawdown_pct']:>8.1f}{m['sharpe']:>8.2f}  {label}")
    m = result["metrics"]
    print(f"\nCombined: net {m['net_profit_pct']:.1f}%  CAGR {m['cagr_pct']:.1f}%  maxDD {m['max_drawdown_pct']:.1f}%  "
          f"sharpe {m['sharpe']:.2f}  PF {_finite(round(m['profit_factor'], 2))}  trades {m['trades']}")
    print(f"Verdict: {result['verdict']} ({'; '.join(result['verdict_reasons'])})")
    if not result["correlation"].empty:
        print("\nDaily return correlation between bots (lower = better diversification):")
        with pd.option_context("display.width", 200):
            print(result["correlation"].round(2).to_string())
    if args.plot:
        from .plotting import plot_portfolio
        print("saved", plot_portfolio(result, Path(args.plot_dir) / f"portfolio_{cfg.name}.png"))
    if args.json:
        _print_json({"metrics": m, "verdict": result["verdict"],
                     "bots": {k: v.metrics for k, v in result["per_bot"].items()}})
    return 0


def cmd_scan(args) -> int:
    creds = Credentials.from_env()
    cfg = PortfolioConfig.load(args.config)
    loader = build_loader(args, creds)
    if args.source:
        loader.source = args.source
    now = pd.Timestamp.now(tz=cfg.timezone)
    print(f"Signals on the last completed bar ({now:%Y-%m-%d %H:%M %Z}):")
    print(f"{'bot':<34}{'bar':<18}{'close':>9}{'regime':>8}{'long':>6}{'short':>6}{'exit':>6}{'stop':>9}{'target':>9}")
    for bot in cfg.enabled_bots:
        df = drop_incomplete_bar(loader.get(bot.symbol, bot.interval, lookback_bars=cfg.lookback_bars), bot.interval, now)
        regime = get_regime(args, loader, df.index, bot.interval, cfg) if cfg.regime_for(bot) else None
        sig = get_strategy(bot.strategy, **bot.params).latest(df, regime)
        stop = sig["close"] - sig["stop_distance"] if sig["stop_distance"] else float("nan")
        target = sig["close"] + sig["target_distance"] if sig["target_distance"] else float("nan")
        regime_txt = "-" if sig["risk_on"] is None else ("on" if sig["risk_on"] else "off")
        print(f"{bot.name:<34}{sig['time']:%Y-%m-%d %H:%M}  {sig['close']:>9.2f}{regime_txt:>8}"
              f"{'YES' if sig['long_entry'] else '.':>6}{'YES' if sig['short_entry'] else '.':>6}"
              f"{'YES' if sig['long_exit'] or sig['short_exit'] else '.':>6}{stop:>9.2f}{target:>9.2f}")
    return 0


def cmd_live(args) -> int:
    from .live import LiveTrader
    creds = Credentials.from_env()
    cfg = PortfolioConfig.load(args.config)
    broker, paper = build_broker(args, creds, capital=cfg.initial_capital)
    loader = build_loader(args, creds, broker)
    if args.source:
        loader.source = args.source
    notifier = Notifier.from_credentials(creds)
    engine = OrderEngine(broker, cfg.risk, notifier, paper=paper)
    trader = LiveTrader(cfg, engine, loader, state_path=args.state or cfg.state_file)
    mode = "DRY-RUN (local paper broker)" if broker.name == "paper" else ("Alpaca PAPER" if paper else "Alpaca LIVE")
    print(f"Mode: {mode}   bots: {[b.name for b in cfg.enabled_bots]}   alerts: {'on' if notifier.enabled else 'off'}")
    trader.run(poll_seconds=args.poll, once=args.once)
    return 0


def cmd_webhook(args) -> int:
    from .webhook import create_app
    creds = Credentials.from_env()
    portfolio = load_portfolio(args)
    risk = risk_from_args(args, portfolio.risk if portfolio else None)
    broker, paper = build_broker(args, creds, capital=args.capital or 100_000.0)
    engine = OrderEngine(broker, risk, Notifier.from_credentials(creds), paper=paper)
    passphrase = args.passphrase or creds.webhook_passphrase
    if not passphrase:
        print("Set WEBHOOK_PASSPHRASE (or --passphrase) before exposing the webhook.", file=sys.stderr)
        return 2
    app = create_app(engine, passphrase, paper=paper)
    print(f"Webhook listening on http://{args.host}:{args.port}/webhook  broker={broker.name} paper={paper}")
    app.run(host=args.host, port=args.port)
    return 0


def cmd_account(args) -> int:
    creds = Credentials.from_env()
    broker, paper = build_broker(args, creds)
    acct = broker.get_account()
    clock = broker.get_clock()
    print(f"Broker: {broker.name} ({'paper' if paper else 'LIVE'})   market open: {clock.is_open}")
    print(f"Equity ${acct.equity:,.2f}   cash ${acct.cash:,.2f}   buying power ${acct.buying_power:,.2f}   "
          f"day trades (5d): {acct.daytrade_count}   PDT flag: {acct.pattern_day_trader}")
    positions = broker.get_positions()
    print(f"\nPositions ({len(positions)}):")
    for p in positions:
        print(f"  {p.symbol:<8}{p.qty:>10g} @ {p.avg_entry:>9.2f}   now {p.current_price:>9.2f}   P/L ${p.unrealized_pl:,.2f}")
    orders = broker.list_orders(status="open")
    print(f"\nOpen orders ({len(orders)}):")
    for o in orders:
        legs = "".join(f"\n      leg {l.type} {l.side} {l.qty:g} stop={l.stop_price} limit={l.limit_price} [{l.status}]" for l in o.legs)
        print(f"  {o.symbol:<8}{o.side:<5}{o.qty:>8g} {o.type:<6} {o.order_class:<8} stop={o.stop_price} limit={o.limit_price} [{o.status}]{legs}")
    return 0


# ---- parser ---------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stockbot", description="Stock-only algorithmic trading bot")
    parser.add_argument("--version", action="version", version=f"stockbot {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("strategies", help="list available strategies and their parameters")
    p.set_defaults(func=cmd_strategies)

    p = sub.add_parser("backtest", help="backtest one strategy on one symbol")
    p.add_argument("--symbol", required=True)
    p.add_argument("--strategy", required=True)
    p.add_argument("--interval", default="1d")
    p.add_argument("--params", default=None, help='strategy params, e.g. "sl_mult=2,tp_mult=4,use_engulfing=false"')
    p.add_argument("--plot", action="store_true", help="save equity and trade charts")
    p.add_argument("--plot-dir", default="plots")
    p.add_argument("--trades", action="store_true", help="print every trade")
    p.add_argument("--json", action="store_true")
    add_data_args(p); add_exec_args(p)
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("optimize", help="grid-search parameters with an in/out-of-sample split or walk-forward")
    p.add_argument("--symbol", required=True)
    p.add_argument("--strategy", required=True)
    p.add_argument("--interval", default="1d")
    p.add_argument("--params", default=None, help="fixed base params")
    p.add_argument("--grid", default=None, help='override grid, e.g. "sl_mult=2|3,tp_mult=4|6"')
    p.add_argument("--objective", default="return_over_dd", choices=["return_over_dd", "profit_factor", "sharpe", "net_profit", "expectancy"])
    p.add_argument("--max-combos", type=int, default=100)
    p.add_argument("--is-frac", type=float, default=0.7, help="in-sample fraction of the history")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--walk-forward", type=int, default=0, metavar="N", help="anchored walk-forward with N test windows")
    p.add_argument("--json", action="store_true")
    add_data_args(p); add_exec_args(p)
    p.set_defaults(func=cmd_optimize)

    p = sub.add_parser("robustness", help="run one strategy across many symbols / timeframes")
    p.add_argument("--strategy", required=True)
    p.add_argument("--symbols", required=True, help="comma separated, e.g. AAPL,MSFT,NVDA,AMZN,JPM")
    p.add_argument("--intervals", default="1d")
    p.add_argument("--params", default=None)
    p.add_argument("--json", action="store_true")
    add_data_args(p); add_exec_args(p)
    p.set_defaults(func=cmd_robustness)

    p = sub.add_parser("portfolio", help="backtest the whole basket of bots from a YAML config")
    p.add_argument("--config", required=True)
    p.add_argument("--plot", action="store_true")
    p.add_argument("--plot-dir", default="plots")
    p.add_argument("--json", action="store_true")
    add_data_args(p)
    p.set_defaults(func=cmd_portfolio)

    p = sub.add_parser("scan", help="show the latest signal for every bot without trading")
    p.add_argument("--config", required=True)
    add_data_args(p)
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser("live", help="run the bots against Alpaca paper/live (or --dry-run locally)")
    p.add_argument("--config", required=True)
    p.add_argument("--dry-run", action="store_true", help="local paper broker, no Alpaca calls")
    p.add_argument("--live", action="store_true", help="real money (also needs ALPACA_PAPER=false)")
    p.add_argument("--once", action="store_true", help="process every bot once now and exit (cron friendly)")
    p.add_argument("--poll", type=int, default=60, help="seconds between checks")
    p.add_argument("--state", default=None, help="state file path")
    add_data_args(p)
    p.set_defaults(func=cmd_live)

    p = sub.add_parser("webhook", help="receive TradingView alerts and route them to the broker")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--passphrase", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--live", action="store_true")
    add_exec_args(p)
    p.set_defaults(func=cmd_webhook)

    p = sub.add_parser("account", help="show account, positions and open orders")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--live", action="store_true")
    p.set_defaults(func=cmd_account)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("yfinance").setLevel(logging.WARNING)
    try:
        code = args.func(args)
    except KeyboardInterrupt:
        print("\ninterrupted")
        code = 130
    sys.exit(code)
