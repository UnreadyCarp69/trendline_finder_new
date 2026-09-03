# stockbot - a stock-only algorithmic trading bot

A complete "idea -> backtest -> optimize -> verdict -> paper/live trade -> phone alert" pipeline for
**US stocks**, built in the spirit of the popular "I built an insanely profitable AI trading bot" workflow
(TradingView-style strategy, backtests that include fees and slippage, cross-market robustness checks,
one bot per symbol, risk-based position sizing on an exchange API, Telegram/Discord alerts) - but with
everything that only makes sense for crypto (perpetuals, leverage, 24/7 markets) replaced by what stocks
need (market hours, bracket orders, long-only by default, pattern-day-trader protection, a market
regime filter).

Everything runs from one command line entry point: `python -m stockbot <command>`.

```
strategy idea ─▶ backtest (fees, slippage, next-open fills) ─▶ optimize (in/out-of-sample, walk-forward)
             ─▶ robustness matrix across symbols ─▶ verdict: Reject / Watchlist / Incubate / Candidate / Production Candidate
             ─▶ paper trade on Alpaca (or a local dry-run) ─▶ Telegram / Discord alert for every order
```

> Nothing here is financial advice and no strategy in this repo is claimed to be profitable. Paper trade first.

## Features

* **5 strategies** written in plain pandas (no TA-Lib): the classic *EMA200 + RSI + engulfing* mean reversion,
  Bollinger snap-back, EMA-cross / pullback trend following, Donchian breakout and a **trendline breakout**
  driven by this repository's own trendline finder.
* **Backtester** that fills at the next open, pays slippage and commissions, handles gaps through stops,
  partial take-profit tiers, breakeven moves, ATR trailing stops, time stops and loss cool-downs.
* **Risk engine**: `shares = equity x risk% / stop distance`, capped by max position size, buying power and
  leverage 1.0; optional fractional Kelly, volatility targeting and drawdown throttling.
* **Optimizer** with an in-sample / out-of-sample split and anchored walk-forward, flagging over-fit parameter sets.
* **Robustness matrix** across many symbols and timeframes with a 0-100 robustness score.
* **Verdict ladder** (Reject -> Watchlist -> Incubate -> Candidate -> Production Candidate) with explicit reasons.
* **Portfolio backtest** of a basket of bots including the daily-return correlation between them.
* **Live / paper trading** on [Alpaca](https://alpaca.markets) with bracket orders (entry + stop + target),
  breakeven and trailing-stop management, daily loss limit, max positions and a PDT guard. `--dry-run`
  uses a local simulated broker with no network at all.
* **TradingView webhook** (Flask) that accepts the same JSON alert format as the reference crypto bot
  (`"long SL"`, `"long TP"`, `passphrase`, ...) and routes it to the stock broker.
* **Alerts** to Telegram and/or Discord for every entry, exit, stop move and error.
* Charts: equity + drawdown, candle charts with trades and indicator/trendline overlays.
* 70+ unit tests (`pytest`), all offline.

## Install

```bash
git clone <this repo> && cd trendline_finder_new
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt
cp .env.example .env                                     # add Alpaca / Telegram keys when you have them
cp config/portfolio.example.yaml config/portfolio.yaml   # edit your basket of bots
python -m pytest                                         # everything should pass offline
```

Python 3.10+ is required. Without any keys the bot uses free Yahoo Finance data and a local paper broker.

## Research workflow

```bash
# what strategies exist and their parameters
python -m stockbot strategies

# 1. backtest one idea (daily bars, fees + 5 bps slippage, SPY regime filter on by default)
python -m stockbot backtest --symbol AAPL --strategy mean_reversion --start 2015-01-01 \
    --params "use_engulfing=false,trend_side=above,sl_mult=2.5,tp_mult=5" --plot --trades

# 2. optimize on 70% of the history and check the other 30% (flags overfit parameter sets)
python -m stockbot optimize --symbol AAPL --strategy trend_following --start 2012-01-01 --max-combos 80
python -m stockbot optimize --symbol AAPL --strategy breakout --walk-forward 4      # anchored walk-forward

# 3. is it robust, or did it only work on one stock?
python -m stockbot robustness --strategy trend_following --symbols AAPL,MSFT,NVDA,AMZN,JPM,XOM,PG,COST \
    --params "entry_mode=pullback,adx_min=20" --trail-mult 3

# 4. combine non-correlated bots into a basket and check the correlation matrix
python -m stockbot portfolio --config config/portfolio.yaml --plot

# 5. what would the bots do on the last completed bar?
python -m stockbot scan --config config/portfolio.yaml
```

Add `--source synthetic` to any research command to run on generated data with no internet (useful for
trying the tooling), `--source csv` to read `data/<SYMBOL>.csv` files, or `--json` for machine-readable output.

### The verdict ladder

Every backtest ends with a verdict and the reasons for it (`stockbot/metrics.py`, `VerdictThresholds`):

| verdict | requires |
|---|---|
| Reject | < 20 trades, or net loss, or profit factor < 1.0, or max drawdown > 30% |
| Watchlist | profit factor < 1.2, drawdown > 20%, negative expectancy, or one trade is > 50% of the profit |
| Incubate | profit factor < 1.3, < 50 trades, or Sharpe < 0.5 |
| Candidate | profit factor >= 1.3, drawdown <= 20%, >= 50 trades, Sharpe >= 0.5 |
| Production Candidate | profit factor >= 1.5, drawdown <= 15%, >= 100 trades, Sharpe >= 1.0 **and** >= 60% of symbols profitable in the robustness matrix **and** out-of-sample profit factor >= 1.1 |

A single backtest can never be more than *Candidate*: the last step needs evidence from `robustness` and `optimize`.

## Strategies

| name | idea | default exits |
|---|---|---|
| `mean_reversion` | bullish engulfing candle after RSI(14) < 30, relative to the 200 EMA (the reference bot's Pine strategy). `use_engulfing=false` enters on the RSI cross instead; `trend_side=above/below/any` | stop 3 x ATR, target 5 x ATR |
| `bollinger_reversion` | close below the lower Bollinger band with RSI < 30, in the direction of the 200 EMA | stop 2 x ATR, exit at the middle band |
| `trend_following` | EMA 20/50 cross (`entry_mode=cross`) or pullback re-claim of the fast EMA (`pullback`) above the 200 EMA with ADX > 20 | stop 2 x ATR, target 6 x ATR, exit on cross-under |
| `breakout` | close above the 20-bar high on 1.2 x average volume, above the 200 EMA | stop 2 x ATR, exit below the 10-bar low (add `--trail-mult 3`) |
| `trendline_breakout` | close breaks above a resistance trendline joining >= 3 swing highs (this repo's extrema-joining algorithm, computed on a trailing window so there is no lookahead) | stop 2 x ATR, target 4 x ATR |

All strategies share `atr_len`, `sl_mult`, `tp_mult`, `min_atr_pct` (skip dead stocks) and `min_dollar_volume`
(skip illiquid stocks). Longs are only taken while the benchmark (SPY) is above its 200-day SMA unless
`--no-regime` / `regime_filter: false`; shorts are only taken in the opposite regime and only when `allow_shorts: true`.

Adding a strategy = one class with a `compute(df)` method that sets `long_entry`, `short_entry`, `long_exit`,
`short_exit` and optionally `stop_distance` / `target_distance` (see `stockbot/strategies/base.py`), plus one
line in `stockbot/strategies/__init__.py`.

## Paper and live trading

1. Create an Alpaca account, generate **paper** API keys and put them in `.env`.
2. Edit `config/portfolio.yaml`: one bot per symbol, risk per trade, max positions, daily loss limit.
3. Check the account and run the bots:

```bash
python -m stockbot account                                   # equity, positions, open orders
python -m stockbot live --config config/portfolio.yaml --dry-run --once   # local simulation, no orders sent anywhere
python -m stockbot live --config config/portfolio.yaml                    # Alpaca paper, loops forever
python -m stockbot live --config config/portfolio.yaml --once             # one pass, for cron / Task Scheduler
```

How it trades stocks:

* Daily bots run once per trading day at `daily_run_at` (16:05 ET) on the bar that just closed; the bracket
  order (market entry + stop + limit target) queues for the next open, which is exactly what the backtester
  assumes. Intraday bots run after each completed bar while the market is open.
* Position size = `equity x risk_per_trade_pct / |price - stop|`, rounded down to whole shares and capped by
  `max_position_pct`, buying power and `max_leverage` (1.0 = no margin).
* Guards before every entry: daily loss limit, max open positions, PDT guard (no new trades when equity < $25k
  and 3 day trades were already used), asset tradable / shortable, and "already in a position" (an opposite
  signal closes the old position first, like the reference bot).
* `breakeven_r` and `trail_mult` in the `execution` section are applied to open positions on every run by
  replacing the resting stop order.
* Every action is sent to Telegram / Discord when the tokens are set. State (last processed bar per bot,
  initial stops) is stored in `state/live_state.json` so restarts do not double-trade.
* Real money needs both `ALPACA_PAPER=false` in `.env` **and** `--live` on the command line.

A cron line that runs the daily bots after the close on weekdays:

```
10 16 * * 1-5  cd /path/to/repo && /path/to/python -m stockbot live --config config/portfolio.yaml --once >> logs/live.log 2>&1
```

## TradingView alerts -> stock orders

If you prefer to keep the strategy in TradingView, run the webhook and point an alert at it:

```bash
WEBHOOK_PASSPHRASE=change-me python -m stockbot webhook --port 5000          # add --dry-run to simulate
```

Alert message (webhook URL `https://your-host/webhook`):

```json
{"passphrase": "change-me", "ticker": "{{ticker}}", "action": "buy", "message": "entry",
 "price": {{close}}, "stop": {{plot("Long SL")}}, "target": {{plot("Long TP")}}}
```

`message` can be `entry`, `exit` or `... breakeven`; the reference bot's field names (`"long SL"`, `"long TP"`,
`"short SL"`, `"short TP"`, `subaccount`) are accepted as well. Expose the port with a tunnel such as ngrok or
run it on a small VPS; always keep the passphrase secret.

## Project layout

```
stockbot/
  cli.py            command line interface           strategies/   the five strategies + base class
  data.py           Yahoo / Alpaca / CSV / synthetic  trendlines.py support & resistance line finder
  indicators.py     EMA, RSI, ATR, ADX, Bollinger...  backtest.py   event-driven backtester
  metrics.py        performance metrics + verdict     optimize.py   grid search, in/out-of-sample, walk-forward
  robustness.py     symbol matrix, portfolio backtest regime.py     SPY market regime filter
  risk.py           position sizing                   execution.py  order engine with all the guards
  broker/alpaca.py  Alpaca REST client                broker/paper.py local simulated broker
  live.py           scheduling loop                   webhook.py    TradingView receiver (Flask)
  alerts.py         Telegram / Discord                plotting.py   charts
config/portfolio.example.yaml   example basket of bots        tests/   offline unit tests
```

## Legacy: crypto trendline finder

The original project in this repository (`main.py`, `fetcher.py`, `trendline_generator_new.py`, `plotter.py`)
finds trendlines by joining local extrema of gate.io candles. It still works unchanged
(`pip install -r requirements-legacy.txt && python main.py`); its algorithm now also powers the
`trendline_breakout` stock strategy through `stockbot/trendlines.py`.

Samples (1000 candles, 4h interval):

![BTC_USDT](https://user-images.githubusercontent.com/74061616/165458068-f3ce3088-0556-4a07-bf55-7e279d1e4dc6.png)

## Disclaimer

This software is for education and research. Trading stocks involves substantial risk of loss. Backtests
are not predictions, and every strategy here should be treated as *Reject* until your own robustness and
forward tests say otherwise. You are responsible for any orders sent to your brokerage account.
