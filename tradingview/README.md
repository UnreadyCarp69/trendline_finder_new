# Stock Confluence Sniper (TradingView)

A Pine Script v6 signal and risk tool for stocks and ETFs. It finds five kinds of entry setup, grades
each signal from A+ to C, draws the stop and three targets, sizes the position, tracks every signal to
its outcome, and shows the results on the chart so you can see whether the signals are worth taking on
the symbol in front of you.

| File | What it is |
| --- | --- |
| `stock_confluence_sniper.pine` | The indicator. This is the source of truth. |
| `stock_confluence_sniper_strategy.pine` | The same engine with orders, for the Strategy Tester. Generated, do not edit. |
| `build_strategy.py` | Rebuilds the strategy file from the indicator: `python3 tradingview/build_strategy.py` |

## Read this first: what the testing showed

The signals on their own were **about break-even after slippage** in testing. They are a way to find
and manage setups, not a money machine. The numbers are in [Test results](#test-results). The on-chart
statistics, the edge report and the strategy edition exist so you can check your own symbols instead of
trusting anyone's claims, including this document's.

## Install

1. In TradingView open the Pine Editor, create a new indicator, paste `stock_confluence_sniper.pine`,
   save, and click **Add to chart**.
2. For backtests, do the same with `stock_confluence_sniper_strategy.pine` and open the Strategy Tester.
3. Use a regular (not Heikin Ashi or Renko) candle chart. The dashboard warns you if the chart is synthetic.

Pre-market high and low only exist if the chart shows extended hours. All test results below were
measured on regular-hours charts.

## The five setups

All setups trade with the trend (fast EMA 50 against slow EMA 200) unless you allow counter-trend sweeps.
Shorts mirror the long rules.

| Setup | Long trigger |
| --- | --- |
| Trend pullback | Price dips through the pullback EMA (21) and closes back above it on a bullish bar, above the slow EMA. |
| Liquidity sweep | A swing low or key low is traded through and price closes back above it, on the same bar or within 3 bars of closing below it. |
| Level breakout | A bullish bar that closes in the top 40% of its range, above the previous-day high, pre-market high, opening-range high or a swing high. |
| VWAP reclaim | Price closes back above VWAP on a bullish bar. |
| Trendline break | Price closes above an auto-drawn falling resistance line through recent pivot highs (a bull flag). |

Key levels on intraday charts: previous regular session high and low (PDH, PDL), today's pre-market
high and low (PMH, PML), and the high and low of the first 15 minutes (ORH, ORL).

A signal appears when its bar closes and never repaints. Higher-timeframe values come from the last
completed higher-timeframe bar.

## Score and grades

Every signal gets a 0 to 100 score. Factors that are unavailable on a chart are left out and the rest
are re-scaled. **A+** is 85 or more, **A** 70, **B** 55, **C** below 55. Hover a signal label to see
the checklist behind its score.

| Factor | Points |
| --- | --- |
| Market: benchmark trend agrees (22), relative strength agrees (3) | 25 |
| Time of day on intraday stock charts: morning 25, afternoon 8, midday 0 | 25 |
| Trend structure: EMA direction (10), fast EMA slope (3), EMA spread (2) | 15 |
| Signal candle closes near its extreme | 12 |
| Higher timeframe 1 agrees | 5 |
| Volume: relative volume of the signal bar | 5 |
| ADX strong (2), DI agrees (2) | 4 |
| Higher timeframe 2 agrees | 3 |
| Right side of VWAP | 3 |
| RSI in the trend zone | 3 |

Each extra setup firing on the same bar adds 5 points.

The weights follow the measurements below, which is why the two things traders usually treat as
confirmations (higher timeframe, volume) count for little. With the default entry window and benchmark
filter switched on, every signal already has the two heaviest factors, so grades start at B.

## Why the defaults are what they are

Measured on 5-minute charts of AAPL, NVDA and TSLA over one year from December 2025, with every hard
filter off: about 2,540 trades, 1 tick of slippage per side, default stops and targets. Figures are the
average result per trade in R (1R = the initial risk).

| Factor | When it agreed | When it did not | Consistent across the 3 symbols |
| --- | --- | --- | --- |
| Entry before 11:30 exchange time | +0.05R | −0.08R | yes |
| Benchmark (SPY) trend agrees | +0.02R | −0.08R | yes |
| Strong signal candle | +0.01R | −0.06R | 2 of 3 |
| 1-hour trend agrees | −0.04R | +0.02R | yes, in the wrong direction |
| Stock in play (day volume above normal) | −0.06R | +0.02R | no benefit |
| High bar volume, VWAP side, relative strength, ADX, RSI zone, EMA slope | | | no consistent benefit |

So the **morning entry window (09:35 to 11:30)** and the **benchmark trend filter** are on by default,
and the higher-timeframe and volume filters are off. Three symbols, one year and one timeframe is a
small sample, and the defaults were chosen on it. Treat them as a starting point.

## Test results

Default settings, 5-minute chart, 1 tick of slippage per side, no commission.

| Symbol | Measured with | Period | Entries | Net result | Profit factor |
| --- | --- | --- | --- | --- | --- |
| NVDA | Strategy Tester, final build | 15 Dec 2025 to 24 Dec 2026 | about 330 | +14.8R (max drawdown 24R) | 1.09 |
| NVDA | Indicator's own statistics | about the same year | 339 (50% winners) | +10.8R | 1.07 |
| META | Strategy Tester, earlier build with the same rules | one year, 2025 to 2026 | about 300 | −3.2R | 0.98 |

NVDA was one of the three symbols used to choose the defaults. META was not. The two NVDA rows differ
because the indicator assumes the stop is hit first whenever a bar touches both the stop and a target,
while TradingView's tester guesses the order from the bar's shape.

## How a trade is managed

- Entry at the close of the signal bar. One position at a time. An opposite signal reverses by default.
- Stop: ATR × 1.5 by default, or beyond recent structure, or a hybrid of the two.
- Targets at 1R, 2R and 3R. Half the position comes off at TP1 and a quarter at TP2.
- The stop moves to the entry price after TP1 (optional stepped trail, or a fixed stop).
- On charts below 1 hour an open trade is closed on the last bar of the session.
- Gaps fill at the open price. Entries, stops and market exits pay the slippage you set. Target exits
  are treated as limit orders.

### Position size

Shares = account × risk % ÷ stop distance, capped at a share of the account (100% by default) and
rounded down to whole shares. On intraday charts the stop is usually tight enough that the cap is what
limits the trade. Example from a test run: a 25,000 account risking 1% has a 250 budget, but 176 shares
of NVDA was the most the cap allowed, which put about 115 at risk. The dashboard and the signal tooltip
show the cash actually at risk and say `capped` when this happens.

## Dashboard and edge report

The dashboard shows the trend on the chart and two higher timeframes, the benchmark trend, relative
strength, bar and day relative volume, ADX, VWAP distance, RSI, session state, days to earnings, the
current setup quality, the open trade in R, the next position size, and the results of every signal on
the loaded history: win rate, target hit rates, net and average R, profit factor, and results by grade.

Turn on **Edge report** to see the average result when each factor agreed with the trade and when it
did not, plus results by setup and by time of day. A factor that is switched on as a hard filter has no
trades against it, so to measure a filter turn it off and set the minimum grade to C. Read the trade
counts in brackets: small samples are noise.

Relative volume compares each intraday bar with the same time slot on previous sessions, so the open
and close do not always look "high volume".

## Alerts

Named conditions in the alert dialog: BUY signal, SELL signal, any signal, A / A+ signal only, TP1, TP2
and TP3 hit, stop hit, stop moved, trade closed, bullish and bearish liquidity sweep, trend turned
bullish and bearish.

For full trade details pick the condition **Any alert() function call**. Tick *Send alert() messages as
JSON* to get machine-readable messages for a webhook:

```json
{"script":"SCS","ticker":"NVDA","timeframe":"5","action":"buy","grade":"A","score":78,"setup":"SWEEP PDL + VWAP","entry":142.12,"stop":141.31,"tp1":142.93,"tp2":143.74,"tp3":144.55,"qty":176}
{"script":"SCS","ticker":"NVDA","timeframe":"5","action":"tp1","price":142.93,"closed_pct":50}
{"script":"SCS","ticker":"NVDA","timeframe":"5","action":"move_stop","stop":142.12}
{"script":"SCS","ticker":"NVDA","timeframe":"5","action":"close","reason":"BE","price":142.11,"result_r":0.49}
```

`action` is `buy`, `sell`, `tp1`, `tp2`, `tp3`, `move_stop` or `close`. `closed_pct` is the share of
the original position closed so far. `reason` is `SL`, `BE`, `TRAIL`, `TP1`, `TP2`, `TP3`, `EOD`,
`TIME` or `REV`. When several things happen on one bar the order is target, stop move, close, new
signal, so a reversal arrives as a close followed by an entry.

## Strategy edition

The strategy places the same trades as the indicator: a market entry on the close of the signal bar,
three scale-out exits that share the engine's stop, and a market close for session-end and time-stop
exits. A reversal is carried out by the opposite entry. Its properties start at 25,000 capital, 50% margin, 1 tick of slippage and no
commission. Set your broker's commission before you trust a result.

- TradingView counts each scale-out as a separate trade, so its trade count is about three times the
  number of entries and its "percent profitable" is not the indicator's win rate.
- To read results in R, set *Size positions from* to **Initial capital (fixed)** and lower the risk per
  trade (0.1% works) so the position cap never binds. Net profit ÷ the cash risked per trade is then
  the net R.
- In the strategy edition the dashboard refreshes when a bar closes, not on every tick.

## Limits and things not verified

- Tested on 5-minute charts of US large caps, and on a daily chart only for whether it runs. Other
  markets and timeframes are untested. Time of day is scored in exchange time and the default benchmark
  is SPY, so change the benchmark for non-US stocks.
- Checked by compiling and running the scripts on TradingView's servers and reading their numeric
  outputs. Nobody has looked at the drawings on a live chart, and live alert delivery and webhooks have
  not been exercised.
- Pre-market levels were not tested, because the test runs used regular-hours bars.
- The earnings filter knows only the next scheduled report, so it affects current signals, not history.
- Statistics cover only the bars your TradingView plan loads.

Educational tool, not financial advice.
