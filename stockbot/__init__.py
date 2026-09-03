"""stockbot - a stock-only algorithmic trading bot.

Pipeline (mirrors the "AI trading bot" workflow, adapted to US equities):

    strategy idea  ->  backtest with fees & slippage  ->  optimize / robustness matrix
                   ->  verdict (Reject ... Production Candidate)
                   ->  paper / live execution on Alpaca with risk-based sizing
                   ->  Telegram / Discord alerts to your phone
"""

__version__ = "0.1.0"
