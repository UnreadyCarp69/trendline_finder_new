import numpy as np
import pandas as pd
import pytest

from stockbot.backtest import run_backtest
from stockbot.config import ExecutionConfig, RiskConfig
from stockbot.strategies import get_strategy
from stockbot.strategies.base import Strategy


def make_df(opens, highs, lows, closes):
    idx = pd.date_range("2024-01-01", periods=len(opens), freq="B", tz="America/New_York")
    return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes, "volume": 1e6}, index=idx, dtype=float)


class Scripted(Strategy):
    """Fires the given signals at fixed bar indexes with a fixed stop/target distance."""
    name = "scripted"
    default_params = {"long_at": (), "short_at": (), "exit_at": (), "stop": 1.0, "target": 2.0}

    def compute(self, df):
        n = len(df)
        df["long_entry"] = [i in self.p["long_at"] for i in range(n)]
        df["short_entry"] = [i in self.p["short_at"] for i in range(n)]
        df["long_exit"] = [i in self.p["exit_at"] for i in range(n)]
        df["short_exit"] = df["long_exit"]
        df["stop_distance"] = float(self.p["stop"])
        df["target_distance"] = float(self.p["target"]) if self.p["target"] else np.nan
        return df


RISK = RiskConfig(risk_per_trade_pct=0.5, max_position_pct=100.0)
NOFEE = ExecutionConfig(slippage_bps=0.0)


def test_entry_next_open_and_target_fill():
    df = make_df(opens=[100, 100, 100, 100, 101, 101], highs=[101, 101, 101, 101, 103.5, 102],
                 lows=[99, 99, 99, 99.5, 100.5, 100], closes=[100, 100, 100, 100.5, 102, 101])
    res = run_backtest(df, Scripted(long_at=(2,), stop=1.0, target=2.0), NOFEE, RISK, 10_000, "T")
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.entry_time == df.index[3] and t.entry_price == 100.0
    assert t.shares == 50.0                      # 0.5% of 10k = $50 / $1 stop
    assert t.reason == "target" and t.exit_price == 102.0 and t.exit_time == df.index[4]
    assert t.pnl == pytest.approx(100.0) and t.r == pytest.approx(2.0)
    assert res.equity.iloc[-1] == pytest.approx(10_100.0)


def test_gap_through_stop_fills_at_open():
    df = make_df(opens=[100, 100, 100, 100, 97], highs=[101] * 5, lows=[99, 99, 99, 99.5, 96], closes=[100, 100, 100, 100, 96.5])
    res = run_backtest(df, Scripted(long_at=(2,), stop=1.0, target=5.0), NOFEE, RISK, 10_000, "T")
    t = res.trades[0]
    assert t.reason == "stop_gap" and t.exit_price == 97.0
    assert t.pnl == pytest.approx(-150.0)


def test_stop_first_when_both_hit_in_one_bar():
    df = make_df(opens=[100, 100, 100, 100, 100], highs=[101, 101, 101, 101, 105], lows=[99, 99, 99, 99.5, 98],
                 closes=[100, 100, 100, 100, 100])
    conservative = run_backtest(df, Scripted(long_at=(2,), stop=1.0, target=2.0), ExecutionConfig(slippage_bps=0, stop_first=True), RISK, 10_000, "T")
    optimistic = run_backtest(df, Scripted(long_at=(2,), stop=1.0, target=2.0), ExecutionConfig(slippage_bps=0, stop_first=False), RISK, 10_000, "T")
    assert conservative.trades[0].reason == "stop" and optimistic.trades[0].reason == "target"


def test_signal_exit_fills_next_open():
    df = make_df(opens=[100, 100, 100, 100, 100, 100.8, 100], highs=[100.5] * 7, lows=[99.5] * 7, closes=[100] * 7)
    res = run_backtest(df, Scripted(long_at=(2,), exit_at=(4,), stop=3.0, target=0.0), NOFEE, RISK, 10_000, "T")
    t = res.trades[0]
    assert t.reason == "signal" and t.exit_time == df.index[5] and t.exit_price == pytest.approx(100.8)


def test_slippage_and_commissions_are_charged():
    df = make_df(opens=[100, 100, 100, 100, 101], highs=[101, 101, 101, 101, 104], lows=[99.5] * 5, closes=[100, 100, 100, 100, 103])
    ex = ExecutionConfig(slippage_bps=10.0, commission_per_share=0.01, commission_pct=0.0)
    res = run_backtest(df, Scripted(long_at=(2,), stop=1.0, target=2.0), ex, RISK, 10_000, "T")
    t = res.trades[0]
    assert t.entry_price == pytest.approx(100.1)          # 10 bps slippage on the market entry
    assert t.exit_price == pytest.approx(102.1)           # limit target = entry + 2, no slippage
    assert t.fees == pytest.approx(0.01 * t.shares * 2)
    assert res.metrics["fees_paid"] == pytest.approx(t.fees)


def test_shorts_only_when_allowed():
    df = make_df(opens=[100] * 6, highs=[100.5] * 6, lows=[99.5, 99.5, 99.5, 99.5, 97.5, 99.5], closes=[100] * 6)
    res = run_backtest(df, Scripted(short_at=(2,), stop=1.0, target=2.0), NOFEE, RiskConfig(allow_shorts=False, risk_per_trade_pct=0.5, max_position_pct=100), 10_000, "T")
    assert res.trades == []
    res = run_backtest(df, Scripted(short_at=(2,), stop=1.0, target=2.0), NOFEE, RiskConfig(allow_shorts=True, risk_per_trade_pct=0.5, max_position_pct=100), 10_000, "T")
    assert len(res.trades) == 1 and res.trades[0].side == "short" and res.trades[0].reason == "target"
    assert res.trades[0].pnl == pytest.approx(100.0)


def test_time_stop_and_cooldown():
    n = 12
    df = make_df(opens=[100] * n, highs=[100.4] * n, lows=[99.6] * n, closes=[100] * n)
    df.loc[df.index[5], "low"] = 98.0   # bar 5 stops the first trade out
    ex = ExecutionConfig(slippage_bps=0, max_bars=3, cooldown_bars=4)
    res = run_backtest(df, Scripted(long_at=(2, 6, 7, 10), stop=1.0, target=5.0), ex, RISK, 10_000, "T")
    reasons = [t.reason for t in res.trades]
    assert reasons[0] == "stop"
    # loss at bar 5 -> cooldown until bar 9, so the signals at 6 and 7 are skipped; bar 10 fires and times out
    assert len(res.trades) == 2 and res.trades[1].signal_time == df.index[10]
    assert res.trades[1].reason in ("time", "end")


def test_tp_tiers_and_breakeven():
    n = 8
    df = make_df(opens=[100] * n, highs=[100.5, 100.5, 100.5, 100.5, 101.2, 100.5, 100.5, 100.5],
                 lows=[99.5, 99.5, 99.5, 99.5, 99.8, 99.9, 99.5, 99.5], closes=[100] * n)
    ex = ExecutionConfig(slippage_bps=0, tp_tiers=[[1.0, 0.5]], breakeven_r=1.0)
    res = run_backtest(df, Scripted(long_at=(2,), stop=1.0, target=3.0), ex, RISK, 10_000, "T")
    t = res.trades[0]
    tier_fills = [f for f in t.exits if f.reason == "tp_tier"]
    assert len(tier_fills) == 1 and tier_fills[0].shares == 25.0 and tier_fills[0].price == 101.0
    # after 1R the stop is at breakeven (100); bar 5 low 99.9 stops the rest out at 100 for zero loss
    assert t.exits[-1].reason == "stop" and t.exits[-1].price == 100.0
    assert t.pnl == pytest.approx(25.0)
    assert res.equity.iloc[-1] == pytest.approx(10_025.0)


def test_trailing_stop_locks_in_profit():
    n = 10
    closes = [100, 100, 100, 100, 102, 104, 106, 108, 105, 104]
    df = make_df(opens=closes, highs=[c + 0.5 for c in closes], lows=[c - 0.5 for c in closes], closes=closes)
    ex = ExecutionConfig(slippage_bps=0, trail_mult=1.0)
    strat = Scripted(long_at=(2,), stop=1.0, target=0.0, atr_len=2)
    res = run_backtest(df, strat, ex, RISK, 10_000, "T")
    t = res.trades[0]
    assert t.reason in ("stop", "stop_gap") and t.pnl > 0


def test_fill_at_close_mode():
    df = make_df(opens=[100] * 5, highs=[101, 101, 101, 104, 101], lows=[99, 99, 99, 100, 99], closes=[100, 100, 100.5, 103, 100])
    res = run_backtest(df, Scripted(long_at=(2,), stop=1.0, target=2.0), ExecutionConfig(slippage_bps=0, fill="close"), RISK, 10_000, "T")
    t = res.trades[0]
    assert t.entry_time == df.index[2] and t.entry_price == 100.5 and t.reason == "target"


def test_open_position_closed_at_end_and_equity_consistent(bars):
    res = run_backtest(bars, get_strategy("trend_following", adx_min=0.0), ExecutionConfig(), RiskConfig(), 10_000, "SYN")
    assert not res.equity.isna().any()
    assert all(t.is_closed for t in res.trades)
    assert res.equity.iloc[-1] == pytest.approx(10_000 + sum(t.pnl for t in res.trades), rel=1e-9)
    assert res.metrics["trades"] == len(res.trades)
    label, _ = res.verdict()
    assert label in ("Reject", "Watchlist", "Incubate", "Candidate", "Production Candidate")
    assert "initial_stop" in res.trades_df().columns
