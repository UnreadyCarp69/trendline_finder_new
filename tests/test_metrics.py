import math

import numpy as np
import pandas as pd

from stockbot.metrics import VerdictThresholds, compute_metrics, format_metrics, max_drawdown, objective_value, verdict


class T:
    def __init__(self, pnl, r=0.0, side="long", bars=1, reason="target", fees=0.0):
        self.pnl, self.r, self.side, self.bars, self.reason, self.fees = pnl, r, side, bars, reason, fees
        self.is_closed = True


def test_max_drawdown():
    eq = pd.Series([100, 120, 90, 95, 130, 100])
    dd, dur = max_drawdown(eq)
    assert math.isclose(dd, 25.0)
    assert dur == 2


def test_compute_metrics_basic():
    eq = pd.Series(np.linspace(10_000, 11_000, 253), index=pd.date_range("2024-01-01", periods=253, freq="B"))
    trades = [T(300, 2.0), T(-100, -1.0), T(800, 3.0, reason="stop"), T(0, 0.0)]
    m = compute_metrics(trades, eq, 10_000, 252)
    assert m["trades"] == 4 and m["wins"] == 2 and m["losses"] == 2
    assert math.isclose(m["profit_factor"], 1100 / 100)
    assert math.isclose(m["net_profit"], 1000.0)
    assert m["sharpe"] > 0 and m["max_drawdown_pct"] == 0.0
    assert m["exit_reasons"] == {"target": 3, "stop": 1}
    assert "Profit factor" in format_metrics(m, "title")


def _metrics(**over):
    base = {"trades": 120, "net_profit": 5000.0, "profit_factor": 1.8, "max_drawdown_pct": 10.0, "sharpe": 1.3,
            "expectancy_r": 0.4, "best_trade_share_pct": 10.0}
    base.update(over)
    return base


def test_verdict_ladder():
    assert verdict(_metrics(trades=5))[0] == "Reject"
    assert verdict(_metrics(profit_factor=0.9))[0] == "Reject"
    assert verdict(_metrics(max_drawdown_pct=35))[0] == "Reject"
    assert verdict(_metrics(profit_factor=1.1))[0] == "Watchlist"
    assert verdict(_metrics(best_trade_share_pct=70))[0] == "Watchlist"
    assert verdict(_metrics(trades=30))[0] == "Incubate"
    assert verdict(_metrics(sharpe=0.3))[0] == "Incubate"
    label, reasons = verdict(_metrics())
    assert label == "Candidate" and any("robustness" in r for r in reasons)
    assert verdict(_metrics(), {"pct_profitable_symbols": 0.4})[0] == "Candidate"
    assert verdict(_metrics(), {"pct_profitable_symbols": 0.8, "oos_profit_factor": 1.4})[0] == "Production Candidate"
    assert verdict(_metrics(), {"pct_profitable_symbols": 0.8, "oos_profit_factor": 0.9})[0] == "Candidate"


def test_custom_thresholds():
    th = VerdictThresholds(reject_min_trades=200)
    assert verdict(_metrics(), thresholds=th)[0] == "Reject"


def test_objectives():
    m = _metrics(return_over_max_dd=3.0, net_profit_pct=50.0, trades=100, expectancy_r=0.5)
    assert objective_value(m, "return_over_dd") == 3.0
    assert objective_value(m, "profit_factor") == 1.8
    assert objective_value(m, "sharpe") == 1.3
    assert objective_value({"trades": 0}, "sharpe") < -1e8
