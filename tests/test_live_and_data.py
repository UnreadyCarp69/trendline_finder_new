import numpy as np
import pandas as pd
import pytest

from stockbot.alerts import Notifier
from stockbot.broker.paper import PaperBroker
from stockbot.config import BotConfig, ExecutionConfig, PortfolioConfig, RiskConfig
from stockbot.data import DataLoader, drop_incomplete_bar, normalize_ohlcv, synthetic_ohlcv
from stockbot.execution import OrderEngine
from stockbot.live import LiveTrader
from stockbot.regime import align_regime, market_regime
from stockbot.strategies import STRATEGIES
from stockbot.strategies.base import Strategy


class AlwaysLong(Strategy):
    name = "always_long_test"
    description = "test helper: long on every bar"
    default_params = {}

    def compute(self, df):
        df["long_entry"] = True
        return df


STRATEGIES[AlwaysLong.name] = AlwaysLong


def test_normalize_ohlcv_handles_messy_columns():
    raw = pd.DataFrame({"Date": ["2024-01-02", "2024-01-03", "2024-01-03"], "Open": [1, 2, 2], "High": [2, 3, 3],
                        "Low": [0.5, 1, 1], "Close": [1.5, 2.5, 2.6], "Volume": [10, 20, 20]})
    df = normalize_ohlcv(raw)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert len(df) == 2 and str(df.index.tz) == "America/New_York"
    assert df["close"].iloc[-1] == 2.6


def test_drop_incomplete_bar_daily_and_intraday():
    df = synthetic_ohlcv(n=5, start="2026-08-31")
    last_day = df.index[-1]
    before_close = last_day.normalize() + pd.Timedelta(hours=12)
    after_close = last_day.normalize() + pd.Timedelta(hours=16, minutes=1)
    assert len(drop_incomplete_bar(df, "1d", before_close)) == 4
    assert len(drop_incomplete_bar(df, "1d", after_close)) == 5
    intra = df.copy()
    intra.index = pd.date_range("2026-09-01 09:30", periods=5, freq="15min", tz="America/New_York")
    assert len(drop_incomplete_bar(intra, "15m", intra.index[-1] + pd.Timedelta(minutes=5))) == 4
    assert len(drop_incomplete_bar(intra, "15m", intra.index[-1] + pd.Timedelta(minutes=15))) == 5


def test_loader_synthetic_and_csv(tmp_path):
    loader = DataLoader(source="synthetic", cache_dir=None)
    df = loader.get("ABC", "1d", lookback_bars=300)
    assert len(df) == 300
    path = tmp_path / "XYZ.csv"
    df.to_csv(path)
    csv_loader = DataLoader(source="csv", csv_dir=tmp_path, cache_dir=None)
    back = csv_loader.get("xyz", "1d")
    assert len(back) == 300 and np.allclose(back["close"].values, df["close"].values)


def test_regime_alignment_no_lookahead(bars):
    reg = market_regime(bars)
    assert reg["risk_on"].dtype == bool
    daily = reg["risk_on"]
    intraday_idx = pd.date_range(bars.index[300], periods=10, freq="30min")
    aligned = align_regime(daily, intraday_idx, intraday=True)
    assert len(aligned) == 10 and aligned.iloc[0] == daily.iloc[299]


def test_portfolio_config_roundtrip(tmp_path):
    cfg = PortfolioConfig.from_dict({
        "name": "t", "initial_capital": 20000, "risk": {"risk_per_trade_pct": 2.0},
        "execution": {"tp_tiers": [[1, 0.5]], "trail_mult": 2},
        "bots": [{"symbol": "aapl", "strategy": "mean_reversion", "params": {"sl_mult": 2},
                  "execution": {"trail_mult": 0}}],
    })
    assert cfg.bots[0].symbol == "AAPL" and cfg.risk.risk_per_trade_pct == 2.0
    assert cfg.execution_for(cfg.bots[0]).trail_mult == 0 and cfg.execution_for(cfg.bots[0]).tp_tiers == [[1.0, 0.5]]
    with pytest.raises(ValueError):
        PortfolioConfig.from_dict({"bots": [{"symbol": "A", "strategy": "x", "nope": 1}]})
    yaml_path = tmp_path / "p.yaml"
    yaml_path.write_text("name: y\nbots:\n  - symbol: msft\n    strategy: breakout\n")
    assert PortfolioConfig.load(yaml_path).bots[0].strategy == "breakout"


def test_live_trader_places_trade_once(tmp_path):
    cfg = PortfolioConfig(name="live-test", initial_capital=50_000, regime_filter=False, lookback_bars=100,
                          risk=RiskConfig(risk_per_trade_pct=1.0, max_position_pct=50.0),
                          execution=ExecutionConfig(breakeven_r=1.0),
                          bots=[BotConfig(symbol="SYN", strategy="always_long_test", interval="1d")])
    broker = PaperBroker(equity=50_000)
    engine = OrderEngine(broker, cfg.risk, Notifier(), paper=True)
    loader = DataLoader(source="synthetic", cache_dir=None)
    trader = LiveTrader(cfg, engine, loader, state_path=tmp_path / "state.json")
    now = pd.Timestamp("2030-01-10 16:30", tz="America/New_York")
    results = trader.run_once(force=True, now=now)
    assert results[0]["action"] == "entry" and results[0]["result"]["success"], results
    assert broker.get_position("SYN") is not None
    assert (tmp_path / "state.json").exists()
    # same bar again -> skipped, position untouched
    results = trader.run_once(force=True, now=now)
    assert results[0]["action"] == "skip"
    # persistence: a new trader instance reloads the bookkeeping
    again = LiveTrader(cfg, OrderEngine(broker, cfg.risk, Notifier()), loader, state_path=tmp_path / "state.json")
    assert "SYN" in again.engine.trade_state


def test_is_due_schedule():
    cfg = PortfolioConfig(daily_run_at="16:05", bots=[BotConfig(symbol="A", strategy="breakout"),
                                                      BotConfig(symbol="B", strategy="breakout", interval="15m")])
    trader = LiveTrader(cfg, OrderEngine(PaperBroker(), RiskConfig(), Notifier()), DataLoader("synthetic", cache_dir=None),
                        state_path="/nonexistent/dir/state.json")
    daily, intra = cfg.bots
    early = pd.Timestamp("2030-01-08 10:00", tz="America/New_York")   # a Tuesday
    late = pd.Timestamp("2030-01-08 16:10", tz="America/New_York")
    assert not trader.is_due(daily, early, True) and trader.is_due(daily, late, False)
    trader.state["last_bar"][daily.name] = late.normalize().isoformat()
    assert not trader.is_due(daily, late, False)
    assert trader.is_due(intra, early, True) and not trader.is_due(intra, early, False)
