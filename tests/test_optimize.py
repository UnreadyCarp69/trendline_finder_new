from stockbot.config import ExecutionConfig, RiskConfig
from stockbot.optimize import optimize, param_combinations, walk_forward
from stockbot.strategies import strategy_class


def test_param_combinations():
    grid = {"a": [1, 2, 3], "b": ["x", "y"]}
    combos = param_combinations(grid)
    assert len(combos) == 6 and {"a": 1, "b": "x"} in combos
    assert len(param_combinations(grid, max_combos=4)) == 4
    assert param_combinations({}) == [{}]


def test_optimize_returns_ranked_table(bars):
    cls = strategy_class("bollinger_reversion")
    table = optimize(bars, cls, grid={"bb_std": [1.5, 2.0], "sl_mult": [1.5, 3.0]}, execution=ExecutionConfig(),
                     risk=RiskConfig(), symbol="SYN", is_frac=0.7, min_trades=1)
    assert len(table) == 4
    assert list(table["objective_is"]) == sorted(table["objective_is"], reverse=True)
    assert {"is_trades", "oos_trades", "is_profit_factor", "oos_profit_factor", "overfit"} <= set(table.columns)


def test_walk_forward_windows(bars):
    cls = strategy_class("trend_following")
    wf = walk_forward(bars, cls, grid={"adx_min": [0.0, 15.0]}, execution=ExecutionConfig(), risk=RiskConfig(),
                      symbol="SYN", n_windows=2, is_frac=0.6, max_combos=2, min_trades=1)
    assert wf["summary"]["windows"] == 2
    assert len(wf["equity"]) > 0
    assert all("params" in w and "oos" in w for w in wf["windows"])
