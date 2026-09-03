"""Parameter optimization with an in-sample / out-of-sample split and anchored walk-forward.

One backtest is run per parameter set over the whole history; trades and equity are then split at
the in-sample boundary so the out-of-sample figures share the same indicator warm-up and never
touch parameters chosen on their own data.
"""
from __future__ import annotations

import itertools
import random
from typing import Callable

import numpy as np
import pandas as pd

from .backtest import BacktestResult, run_backtest
from .config import ExecutionConfig, RiskConfig
from .data import bars_per_year
from .metrics import compute_metrics, objective_value

KEY_METRICS = ("trades", "net_profit_pct", "profit_factor", "max_drawdown_pct", "sharpe", "win_rate_pct", "expectancy_r")


def param_combinations(grid: dict, max_combos: int | None = None, seed: int = 0) -> list[dict]:
    if not grid:
        return [{}]
    keys = sorted(grid)
    combos = [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]
    if max_combos and len(combos) > max_combos:
        rng = random.Random(seed)
        combos = rng.sample(combos, max_combos)
    return combos


def split_metrics(result: BacktestResult, split_idx: int) -> tuple[dict, dict]:
    """Metrics for equity[:split] and equity[split:] (the second re-based to its starting equity)."""
    eq = result.equity
    bpy = bars_per_year(result.interval)
    split_time = eq.index[split_idx]
    is_trades = [t for t in result.trades if t.entry_time < split_time]
    oos_trades = [t for t in result.trades if t.entry_time >= split_time]
    is_eq = eq.iloc[:split_idx]
    oos_eq = eq.iloc[split_idx:]
    is_m = compute_metrics(is_trades, is_eq, result.initial_capital, bpy)
    oos_start = float(is_eq.iloc[-1]) if len(is_eq) else result.initial_capital
    oos_m = compute_metrics(oos_trades, oos_eq, oos_start, bpy)
    return is_m, oos_m


def optimize(df: pd.DataFrame, strategy_cls, base_params: dict | None = None, grid: dict | None = None,
             execution: ExecutionConfig | None = None, risk: RiskConfig | None = None,
             initial_capital: float = 10_000.0, symbol: str = "", interval: str = "1d",
             regime: pd.Series | None = None, is_frac: float = 0.7, objective: str = "return_over_dd",
             max_combos: int | None = 100, seed: int = 0, progress: Callable[[int, int], None] | None = None,
             min_trades: int = 10) -> pd.DataFrame:
    """Return a DataFrame of parameter sets ranked by the in-sample objective, with OOS columns beside them."""
    base_params = base_params or {}
    grid = grid if grid is not None else strategy_cls.param_grid
    combos = param_combinations(grid, max_combos, seed)
    split_idx = int(len(df) * is_frac)
    rows = []
    for i, combo in enumerate(combos):
        params = {**base_params, **combo}
        result = run_backtest(df, strategy_cls(**params), execution, risk, initial_capital, symbol, interval, regime)
        is_m, oos_m = split_metrics(result, split_idx)
        row = {"params": params}
        row.update({f"is_{k}": is_m[k] for k in KEY_METRICS})
        row.update({f"oos_{k}": oos_m[k] for k in KEY_METRICS})
        row["objective_is"] = objective_value(is_m, objective) if is_m["trades"] >= min_trades else -1e9
        row["objective_oos"] = objective_value(oos_m, objective)
        row["overfit"] = bool(is_m["trades"] >= min_trades and (oos_m["trades"] == 0 or oos_m["profit_factor"] < 1.0))
        rows.append(row)
        if progress:
            progress(i + 1, len(combos))
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table = table.sort_values("objective_is", ascending=False).reset_index(drop=True)
    return table


def walk_forward(df: pd.DataFrame, strategy_cls, base_params: dict | None = None, grid: dict | None = None,
                 execution: ExecutionConfig | None = None, risk: RiskConfig | None = None,
                 initial_capital: float = 10_000.0, symbol: str = "", interval: str = "1d",
                 regime: pd.Series | None = None, n_windows: int = 4, is_frac: float = 0.6,
                 objective: str = "return_over_dd", max_combos: int | None = 60, seed: int = 0,
                 min_trades: int = 10) -> dict:
    """Anchored walk-forward: the last (1-is_frac) of the data is cut into n_windows test windows; for
    each window the parameters are chosen on *all* data before it and evaluated only on that window."""
    base_params = base_params or {}
    grid = grid if grid is not None else strategy_cls.param_grid
    n = len(df)
    first_test = int(n * is_frac)
    edges = np.linspace(first_test, n, n_windows + 1).astype(int)
    windows = []
    stitched = []
    for k in range(n_windows):
        start, end = int(edges[k]), int(edges[k + 1])
        if end - start < 5:
            continue
        table = optimize(df.iloc[:end], strategy_cls, base_params, grid, execution, risk, initial_capital, symbol,
                         interval, regime.iloc[:end] if regime is not None else None,
                         is_frac=start / end, objective=objective, max_combos=max_combos, seed=seed + k,
                         min_trades=min_trades)
        if table.empty:
            continue
        best = table.iloc[0]
        oos = {k2: best[f"oos_{k2}"] for k2 in KEY_METRICS}
        windows.append({"window": k + 1, "train_end": df.index[start], "test_end": df.index[end - 1],
                        "params": best["params"], "oos": oos, "is_objective": best["objective_is"]})
        # re-run the best params on the full history to extract the OOS equity slice
        result = run_backtest(df.iloc[:end], strategy_cls(**best["params"]), execution, risk, initial_capital, symbol,
                              interval, regime.iloc[:end] if regime is not None else None)
        seg = result.equity.iloc[start:end]
        stitched.append(seg / float(result.equity.iloc[start - 1]) if start > 0 else seg / initial_capital)
    if stitched:
        curve = pd.concat([s for s in stitched])
        # chain the windows multiplicatively into one equity path
        chained = []
        level = initial_capital
        for s in stitched:
            chained.append(s * level)
            level = float(chained[-1].iloc[-1])
        equity = pd.concat(chained)
    else:
        curve = equity = pd.Series(dtype=float)
    oos_pfs = [w["oos"]["profit_factor"] for w in windows if w["oos"]["trades"] > 0]
    summary = {
        "windows": len(windows),
        "windows_profitable": int(sum(1 for w in windows if w["oos"]["net_profit_pct"] > 0)),
        "oos_total_return_pct": float((equity.iloc[-1] / initial_capital - 1.0) * 100.0) if len(equity) else 0.0,
        "oos_median_profit_factor": float(np.median(oos_pfs)) if oos_pfs else 0.0,
        "oos_trades": int(sum(w["oos"]["trades"] for w in windows)),
    }
    return {"windows": windows, "equity": equity, "normalized": curve, "summary": summary}


def format_optimization(table: pd.DataFrame, top: int = 10) -> str:
    if table.empty:
        return "No parameter sets evaluated."
    lines = [f"{'#':>3} {'obj IS':>9} {'obj OOS':>9} {'IS PF':>6} {'OOS PF':>7} {'IS DD%':>7} {'OOS DD%':>8} {'IS n':>5} {'OOS n':>6}  params",
             "    (obj = n/a when the in-sample window has fewer than min_trades trades)"]
    for i, row in table.head(top).iterrows():
        flag = " <- overfit?" if row["overfit"] else ""
        def f(v):
            if v <= -1e8:
                return "n/a"
            return "inf" if not np.isfinite(v) else f"{v:.2f}"
        lines.append(f"{i+1:>3} {f(row['objective_is']):>9} {f(row['objective_oos']):>9} {f(row['is_profit_factor']):>6} "
                     f"{f(row['oos_profit_factor']):>7} {row['is_max_drawdown_pct']:>7.1f} {row['oos_max_drawdown_pct']:>8.1f} "
                     f"{int(row['is_trades']):>5} {int(row['oos_trades']):>6}  {row['params']}{flag}")
    return "\n".join(lines)
