import numpy as np

from stockbot.trendlines import find_extrema, find_trendlines


def test_find_extrema_support_and_resistance():
    values = np.array([5, 4, 3, 4, 5, 6, 7, 6, 5, 4, 3, 4, 5], dtype=float)
    assert find_extrema(values, 2, "support") == [2, 10]
    assert 6 in find_extrema(values, 2, "resistance")


def test_support_line_through_rising_lows():
    # zig-zag whose lows sit exactly on the line y = 100 + 0.5 * x at x = 0, 10, 20, 30, 40
    n = 50
    x = np.arange(n)
    line = 100 + 0.5 * x
    low = line + 6.0 * np.abs(np.sin(np.pi * x / 10.0))     # zero (touch) every 10 bars
    high = low + 2.0
    close = low + 1.0
    lines, extrema = find_trendlines(high, low, close, "support", extrema_window=4, touch_requirement=3,
                                     touch_tolerance_factor=0.5, ma_duration=5)
    assert extrema[:5] == [0, 10, 20, 30, 40]
    assert lines, "expected at least one support line"
    best = max(lines, key=lambda t: t.touches)
    assert best.touches >= 4
    assert abs(best.slope - 0.5) < 0.05
    assert abs(best.value_at(45) - (100 + 0.5 * 45)) < 1.0


def test_resistance_line_rejects_breakouts():
    n = 60
    x = np.arange(n)
    high = 100 - 0.2 * x + 5.0 * np.abs(np.sin(np.pi * x / 10.0))
    high[35] = 130.0  # a huge spike above the line breaks it
    low = high - 2.0
    close = high - 1.0
    lines, _ = find_trendlines(high, low, close, "resistance", extrema_window=4, touch_requirement=3,
                               touch_tolerance_factor=0.3, ma_duration=5, breakout_tolerance_factor=0.0)
    for ln in lines:
        assert not (ln.start < 35 < ln.end and ln.value_at(35) < 130.0 - 1e-6), "line must not span a breakout"
