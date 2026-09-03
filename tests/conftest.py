import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stockbot.data import synthetic_ohlcv  # noqa: E402


@pytest.fixture(scope="session")
def bars():
    return synthetic_ohlcv(n=1200, seed=11)


@pytest.fixture(scope="session")
def short_bars():
    return synthetic_ohlcv(n=400, seed=5)
