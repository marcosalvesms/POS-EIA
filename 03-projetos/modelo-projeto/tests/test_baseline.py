import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baseline import normalize


def test_normalize():
    assert normalize(5, 0, 10) == 0.5


def test_invalid_range():
    with pytest.raises(ValueError):
        normalize(5, 10, 10)
