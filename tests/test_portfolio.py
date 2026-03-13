import csv
import sys
import os
import tempfile
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from portfolio import (
    load_returns,
    portfolio_returns,
    variance,
    sharpe_ratio,
    max_drawdown,
    validate_weights
)


def test_returns_calculation():

    weights=[0.5,0.5]

    returns=[
        [0.02,0.04],
        [0.01,-0.01]
    ]

    result=portfolio_returns(weights,returns)

    assert result==[0.03,0.0]


def test_variance_zero():

    xs=[0,0,0]

    assert variance(xs)==0


def test_sharpe_positive():

    returns=[0.01,0.02,0.015]

    assert sharpe_ratio(returns)>0


def test_invalid_weights():

    with pytest.raises(ValueError):
        validate_weights([0.7,0.7])


def test_drawdown():

    returns=[0.1,-0.2,0.05]

    dd=max_drawdown(returns)

    assert dd<0


def test_zero_returns():

    returns = [0,0,0,0]

    assert variance(returns) == 0
    assert max_drawdown(returns) == 0
    assert sharpe_ratio(returns) == 0


def test_missing_data_in_csv():

    data = [
        ["date", "asset_1", "asset_2"],
        ["2024-01-01", "0.01", "0.02"],
        ["2024-01-02", "", "0.03"],  # Missing value
    ]

    with tempfile.NamedTemporaryFile(mode="w", delete=False, newline="") as f:
        writer = csv.writer(f)
        writer.writerows(data)
        file_path = f.name

    with pytest.raises(ValueError):
        load_returns(file_path)