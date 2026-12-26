import numpy as np
import pandas as pd
import pytest

from evaluation.metrics import calculate_metrics


def test_metrics_calculate_returns_drawdown_and_trade_statistics():
    equity = pd.Series([100, 110, 99, 120], index=pd.date_range("2024-01-01", periods=4))
    trades = pd.DataFrame(
        {
            "quantity": [2, 0, 2],
            "trade_pnl": [np.nan, np.nan, 10],
            "transaction_cost": [1, 0, 2],
        }
    )
    metrics = calculate_metrics(equity, 100, trades)
    assert metrics["final_portfolio_value"] == 120
    assert metrics["total_return"] == pytest.approx(0.2)
    assert metrics["maximum_drawdown"] == pytest.approx(-0.1)
    assert metrics["number_of_trades"] == 2
    assert metrics["win_rate"] == 1
    assert metrics["transaction_costs"] == 3


def test_zero_volatility_has_finite_ratios():
    metrics = calculate_metrics([100, 100, 100], 100)
    assert metrics["sharpe_ratio"] == 0
    assert metrics["sortino_ratio"] == 0
    assert metrics["annualised_volatility"] == 0


def test_invalid_equity_is_rejected():
    with pytest.raises(ValueError):
        calculate_metrics([100, 0])


def test_sortino_averages_downside_over_all_periods():
    equity = pd.Series([100.0, 110.0, 99.0, 108.9])
    returns = np.array([0.10, -0.10, 0.10])
    expected = returns.mean() / np.sqrt(np.mean(np.minimum(returns, 0) ** 2)) * np.sqrt(252)
    assert calculate_metrics(equity)["sortino_ratio"] == pytest.approx(expected)
