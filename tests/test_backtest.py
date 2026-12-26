import numpy as np
import pandas as pd

from backtesting.backtest import run_agent_backtest, run_strategy_backtest
from agents.train_ppo import chronological_split


def market_data(length=120):
    close = 80 + np.sin(np.arange(length) / 5) * 5 + np.arange(length) * 0.1
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + 1,
            "Low": close - 1,
            "Close": close,
            "Volume": 10_000 + np.arange(length),
        },
        index=pd.date_range("2021-01-01", periods=length, freq="B"),
    )


class HoldModel:
    def predict(self, observation, deterministic=True):
        return 0, None


def test_agent_backtest_records_hold_actions_and_initial_equity():
    result = run_agent_backtest(HoldModel(), market_data())
    assert len(result["trade_history"]) > 0
    assert set(result["trade_history"]["action"]) == {"hold"}
    assert result["equity_curve"].iloc[0] == 100_000
    assert result["metrics"]["number_of_trades"] == 0


def test_buy_and_hold_strategy_executes_once():
    result = run_strategy_backtest(market_data(), "buy_and_hold")
    assert result["trade_history"]["quantity"].gt(0).sum() == 1
    assert result["trade_history"].iloc[0]["action"] == "buy"
    assert result["metrics"]["initial_capital"] == 100_000


def test_chronological_splits_do_not_overlap():
    data = market_data(200)
    train, validation, test = chronological_split(data)
    assert train.index.max() < validation.index.min()
    assert validation.index.max() < test.index.min()
    assert len(train) + len(validation) + len(test) == len(data)


def test_equity_is_dated_at_the_close_that_values_it():
    data = market_data()
    data["Close"] = np.linspace(50, 80, len(data))
    data["High"], data["Low"], data["Open"] = data["Close"] + 1, data["Close"] - 1, data["Close"]
    result = run_strategy_backtest(data, "buy_and_hold", transaction_cost=0, slippage=0)
    curve = result["equity_curve"]
    last = result["trade_history"].iloc[-1]
    assert curve.index[-1] == data.index[-1]
    assert curve.iloc[-1] == last["cash"] + last["holdings"] * data["Close"].iloc[-1]
    assert curve.index.is_unique
