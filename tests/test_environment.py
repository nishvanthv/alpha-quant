import numpy as np
import pandas as pd
import pytest

from environment.trading_env import BUY, HOLD, SELL, TradingEnv


def market_data(length=100):
    close = np.linspace(50, 80, length)
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + 1,
            "Low": close - 1,
            "Close": close,
            "Volume": np.full(length, 10_000),
        },
        index=pd.date_range("2020-01-01", periods=length, freq="B"),
    )


def test_reset_observation_and_account():
    env = TradingEnv(market_data())
    observation, info = env.reset(seed=7)
    assert observation.shape == env.observation_space.shape
    assert env.observation_space.contains(observation)
    assert info["cash"] == 100_000
    assert env.holdings == 0


def test_buy_never_spends_more_than_cash_and_respects_position_cap():
    env = TradingEnv(market_data(), initial_capital=1_000, transaction_cost=0.01, slippage=0.01, max_position=0.5)
    env.reset()
    _, _, _, _, info = env.step(BUY)
    assert info["quantity"] > 0
    assert env.cash >= 0
    assert env.holdings * info["price"] <= 500
    assert info["transaction_cost"] > 0


def test_unaffordable_buy_and_sell_when_empty_are_safe():
    env = TradingEnv(market_data(), initial_capital=10)
    env.reset()
    _, _, _, _, buy = env.step(BUY)
    assert buy["quantity"] == 0
    assert buy["cash"] == 10
    empty = TradingEnv(market_data())
    empty.reset()
    _, _, _, _, sell = empty.step(SELL)
    assert sell["quantity"] == 0
    assert sell["cash"] == 100_000


def test_sell_closes_position_and_accounts_for_costs():
    env = TradingEnv(market_data(), transaction_cost=0.01, slippage=0.01)
    env.reset()
    env.step(BUY)
    _, _, _, _, info = env.step(SELL)
    assert info["quantity"] > 0
    assert info["holdings"] == 0
    assert info["transaction_cost"] > 0
    assert env.cash < 100_000 + info["quantity"] * info["price"]


def test_reward_is_log_portfolio_return_and_episode_terminates():
    env = TradingEnv(market_data(70), transaction_cost=0, slippage=0)
    observation, _ = env.reset()
    _, reward, terminated, truncated, info = env.step(HOLD)
    assert reward == pytest.approx(np.log(info["portfolio_value"] / 100_000))
    assert not terminated
    assert not truncated
    while not terminated:
        _, _, terminated, _, _ = env.step(HOLD)
    with pytest.raises(RuntimeError):
        env.step(HOLD)


def gapped_data(length=100, gap=1.05):
    """Every day opens 5% above the previous close, so open and close differ."""
    data = market_data(length)
    data["Open"] = data["Close"].shift(1).fillna(data["Close"].iloc[0]) * gap
    data["High"] = data[["Open", "Close"]].max(axis=1) + 1
    data["Low"] = data[["Open", "Close"]].min(axis=1) - 1
    return data


def test_orders_fill_at_next_open():
    env = TradingEnv(gapped_data(), transaction_cost=0, slippage=0)
    env.reset()
    for action in (BUY, SELL):
        expected = env.data["Open"].iloc[env.index + 1]
        expected_date = env.data.index[env.index + 1]
        _, _, _, _, info = env.step(action)
        assert info["quantity"] > 0
        assert info["fill_price"] == pytest.approx(expected)
        assert info["fill_timestamp"] == expected_date


def test_gap_up_never_overspends_cash():
    env = TradingEnv(gapped_data(gap=1.20), initial_capital=1_000)
    env.reset()
    _, _, _, _, info = env.step(BUY)
    assert info["quantity"] > 0
    assert env.cash >= 0


def test_trade_start_uses_earlier_rows_only_for_warm_up():
    data = market_data(100)
    start = data.index[60]
    env = TradingEnv(data, trade_start=start)
    assert env.data.index[0] == start
    assert len(env.data) == 40


def test_features_do_not_depend_on_where_the_data_starts():
    data = market_data(400)
    data["Close"] = data["Close"] + np.sin(np.arange(400)) * 2
    data["High"], data["Low"] = data["Close"] + 5, data["Close"] - 5
    data["Open"] = data["Close"]
    full, late = TradingEnv(data), TradingEnv(data.iloc[40:])
    assert late.data["momentum"].iloc[-1] == pytest.approx(full.data["momentum"].iloc[-1])


def test_features_are_unchanged_when_future_rows_are_removed():
    data = market_data(200)
    cut = TradingEnv(data.iloc[:150]).data
    full = TradingEnv(data).data.loc[cut.index]
    pd.testing.assert_frame_equal(cut, full)
