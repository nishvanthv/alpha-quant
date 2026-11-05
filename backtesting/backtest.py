"""PPO and benchmark backtests with explicit trade and equity records."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from agents.predict import load_model
from environment.trading_env import BUY, HOLD, SELL, TradingEnv
from evaluation.metrics import calculate_metrics
from features.indicators import prepare_features


def _record_equity_curve(history: pd.DataFrame, initial_capital: float) -> pd.Series:
    if history.empty:
        return pd.Series([initial_capital], dtype=float)
    first_timestamp = pd.Timestamp(history["timestamp"].iloc[0]) - pd.Timedelta(microseconds=1)
    initial = pd.Series([initial_capital], index=[first_timestamp])
    traded = history.set_index("timestamp")["portfolio_value"]
    return pd.concat([initial, traded]).groupby(level=0).last()


def run_agent_backtest(
    model,
    data: pd.DataFrame,
    initial_capital: float = 100_000.0,
    transaction_cost: float = 0.001,
    slippage: float = 0.0005,
    max_position: float = 1.0,
    risk_penalty: float = 0.0,
) -> dict:
    """Run a pre-trained model once over unseen chronological test data."""
    env = TradingEnv(
        data,
        initial_capital=initial_capital,
        transaction_cost=transaction_cost,
        slippage=slippage,
        max_position=max_position,
        risk_penalty=risk_penalty,
    )
    observation, _ = env.reset()
    history: list[dict] = []
    terminated = False
    while not terminated:
        prediction, _ = model.predict(observation, deterministic=True)
        observation, _, terminated, _, info = env.step(int(np.asarray(prediction).item()))
        history.append(info)
    trades = pd.DataFrame(history)
    equity = _record_equity_curve(trades, initial_capital)
    return {
        "trade_history": trades,
        "equity_curve": equity,
        "metrics": calculate_metrics(equity, initial_capital, trades),
    }


def run_strategy_backtest(
    data: pd.DataFrame,
    strategy: str,
    initial_capital: float = 100_000.0,
    transaction_cost: float = 0.001,
    slippage: float = 0.0005,
    max_position: float = 1.0,
) -> dict:
    """Simulate buy-and-hold or a causal SMA crossover with shared execution rules."""
    frame = prepare_features(data)
    env = TradingEnv(
        data,
        initial_capital=initial_capital,
        transaction_cost=transaction_cost,
        slippage=slippage,
        max_position=max_position,
    )
    observation, _ = env.reset()
    history: list[dict] = []
    terminated = False
    while not terminated:
        if strategy == "buy_and_hold":
            action = BUY if env.index == 0 else HOLD
        elif strategy == "sma_crossover":
            row = frame.loc[env.data.index[env.index]]
            action = BUY if row["EMA"] > row["SMA"] else SELL
        else:
            raise ValueError(f"Unsupported strategy: {strategy}")
        observation, _, terminated, _, info = env.step(action)
        history.append(info)
    trades = pd.DataFrame(history)
    equity = _record_equity_curve(trades, initial_capital)
    return {
        "trade_history": trades,
        "equity_curve": equity,
        "metrics": calculate_metrics(equity, initial_capital, trades),
    }


def backtest_saved_model(
    model_path: str | Path,
    data: pd.DataFrame,
    output_dir: str | Path = "reports",
    **kwargs,
) -> dict:
    """Load a saved model, execute a backtest, and export CSV/JSON artifacts."""
    model = load_model(model_path)
    result = run_agent_backtest(model, data, **kwargs)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    result["trade_history"].to_csv(output / "trade_history.csv", index=False)
    with (output / "performance_summary.json").open("w", encoding="utf-8") as file:
        json.dump(result["metrics"], file, indent=2)
    return result
