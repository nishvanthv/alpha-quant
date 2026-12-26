"""A single-asset, long-only Gymnasium trading simulator."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from features.indicators import FEATURE_COLUMNS, prepare_features

HOLD, BUY, SELL = 0, 1, 2
ACTION_NAMES = {HOLD: "hold", BUY: "buy", SELL: "sell"}


class TradingEnv(gym.Env):
    """Trade one asset: decide on day t's close, fill at day t+1's open.

    ``trade_start`` keeps earlier rows for indicator warm-up only, so a test
    period can use every one of its own days without trading before it begins.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        data: pd.DataFrame,
        initial_capital: float = 100_000.0,
        transaction_cost: float = 0.001,
        slippage: float = 0.0005,
        max_position: float = 1.0,
        risk_penalty: float = 0.0,
        trade_start: str | pd.Timestamp | None = None,
    ) -> None:
        super().__init__()
        if initial_capital <= 0:
            raise ValueError("initial_capital must be positive.")
        if not 0 <= transaction_cost < 1:
            raise ValueError("transaction_cost must be in [0, 1).")
        if not 0 <= slippage < 1:
            raise ValueError("slippage must be in [0, 1).")
        if not 0 < max_position <= 1:
            raise ValueError("max_position must be in (0, 1].")
        if risk_penalty < 0:
            raise ValueError("risk_penalty cannot be negative.")
        self.data = prepare_features(data)
        if trade_start is not None:
            self.data = self.data.loc[self.data.index >= pd.Timestamp(trade_start)].copy()
        if len(self.data) < 2:
            raise ValueError("At least two rows are required after indicator warm-up.")
        # Plain arrays: step() runs millions of times in training and .iloc is slow.
        self._open = self.data["Open"].to_numpy(dtype=np.float64)
        self._close = self.data["Close"].to_numpy(dtype=np.float64)
        features = self.data[FEATURE_COLUMNS].copy()
        features["volume_change"] = features["volume_change"].clip(-5, 5)
        self._features = features.to_numpy(dtype=np.float64)
        self.initial_capital = float(initial_capital)
        self.transaction_cost = float(transaction_cost)
        self.slippage = float(slippage)
        self.max_position = float(max_position)
        self.risk_penalty = float(risk_penalty)
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(14,), dtype=np.float32
        )
        self._reset_account()

    def _reset_account(self) -> None:
        self.index = 0
        self.cash = self.initial_capital
        self.holdings = 0
        self.portfolio_value = self.initial_capital
        self.average_cost = 0.0
        self.total_transaction_costs = 0.0

    def _observation(self) -> np.ndarray:
        price = float(self._close[self.index])
        equity = max(self.cash + self.holdings * price, 1e-8)
        market = self._features[self.index]
        account = np.array(
            [
                self.cash / self.initial_capital,
                self.holdings * price / self.initial_capital,
                equity / self.initial_capital,
                self.cash / equity,
                self.holdings * price / equity,
            ],
            dtype=np.float64,
        )
        return np.nan_to_num(
            np.concatenate([market, account]), nan=0.0, posinf=0.0, neginf=0.0
        ).astype(np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self._reset_account()
        return self._observation(), {
            "timestamp": self.data.index[self.index],
            "portfolio_value": self.initial_capital,
            "cash": self.cash,
            "holdings": self.holdings,
        }

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        if self.index >= len(self.data) - 1:
            raise RuntimeError("Episode has ended; call reset() before stepping again.")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action!r}; expected 0 (hold), 1 (buy), or 2 (sell).")

        price = float(self._close[self.index])
        next_open = float(self._open[self.index + 1])
        equity_before = self.cash + self.holdings * price
        transaction_cost = 0.0
        quantity = 0
        trade_pnl = None
        reason = "hold"
        fill_price = price

        if action == BUY:
            fill_price = next_open * (1 + self.slippage)
            # Size on what is known at the close; `affordable` handles an overnight gap up.
            target_shares = int(self.max_position * equity_before / price)
            desired = max(0, target_shares - self.holdings)
            affordable = int(
                self.cash / (fill_price * (1 + self.transaction_cost))
            )
            quantity = min(desired, affordable)
            if quantity:
                notional = quantity * fill_price
                transaction_cost = notional * self.transaction_cost
                old_cost = self.holdings * self.average_cost
                self.cash -= notional + transaction_cost
                self.holdings += quantity
                self.average_cost = (old_cost + notional + transaction_cost) / self.holdings
                reason = "executed"
            else:
                reason = "no affordable shares or position capacity"
        elif action == SELL:
            if self.holdings:
                quantity = self.holdings
                fill_price = next_open * (1 - self.slippage)
                notional = quantity * fill_price
                transaction_cost = notional * self.transaction_cost
                trade_pnl = quantity * fill_price - transaction_cost - quantity * self.average_cost
                self.cash += notional - transaction_cost
                self.holdings = 0
                self.average_cost = 0.0
                reason = "executed"
            else:
                reason = "no shares to sell"

        self.total_transaction_costs += transaction_cost
        decision_index = self.index
        self.index += 1
        next_price = float(self._close[self.index])
        previous_value = max(equity_before, 1e-8)
        self.portfolio_value = self.cash + self.holdings * next_price
        daily_return = self.portfolio_value / previous_value - 1
        reward = float(np.log(max(self.portfolio_value, 1e-8) / previous_value))
        reward -= self.risk_penalty * max(0.0, -daily_return) ** 2
        terminated = self.index == len(self.data) - 1
        info = {
            "timestamp": self.data.index[decision_index],
            "fill_timestamp": self.data.index[self.index] if quantity else None,
            "valuation_timestamp": self.data.index[self.index],
            "action": ACTION_NAMES[int(action)],
            "price": price,
            "fill_price": fill_price if quantity else None,
            "quantity": quantity,
            "cash": self.cash,
            "holdings": self.holdings,
            "portfolio_value": self.portfolio_value,
            "transaction_cost": transaction_cost,
            "total_transaction_costs": self.total_transaction_costs,
            "trade_pnl": trade_pnl,
            "reason": reason,
        }
        return self._observation(), reward, terminated, False, info

    def render(self) -> None:
        print(
            f"date={self.data.index[self.index]} cash=${self.cash:,.2f} "
            f"shares={self.holdings} portfolio=${self.portfolio_value:,.2f}"
        )
