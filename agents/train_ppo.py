"""Chronological data splitting and reproducible PPO training."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from environment.trading_env import TradingEnv


def chronological_split(
    data: pd.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Split fractions must be between 0 and 1.")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Training and validation fractions must sum to less than 1.")
    train_end = int(len(data) * train_fraction)
    validation_end = int(len(data) * (train_fraction + validation_fraction))
    if train_end < 2 or validation_end <= train_end or validation_end >= len(data):
        raise ValueError("Not enough rows to create non-empty chronological splits.")
    return data.iloc[:train_end].copy(), data.iloc[train_end:validation_end].copy(), data.iloc[validation_end:].copy()


def train_ppo(
    training_data: pd.DataFrame,
    total_timesteps: int = 10_000,
    initial_capital: float = 100_000.0,
    transaction_cost: float = 0.001,
    slippage: float = 0.0005,
    max_position: float = 1.0,
    risk_penalty: float = 0.0,
    seed: int = 42,
    output_dir: str | Path = "models",
    learning_rate: float = 3e-4,
) -> dict:
    """Train PPO on the supplied training period and persist model/reward history."""
    if total_timesteps < 1:
        raise ValueError("total_timesteps must be at least 1.")
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.vec_env import DummyVecEnv
    except ImportError as exc:
        raise RuntimeError(
            "Stable-Baselines3 is required for training. Run "
            "`python -m pip install -r requirements.txt`."
        ) from exc

    class RewardHistoryCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.episode_rewards: list[float] = []
            self.step_rewards: list[float] = []

        def _on_step(self) -> bool:
            for reward in np.asarray(self.locals.get("rewards", [])).reshape(-1):
                self.step_rewards.append(float(reward))
            for info in self.locals.get("infos", []):
                episode = info.get("episode")
                if episode:
                    self.episode_rewards.append(float(episode["r"]))
            return True

    def make_env() -> Monitor:
        return Monitor(
            TradingEnv(
                training_data,
                initial_capital=initial_capital,
                transaction_cost=transaction_cost,
                slippage=slippage,
                max_position=max_position,
                risk_penalty=risk_penalty,
            )
        )

    np.random.seed(seed)
    vector_env = DummyVecEnv([make_env])
    model = PPO(
        "MlpPolicy",
        vector_env,
        learning_rate=learning_rate,
        seed=seed,
        verbose=0,
        n_steps=128,
        batch_size=64,
        device="cpu",
    )
    callback = RewardHistoryCallback()
    try:
        model.learn(total_timesteps=total_timesteps, callback=callback)
    finally:
        vector_env.close()
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = target_dir / f"ppo_{stamp}"
    model.save(str(model_path))
    reward_path = target_dir / f"reward_history_{stamp}.csv"
    pd.DataFrame(
        {
            "timestep": np.arange(1, len(callback.step_rewards) + 1),
            "step_reward": callback.step_rewards,
            "cumulative_reward": np.cumsum(callback.step_rewards),
        }
    ).to_csv(reward_path, index=False)
    return {
        "model_path": str(model_path) + ".zip",
        "reward_path": str(reward_path),
        "reward_history": callback.step_rewards,
        "episode_rewards": callback.episode_rewards,
        "timesteps": total_timesteps,
        "seed": seed,
    }
