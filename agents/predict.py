"""Load a saved PPO policy and predict actions."""

from __future__ import annotations

from pathlib import Path


def load_model(model_path: str | Path):
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Saved model was not found: {path}")
    try:
        from stable_baselines3 import PPO
    except ImportError as exc:
        raise RuntimeError(
            "Stable-Baselines3 is required to load models. "
            "Run `python -m pip install -r requirements.txt`."
        ) from exc
    try:
        return PPO.load(str(path), device="cpu")
    except Exception as exc:
        raise RuntimeError(f"Could not load PPO model at {path}: {exc}") from exc
