"""Technical indicators computed only from current and prior observations."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.market_data import validate_market_data

FEATURE_COLUMNS = [
    "daily_return",
    "momentum",
    "sma_distance",
    "ema_distance",
    "rsi",
    "macd",
    "macd_signal",
    "volatility",
    "volume_change",
]


def add_indicators(
    data: pd.DataFrame,
    sma_window: int = 20,
    ema_span: int = 20,
    rsi_window: int = 14,
    volatility_window: int = 20,
    momentum_window: int = 20,
) -> pd.DataFrame:
    """Append SMA, EMA, RSI, MACD, returns, volatility, and volume features."""
    frame = validate_market_data(data)
    if min(sma_window, ema_span, rsi_window, volatility_window, momentum_window) < 2:
        raise ValueError("Indicator windows must be at least 2.")
    close, volume = frame["Close"], frame["Volume"]
    frame["SMA"] = close.rolling(sma_window, min_periods=sma_window).mean()
    frame["EMA"] = close.ewm(span=ema_span, adjust=False, min_periods=ema_span).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / rsi_window, adjust=False, min_periods=rsi_window).mean()
    loss = -delta.clip(upper=0).ewm(alpha=1 / rsi_window, adjust=False, min_periods=rsi_window).mean()
    relative_strength = gain / loss.replace(0, np.nan)
    frame["RSI"] = 100 - (100 / (1 + relative_strength))
    frame.loc[(loss == 0) & (gain > 0), "RSI"] = 100.0
    frame.loc[(loss == 0) & (gain == 0), "RSI"] = 50.0
    ema_fast = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema_slow = close.ewm(span=26, adjust=False, min_periods=26).mean()
    frame["MACD"] = ema_fast - ema_slow
    frame["MACD_signal"] = frame["MACD"].ewm(
        span=9, adjust=False, min_periods=9
    ).mean()
    frame["daily_return"] = close.pct_change()
    # A trailing return, so its value does not depend on where the data slice starts.
    frame["momentum"] = close / close.shift(momentum_window) - 1
    frame["sma_distance"] = frame["SMA"] / close - 1
    frame["ema_distance"] = frame["EMA"] / close - 1
    frame["rsi"] = frame["RSI"] / 100
    frame["macd"] = frame["MACD"] / close
    frame["macd_signal"] = frame["MACD_signal"] / close
    frame["volatility"] = frame["daily_return"].rolling(
        volatility_window, min_periods=volatility_window
    ).std()
    frame["volume_change"] = volume.pct_change().replace([np.inf, -np.inf], np.nan)
    return frame


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """Apply the shared feature pipeline and remove indicator warm-up rows."""
    frame = add_indicators(data)
    frame[FEATURE_COLUMNS] = frame[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    return frame.dropna(subset=FEATURE_COLUMNS).copy()
