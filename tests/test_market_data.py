import numpy as np
import pandas as pd
import pytest

from data.market_data import MarketDataError, validate_market_data
from features.indicators import add_indicators, prepare_features


def sample_data(length=100):
    close = np.linspace(20, 40, length)
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + 1,
            "Low": close - 1,
            "Close": close,
            "Volume": np.full(length, 1000),
        },
        index=pd.date_range("2023-01-01", periods=length, freq="B"),
    )


def test_validation_drops_incomplete_rows_and_sorts():
    data = sample_data(3).iloc[::-1].copy()
    data.iloc[0, data.columns.get_loc("Close")] = np.nan
    clean = validate_market_data(data)
    assert clean.index.is_monotonic_increasing
    assert len(clean) == 2


def test_validation_rejects_bad_prices_and_missing_columns():
    bad = sample_data(3)
    bad.iloc[0, bad.columns.get_loc("Low")] = bad.iloc[0]["High"] + 1
    with pytest.raises(MarketDataError):
        validate_market_data(bad)
    with pytest.raises(MarketDataError):
        validate_market_data(pd.DataFrame({"Close": [1]}))


def test_indicators_are_causal_and_preprocessing_removes_warmup():
    data = sample_data(100)
    indicators = add_indicators(data)
    prepared = prepare_features(data)
    assert {"SMA", "EMA", "RSI", "MACD", "daily_return", "volatility", "volume_change"} <= set(indicators.columns)
    changed_future = data.copy()
    changed_future.iloc[-1, changed_future.columns.get_loc("Close")] *= 2
    changed_future.iloc[-1, changed_future.columns.get_loc("High")] *= 2
    changed_indicators = add_indicators(changed_future)
    pd.testing.assert_series_equal(indicators["SMA"].iloc[:-1], changed_indicators["SMA"].iloc[:-1])
    assert prepared.notna().all().all()
