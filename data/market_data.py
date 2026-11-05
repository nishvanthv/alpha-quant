"""Validated, cached access to adjusted historical market data."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "SPY"]
OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
_TICKER_PATTERN = re.compile(r"^[A-Z][A-Z0-9.^=-]{0,14}$")


class MarketDataError(ValueError):
    """Raised when market data cannot be retrieved or validated."""


def validate_ticker(ticker: str) -> str:
    symbol = ticker.strip().upper()
    if not _TICKER_PATTERN.fullmatch(symbol):
        raise MarketDataError(f"Invalid ticker symbol: {ticker!r}")
    return symbol


def validate_market_data(data: pd.DataFrame) -> pd.DataFrame:
    """Return a clean OHLCV frame or raise an informative validation error."""
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise MarketDataError("No market data was returned.")
    frame = data.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        raise MarketDataError("Expected one ticker of OHLCV data, not multiple tickers.")
    missing = [column for column in OHLCV_COLUMNS if column not in frame.columns]
    if missing:
        raise MarketDataError(f"Market data is missing columns: {', '.join(missing)}")
    frame = frame.loc[:, OHLCV_COLUMNS]
    frame.index = pd.to_datetime(frame.index, errors="coerce")
    frame = frame.loc[~frame.index.isna()].sort_index()
    frame = frame.loc[~frame.index.duplicated(keep="last")]
    for column in OHLCV_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=OHLCV_COLUMNS)
    if frame.empty:
        raise MarketDataError("No complete OHLCV rows remain after removing missing values.")
    if (frame[["Open", "High", "Low", "Close"]] <= 0).any().any():
        raise MarketDataError("Prices must be positive.")
    if (frame["Volume"] < 0).any():
        raise MarketDataError("Volume cannot be negative.")
    if (frame["High"] < frame[["Open", "Low", "Close"]].max(axis=1)).any():
        raise MarketDataError("High prices must be at least as large as open, low, and close.")
    if (frame["Low"] > frame[["Open", "High", "Close"]].min(axis=1)).any():
        raise MarketDataError("Low prices must be no greater than open, high, and close.")
    return frame.astype(float)


def download_market_data(
    ticker: str,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    cache_dir: str | Path = "data/cache",
    use_cache: bool = True,
) -> pd.DataFrame:
    """Download one ticker's adjusted daily OHLCV data, using a validated CSV cache."""
    symbol = validate_ticker(ticker)
    start_date, end_date = pd.Timestamp(start), pd.Timestamp(end)
    if start_date >= end_date:
        raise MarketDataError("Start date must be earlier than end date.")
    cache_path = Path(cache_dir) / f"{symbol}_{start_date:%Y%m%d}_{end_date:%Y%m%d}.csv"
    if use_cache and cache_path.exists():
        try:
            cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            return validate_market_data(cached)
        except (OSError, ValueError, pd.errors.ParserError):
            cache_path.unlink(missing_ok=True)

    try:
        import yfinance as yf
    except ImportError as exc:
        raise MarketDataError(
            "yfinance is not installed. Install project dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from exc

    try:
        downloaded = yf.download(
            symbol,
            start=start_date.date().isoformat(),
            end=end_date.date().isoformat(),
            auto_adjust=True,
            progress=False,
            threads=False,
            group_by="column",
        )
    except Exception as exc:
        raise MarketDataError(f"Could not download {symbol} from Yahoo Finance: {exc}") from exc
    if isinstance(downloaded.columns, pd.MultiIndex):
        if symbol in downloaded.columns.get_level_values(-1):
            downloaded = downloaded.xs(symbol, axis=1, level=-1)
        elif symbol in downloaded.columns.get_level_values(0):
            downloaded = downloaded.xs(symbol, axis=1, level=0)
        else:
            raise MarketDataError(f"Yahoo Finance returned no data for {symbol}.")
    try:
        clean = validate_market_data(downloaded)
    except MarketDataError as exc:
        raise MarketDataError(
            f"No valid historical data was available for {symbol} "
            f"from {start_date.date()} through {end_date.date()}: {exc}"
        ) from exc
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(cache_path, index_label="Date")
    return clean


def load_market_data(
    tickers: list[str],
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    cache_dir: str | Path = "data/cache",
) -> dict[str, pd.DataFrame]:
    """Download a set of tickers; failures are explicit and identify the symbol."""
    if not tickers:
        raise MarketDataError("Select at least one ticker.")
    result: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        symbol = validate_ticker(ticker)
        result[symbol] = download_market_data(symbol, start, end, cache_dir=cache_dir)
    return result
