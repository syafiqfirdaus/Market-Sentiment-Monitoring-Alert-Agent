"""Helpers for normalizing single- and multi-asset market data."""

from typing import Optional

import pandas as pd


OHLCV_COLUMNS = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}


def extract_close_prices(data: pd.DataFrame, ticker: Optional[str] = None) -> pd.DataFrame:
    """Return a date-by-asset close-price matrix from common yfinance layouts."""
    if data.empty:
        raise ValueError("Market data is empty")

    if isinstance(data.columns, pd.MultiIndex):
        for price_field in ("Adj Close", "Close"):
            for level in range(data.columns.nlevels):
                if price_field in data.columns.get_level_values(level):
                    prices = data.xs(price_field, axis=1, level=level, drop_level=True)
                    if isinstance(prices, pd.Series):
                        prices = prices.to_frame(ticker or "Asset")
                    prices.columns = [str(column) for column in prices.columns]
                    return prices.astype(float).dropna(how="all")
        raise ValueError("Could not find Close or Adj Close in multi-index market data")

    if "Adj Close" in data.columns or "Close" in data.columns:
        column = "Adj Close" if "Adj Close" in data.columns else "Close"
        return data[[column]].rename(columns={column: ticker or "Asset"}).astype(float)

    # A flat frame with no OHLCV fields is treated as an already-normalized
    # matrix of asset close prices.
    if not set(map(str, data.columns)).intersection(OHLCV_COLUMNS):
        return data.astype(float).dropna(how="all")
    raise ValueError("Could not determine close-price columns")


def extract_single_close(data: pd.DataFrame, ticker: Optional[str] = None) -> pd.Series:
    """Return one close-price series and reject ambiguous multi-asset input."""
    prices = extract_close_prices(data, ticker=ticker)
    if prices.shape[1] != 1:
        raise ValueError("This operation requires exactly one asset")
    return prices.iloc[:, 0].rename(prices.columns[0])
