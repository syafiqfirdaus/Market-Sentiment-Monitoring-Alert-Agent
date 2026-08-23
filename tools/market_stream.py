"""Polling-based near-real-time market-data stream."""

import time
from datetime import datetime, timezone
from typing import Callable, Dict, Iterable, List, Optional, Union

import pandas as pd
import yfinance as yf

from tools.data_utils import extract_close_prices


class MarketDataStreamer:
    """Yield normalized snapshots from an injectable live-data provider."""

    def __init__(
        self,
        tickers: Union[str, List[str]],
        interval: str = "1m",
        provider: Optional[Callable[[], pd.DataFrame]] = None,
    ):
        self.tickers = [tickers] if isinstance(tickers, str) else list(tickers)
        if not self.tickers:
            raise ValueError("At least one ticker is required")
        self.interval = interval
        self.provider = provider or self._download

    def _download(self) -> pd.DataFrame:
        return yf.download(
            self.tickers,
            period="1d",
            interval=self.interval,
            progress=False,
        )

    def snapshot(self) -> Dict:
        prices = extract_close_prices(
            self.provider(), ticker=self.tickers[0] if len(self.tickers) == 1 else None
        )
        if prices.empty:
            raise ValueError("Live-data provider returned no prices")
        ticker_data = {}
        for ticker in prices.columns:
            series = prices[ticker].dropna()
            if series.empty:
                continue
            price = float(series.iloc[-1])
            previous = float(series.iloc[-2]) if len(series) > 1 else price
            ticker_data[str(ticker)] = {
                "price": price,
                "previous_price": previous,
                "change_pct": price / previous - 1 if previous else 0.0,
            }
        if not ticker_data:
            raise ValueError("Live-data provider returned no usable prices")
        timestamp = prices.index[-1]
        if not isinstance(timestamp, pd.Timestamp):
            timestamp = pd.Timestamp(datetime.now(timezone.utc))
        return {"timestamp": timestamp, "tickers": ticker_data}

    def stream(
        self,
        poll_seconds: float = 60.0,
        max_updates: Optional[int] = None,
    ) -> Iterable[Dict]:
        """Yield snapshots until max_updates is reached or the caller stops iteration."""
        if poll_seconds < 0:
            raise ValueError("poll_seconds cannot be negative")
        update = 0
        while max_updates is None or update < max_updates:
            yield self.snapshot()
            update += 1
            if (max_updates is None or update < max_updates) and poll_seconds:
                time.sleep(poll_seconds)
