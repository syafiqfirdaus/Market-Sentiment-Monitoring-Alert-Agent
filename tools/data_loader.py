"""
Data Loader Tool for Market Data Retrieval
"""
import pandas as pd
import yfinance as yf
from typing import List, Optional, Union
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


class DataLoader:
    """Tool for downloading and cleaning market data from Yahoo Finance"""
    
    def __init__(self):
        self.cache = {}
    
    def download_data(
        self,
        tickers: Union[str, List[str]],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        period: str = "1y",
        interval: str = "1d"
    ) -> pd.DataFrame:
        """
        Download market data from Yahoo Finance
        
        Args:
            tickers: Single ticker or list of tickers (e.g., 'SPY' or ['SPY', 'QQQ'])
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            period: Period to download if dates not specified (1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max)
            interval: Data interval (1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 1d, 5d, 1wk, 1mo, 3mo)
        
        Returns:
            DataFrame with OHLCV data
        """
        if isinstance(tickers, str):
            tickers = [tickers]
        
        cache_key = f"{'-'.join(tickers)}_{start_date}_{end_date}_{period}_{interval}"
        
        if cache_key in self.cache:
            logger.info(f"Retrieved data from cache for {tickers}")
            return self.cache[cache_key]
        
        try:
            logger.info(f"Downloading data for {tickers}")
            
            if start_date and end_date:
                data = yf.download(
                    tickers,
                    start=start_date,
                    end=end_date,
                    interval=interval,
                    progress=False
                )
            else:
                data = yf.download(
                    tickers,
                    period=period,
                    interval=interval,
                    progress=False
                )
            
            if data.empty:
                raise ValueError(f"No data retrieved for {tickers}")
            
            # Clean the data
            data = self._clean_data(data)
            
            # Cache the result
            self.cache[cache_key] = data
            
            logger.info(f"Successfully downloaded {len(data)} rows for {tickers}")
            return data
            
        except Exception as e:
            logger.error(f"Error downloading data: {str(e)}")
            raise
    
    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and standardize the downloaded data
        
        Args:
            df: Raw DataFrame from yfinance
        
        Returns:
            Cleaned DataFrame
        """
        # Remove any rows with all NaN values
        df = df.dropna(how='all')
        
        # Forward fill missing values (common for holidays/weekends)
        df = df.ffill()
        
        # Remove any remaining NaN values at the start
        df = df.dropna()
        
        # Ensure index is datetime
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        
        # Sort by date
        df = df.sort_index()
        
        return df
    
    def get_ticker_info(self, ticker: str) -> dict:
        """
        Get ticker information and metadata
        
        Args:
            ticker: Stock/ETF ticker symbol
        
        Returns:
            Dictionary with ticker information
        """
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            
            return {
                'symbol': ticker,
                'name': info.get('longName', ticker),
                'sector': info.get('sector', 'N/A'),
                'industry': info.get('industry', 'N/A'),
                'market_cap': info.get('marketCap', None),
                'description': info.get('longBusinessSummary', 'N/A')
            }
        except Exception as e:
            logger.error(f"Error getting info for {ticker}: {str(e)}")
            return {'symbol': ticker, 'error': str(e)}
    
    def clear_cache(self):
        """Clear the data cache"""
        self.cache = {}
        logger.info("Cache cleared")
