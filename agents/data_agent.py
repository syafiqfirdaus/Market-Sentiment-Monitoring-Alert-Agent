"""
Data Retrieval Agent
Downloads price data from Yahoo Finance and returns cleaned DataFrames
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.data_loader import DataLoader
import pandas as pd
from typing import List, Optional, Union, Dict
import logging

logger = logging.getLogger(__name__)


class DataAgent:
    """
    Agent responsible for retrieving and cleaning market data
    """
    
    def __init__(self):
        self.data_loader = DataLoader()
        self.name = "Data Retrieval Agent"
        logger.info(f"{self.name} initialized")
    
    def execute(
        self,
        tickers: Union[str, List[str]],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        period: str = "1y",
        interval: str = "1d",
        **kwargs
    ) -> Dict:
        """
        Execute data retrieval task
        
        Args:
            tickers: Single ticker or list of tickers
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            period: Period to download if dates not specified
            interval: Data interval
        
        Returns:
            Dictionary with status, data, and metadata
        """
        logger.info(f"{self.name} executing for tickers: {tickers}")
        
        try:
            # Download data
            data = self.data_loader.download_data(
                tickers=tickers,
                start_date=start_date,
                end_date=end_date,
                period=period,
                interval=interval
            )
            
            # Get ticker info if single ticker
            ticker_info = None
            if isinstance(tickers, str):
                ticker_info = self.data_loader.get_ticker_info(tickers)
            elif len(tickers) == 1:
                ticker_info = self.data_loader.get_ticker_info(tickers[0])
            
            # Prepare metadata
            metadata = {
                'tickers': tickers if isinstance(tickers, list) else [tickers],
                'start_date': data.index[0].strftime('%Y-%m-%d'),
                'end_date': data.index[-1].strftime('%Y-%m-%d'),
                'num_rows': len(data),
                'interval': interval,
                'ticker_info': ticker_info
            }
            
            logger.info(f"{self.name} successfully retrieved {len(data)} rows")
            
            return {
                'status': 'success',
                'agent': self.name,
                'data': data,
                'metadata': metadata,
                'message': f"Successfully retrieved data for {metadata['tickers']}"
            }
            
        except Exception as e:
            logger.error(f"{self.name} failed: {str(e)}")
            return {
                'status': 'error',
                'agent': self.name,
                'data': None,
                'metadata': None,
                'message': f"Error retrieving data: {str(e)}"
            }
    
    def get_info(self, ticker: str) -> Dict:
        """
        Get ticker information
        
        Args:
            ticker: Stock/ETF ticker symbol
        
        Returns:
            Dictionary with ticker information
        """
        try:
            info = self.data_loader.get_ticker_info(ticker)
            return {
                'status': 'success',
                'agent': self.name,
                'data': info,
                'message': f"Retrieved info for {ticker}"
            }
        except Exception as e:
            logger.error(f"Error getting ticker info: {str(e)}")
            return {
                'status': 'error',
                'agent': self.name,
                'data': None,
                'message': f"Error: {str(e)}"
            }
