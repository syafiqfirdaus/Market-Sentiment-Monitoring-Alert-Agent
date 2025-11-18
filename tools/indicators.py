"""
Technical Indicators Tool
"""
import pandas as pd
import numpy as np
from typing import Optional, List
import logging

logger = logging.getLogger(__name__)


class TechnicalIndicators:
    """Tool for computing technical indicators and features"""
    
    @staticmethod
    def calculate_returns(
        df: pd.DataFrame,
        price_col: str = 'Close',
        periods: int = 1
    ) -> pd.Series:
        """
        Calculate returns
        
        Args:
            df: DataFrame with price data
            price_col: Column name for price
            periods: Number of periods for return calculation
        
        Returns:
            Series with returns
        """
        if price_col not in df.columns:
            # Handle multi-level columns from yfinance
            if isinstance(df.columns, pd.MultiIndex):
                price_col = ('Close', df.columns.get_level_values(1)[0])
        
        returns = df[price_col].pct_change(periods=periods)
        return returns
    
    @staticmethod
    def calculate_log_returns(
        df: pd.DataFrame,
        price_col: str = 'Close'
    ) -> pd.Series:
        """
        Calculate logarithmic returns
        
        Args:
            df: DataFrame with price data
            price_col: Column name for price
        
        Returns:
            Series with log returns
        """
        if price_col not in df.columns:
            if isinstance(df.columns, pd.MultiIndex):
                price_col = ('Close', df.columns.get_level_values(1)[0])
        
        log_returns = np.log(df[price_col] / df[price_col].shift(1))
        return log_returns
    
    @staticmethod
    def calculate_volatility(
        df: pd.DataFrame,
        price_col: str = 'Close',
        window: int = 20,
        annualize: bool = True
    ) -> pd.Series:
        """
        Calculate rolling volatility
        
        Args:
            df: DataFrame with price data
            price_col: Column name for price
            window: Rolling window size
            annualize: Whether to annualize volatility (multiply by sqrt(252))
        
        Returns:
            Series with rolling volatility
        """
        returns = TechnicalIndicators.calculate_returns(df, price_col)
        volatility = returns.rolling(window=window).std()
        
        if annualize:
            volatility = volatility * np.sqrt(252)
        
        return volatility
    
    @staticmethod
    def calculate_moving_average(
        df: pd.DataFrame,
        price_col: str = 'Close',
        window: int = 20,
        ma_type: str = 'SMA'
    ) -> pd.Series:
        """
        Calculate moving average
        
        Args:
            df: DataFrame with price data
            price_col: Column name for price
            window: Moving average window
            ma_type: Type of MA ('SMA' or 'EMA')
        
        Returns:
            Series with moving average
        """
        if price_col not in df.columns:
            if isinstance(df.columns, pd.MultiIndex):
                price_col = ('Close', df.columns.get_level_values(1)[0])
        
        if ma_type.upper() == 'SMA':
            return df[price_col].rolling(window=window).mean()
        elif ma_type.upper() == 'EMA':
            return df[price_col].ewm(span=window, adjust=False).mean()
        else:
            raise ValueError(f"Unknown MA type: {ma_type}")
    
    @staticmethod
    def calculate_bollinger_bands(
        df: pd.DataFrame,
        price_col: str = 'Close',
        window: int = 20,
        num_std: float = 2.0
    ) -> pd.DataFrame:
        """
        Calculate Bollinger Bands
        
        Args:
            df: DataFrame with price data
            price_col: Column name for price
            window: Rolling window
            num_std: Number of standard deviations
        
        Returns:
            DataFrame with BB_Middle, BB_Upper, BB_Lower
        """
        if price_col not in df.columns:
            if isinstance(df.columns, pd.MultiIndex):
                price_col = ('Close', df.columns.get_level_values(1)[0])
        
        bb_middle = df[price_col].rolling(window=window).mean()
        bb_std = df[price_col].rolling(window=window).std()
        
        bb_upper = bb_middle + (bb_std * num_std)
        bb_lower = bb_middle - (bb_std * num_std)
        
        return pd.DataFrame({
            'BB_Middle': bb_middle,
            'BB_Upper': bb_upper,
            'BB_Lower': bb_lower
        })
    
    @staticmethod
    def calculate_rsi(
        df: pd.DataFrame,
        price_col: str = 'Close',
        window: int = 14
    ) -> pd.Series:
        """
        Calculate Relative Strength Index
        
        Args:
            df: DataFrame with price data
            price_col: Column name for price
            window: RSI period
        
        Returns:
            Series with RSI values
        """
        if price_col not in df.columns:
            if isinstance(df.columns, pd.MultiIndex):
                price_col = ('Close', df.columns.get_level_values(1)[0])
        
        delta = df[price_col].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    @staticmethod
    def calculate_macd(
        df: pd.DataFrame,
        price_col: str = 'Close',
        fast_period: int = 12,
        slow_period: int = 26,
        signal_period: int = 9
    ) -> pd.DataFrame:
        """
        Calculate MACD (Moving Average Convergence Divergence)
        
        Args:
            df: DataFrame with price data
            price_col: Column name for price
            fast_period: Fast EMA period
            slow_period: Slow EMA period
            signal_period: Signal line period
        
        Returns:
            DataFrame with MACD, Signal, and Histogram
        """
        if price_col not in df.columns:
            if isinstance(df.columns, pd.MultiIndex):
                price_col = ('Close', df.columns.get_level_values(1)[0])
        
        fast_ema = df[price_col].ewm(span=fast_period, adjust=False).mean()
        slow_ema = df[price_col].ewm(span=slow_period, adjust=False).mean()
        
        macd = fast_ema - slow_ema
        signal = macd.ewm(span=signal_period, adjust=False).mean()
        histogram = macd - signal
        
        return pd.DataFrame({
            'MACD': macd,
            'Signal': signal,
            'Histogram': histogram
        })
    
    @staticmethod
    def calculate_z_score(
        df: pd.DataFrame,
        price_col: str = 'Close',
        window: int = 20
    ) -> pd.Series:
        """
        Calculate rolling Z-score
        
        Args:
            df: DataFrame with price data
            price_col: Column name for price
            window: Rolling window
        
        Returns:
            Series with Z-scores
        """
        if price_col not in df.columns:
            if isinstance(df.columns, pd.MultiIndex):
                price_col = ('Close', df.columns.get_level_values(1)[0])
        
        rolling_mean = df[price_col].rolling(window=window).mean()
        rolling_std = df[price_col].rolling(window=window).std()
        
        z_score = (df[price_col] - rolling_mean) / rolling_std
        
        return z_score
    
    @staticmethod
    def calculate_correlation(
        df: pd.DataFrame,
        col1: str = 'Close',
        col2: Optional[str] = None,
        window: int = 20
    ) -> pd.Series:
        """
        Calculate rolling correlation
        
        Args:
            df: DataFrame with price data
            col1: First column
            col2: Second column (if None, assumes multi-ticker data)
            window: Rolling window
        
        Returns:
            Series with rolling correlation
        """
        if col2:
            return df[col1].rolling(window=window).corr(df[col2])
        else:
            # For multi-ticker DataFrames
            if isinstance(df.columns, pd.MultiIndex):
                tickers = df.columns.get_level_values(1).unique()
                if len(tickers) >= 2:
                    return df[('Close', tickers[0])].rolling(window=window).corr(
                        df[('Close', tickers[1])]
                    )
        
        raise ValueError("Need two columns for correlation calculation")
    
    @staticmethod
    def calculate_momentum(
        df: pd.DataFrame,
        price_col: str = 'Close',
        lookback: int = 12,
        skip: int = 1
    ) -> pd.Series:
        """
        Calculate momentum (12-1 month momentum: return from t-12 to t-1)
        
        Args:
            df: DataFrame with price data
            price_col: Column name for price
            lookback: Lookback period (e.g., 12 months)
            skip: Skip recent periods (e.g., 1 month)
        
        Returns:
            Series with momentum values
        """
        if price_col not in df.columns:
            if isinstance(df.columns, pd.MultiIndex):
                price_col = ('Close', df.columns.get_level_values(1)[0])
        
        momentum = (df[price_col].shift(skip) / df[price_col].shift(lookback + skip)) - 1
        
        return momentum
