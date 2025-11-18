"""
Feature Engineering Agent
Computes technical indicators and features from price data
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.indicators import TechnicalIndicators
import pandas as pd
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class FeatureAgent:
    """
    Agent responsible for computing technical indicators and features
    """
    
    def __init__(self):
        self.indicators = TechnicalIndicators()
        self.name = "Feature Engineering Agent"
        logger.info(f"{self.name} initialized")
    
    def execute(
        self,
        data: pd.DataFrame,
        features: Optional[List[str]] = None,
        **kwargs
    ) -> Dict:
        """
        Execute feature engineering task
        
        Args:
            data: DataFrame with price data
            features: List of features to compute. If None, computes all standard features.
                     Options: 'returns', 'volatility', 'momentum', 'sma', 'ema', 
                              'rsi', 'macd', 'z_score', 'bollinger'
            **kwargs: Additional parameters for specific indicators
        
        Returns:
            Dictionary with status, features DataFrame, and metadata
        """
        logger.info(f"{self.name} executing for {len(data)} rows")
        
        try:
            # Default features
            if features is None:
                features = ['returns', 'volatility', 'sma', 'momentum', 'rsi']
            
            features_df = pd.DataFrame(index=data.index)
            metadata = {'computed_features': []}
            
            # Compute returns
            if 'returns' in features:
                returns = self.indicators.calculate_returns(data)
                features_df['Returns'] = returns
                metadata['computed_features'].append('Returns')
                logger.info("Computed returns")
            
            # Compute log returns
            if 'log_returns' in features:
                log_returns = self.indicators.calculate_log_returns(data)
                features_df['Log_Returns'] = log_returns
                metadata['computed_features'].append('Log_Returns')
                logger.info("Computed log returns")
            
            # Compute volatility
            if 'volatility' in features:
                window = kwargs.get('volatility_window', 20)
                volatility = self.indicators.calculate_volatility(data, window=window)
                features_df['Volatility'] = volatility
                metadata['computed_features'].append(f'Volatility_{window}d')
                logger.info(f"Computed {window}-day volatility")
            
            # Compute Simple Moving Average
            if 'sma' in features:
                windows = kwargs.get('sma_windows', [20, 50])
                if not isinstance(windows, list):
                    windows = [windows]
                for window in windows:
                    sma = self.indicators.calculate_moving_average(data, window=window, ma_type='SMA')
                    features_df[f'SMA_{window}'] = sma
                    metadata['computed_features'].append(f'SMA_{window}')
                logger.info(f"Computed SMA for windows: {windows}")
            
            # Compute Exponential Moving Average
            if 'ema' in features:
                windows = kwargs.get('ema_windows', [12, 26])
                if not isinstance(windows, list):
                    windows = [windows]
                for window in windows:
                    ema = self.indicators.calculate_moving_average(data, window=window, ma_type='EMA')
                    features_df[f'EMA_{window}'] = ema
                    metadata['computed_features'].append(f'EMA_{window}')
                logger.info(f"Computed EMA for windows: {windows}")
            
            # Compute RSI
            if 'rsi' in features:
                rsi_period = kwargs.get('rsi_period', 14)
                rsi = self.indicators.calculate_rsi(data, window=rsi_period)
                features_df['RSI'] = rsi
                metadata['computed_features'].append(f'RSI_{rsi_period}')
                logger.info(f"Computed RSI with period {rsi_period}")
            
            # Compute MACD
            if 'macd' in features:
                macd_data = self.indicators.calculate_macd(data)
                features_df['MACD'] = macd_data['MACD']
                features_df['MACD_Signal'] = macd_data['Signal']
                features_df['MACD_Histogram'] = macd_data['Histogram']
                metadata['computed_features'].extend(['MACD', 'MACD_Signal', 'MACD_Histogram'])
                logger.info("Computed MACD")
            
            # Compute Z-Score
            if 'z_score' in features:
                z_window = kwargs.get('z_score_window', 20)
                z_score = self.indicators.calculate_z_score(data, window=z_window)
                features_df['Z_Score'] = z_score
                metadata['computed_features'].append(f'Z_Score_{z_window}d')
                logger.info(f"Computed {z_window}-day Z-score")
            
            # Compute Bollinger Bands
            if 'bollinger' in features:
                bb_window = kwargs.get('bb_window', 20)
                bb_std = kwargs.get('bb_std', 2.0)
                bb_data = self.indicators.calculate_bollinger_bands(data, window=bb_window, num_std=bb_std)
                features_df['BB_Middle'] = bb_data['BB_Middle']
                features_df['BB_Upper'] = bb_data['BB_Upper']
                features_df['BB_Lower'] = bb_data['BB_Lower']
                metadata['computed_features'].extend(['BB_Middle', 'BB_Upper', 'BB_Lower'])
                logger.info(f"Computed Bollinger Bands (window={bb_window}, std={bb_std})")
            
            # Compute Momentum
            if 'momentum' in features:
                lookback = kwargs.get('momentum_lookback', 12)
                skip = kwargs.get('momentum_skip', 1)
                momentum = self.indicators.calculate_momentum(data, lookback=lookback, skip=skip)
                features_df['Momentum'] = momentum
                metadata['computed_features'].append(f'Momentum_{lookback}-{skip}')
                logger.info(f"Computed {lookback}-{skip} momentum")
            
            # Add statistics
            metadata['num_features'] = len(metadata['computed_features'])
            metadata['date_range'] = {
                'start': features_df.index[0].strftime('%Y-%m-%d'),
                'end': features_df.index[-1].strftime('%Y-%m-%d')
            }
            
            logger.info(f"{self.name} computed {metadata['num_features']} features")
            
            return {
                'status': 'success',
                'agent': self.name,
                'data': features_df,
                'metadata': metadata,
                'message': f"Successfully computed {metadata['num_features']} features"
            }
            
        except Exception as e:
            logger.error(f"{self.name} failed: {str(e)}")
            return {
                'status': 'error',
                'agent': self.name,
                'data': None,
                'metadata': None,
                'message': f"Error computing features: {str(e)}"
            }
    
    def compute_correlation_matrix(self, data: pd.DataFrame) -> Dict:
        """
        Compute correlation matrix for multi-asset data
        
        Args:
            data: DataFrame with multiple asset prices
        
        Returns:
            Dictionary with correlation matrix and metadata
        """
        try:
            # Calculate returns for all assets
            returns = data.pct_change().dropna()
            
            # Compute correlation matrix
            corr_matrix = returns.corr()
            
            return {
                'status': 'success',
                'agent': self.name,
                'data': corr_matrix,
                'metadata': {
                    'num_assets': len(corr_matrix),
                    'assets': list(corr_matrix.columns)
                },
                'message': f"Computed correlation matrix for {len(corr_matrix)} assets"
            }
        except Exception as e:
            logger.error(f"Error computing correlation matrix: {str(e)}")
            return {
                'status': 'error',
                'agent': self.name,
                'data': None,
                'message': f"Error: {str(e)}"
            }
