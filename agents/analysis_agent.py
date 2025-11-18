"""
Analysis Agent
Evaluates trading signals and computes performance metrics
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class AnalysisAgent:
    """
    Agent responsible for analyzing signals and computing performance metrics
    """
    
    def __init__(self):
        self.name = "Analysis Agent"
        logger.info(f"{self.name} initialized")
    
    def execute(
        self,
        data: pd.DataFrame,
        features: pd.DataFrame,
        strategy: str = 'momentum',
        **kwargs
    ) -> Dict:
        """
        Execute analysis task
        
        Args:
            data: DataFrame with price data
            features: DataFrame with computed features
            strategy: Strategy type ('momentum', 'mean_reversion', 'sma_crossover', 'rsi', 'breakout')
            **kwargs: Strategy-specific parameters
        
        Returns:
            Dictionary with status, signals, performance metrics, and metadata
        """
        logger.info(f"{self.name} executing {strategy} strategy")
        
        try:
            # Generate signals based on strategy
            if strategy == 'momentum':
                signals = self._momentum_strategy(features, **kwargs)
            elif strategy == 'mean_reversion':
                signals = self._mean_reversion_strategy(features, **kwargs)
            elif strategy == 'sma_crossover':
                signals = self._sma_crossover_strategy(features, **kwargs)
            elif strategy == 'rsi':
                signals = self._rsi_strategy(features, **kwargs)
            elif strategy == 'breakout':
                signals = self._breakout_strategy(data, features, **kwargs)
            else:
                raise ValueError(f"Unknown strategy: {strategy}")
            
            # Compute performance metrics
            metrics = self._compute_performance(data, signals, features)
            
            logger.info(f"{self.name} completed analysis with Sharpe: {metrics.get('sharpe_ratio', 'N/A'):.2f}")
            
            return {
                'status': 'success',
                'agent': self.name,
                'signals': signals,
                'metrics': metrics,
                'strategy': strategy,
                'message': f"Strategy analysis complete: {strategy}"
            }
            
        except Exception as e:
            logger.error(f"{self.name} failed: {str(e)}")
            return {
                'status': 'error',
                'agent': self.name,
                'signals': None,
                'metrics': None,
                'message': f"Error in analysis: {str(e)}"
            }
    
    def _momentum_strategy(self, features: pd.DataFrame, **kwargs) -> pd.Series:
        """
        Momentum strategy: Buy if momentum is positive, sell if negative
        
        Args:
            features: DataFrame with features including momentum
            **kwargs: Additional parameters
        
        Returns:
            Series with signals (1=buy, -1=sell, 0=hold)
        """
        if 'Momentum' not in features.columns:
            raise ValueError("Momentum feature not found. Please compute momentum first.")
        
        threshold = kwargs.get('momentum_threshold', 0)
        signals = pd.Series(0, index=features.index)
        signals[features['Momentum'] > threshold] = 1
        signals[features['Momentum'] < -threshold] = -1
        
        return signals
    
    def _mean_reversion_strategy(self, features: pd.DataFrame, **kwargs) -> pd.Series:
        """
        Mean reversion strategy using Z-score
        
        Args:
            features: DataFrame with Z-score
            **kwargs: Additional parameters
        
        Returns:
            Series with signals
        """
        if 'Z_Score' not in features.columns:
            raise ValueError("Z_Score feature not found. Please compute z_score first.")
        
        entry_threshold = kwargs.get('entry_threshold', 2.0)
        exit_threshold = kwargs.get('exit_threshold', 0.5)
        
        signals = pd.Series(0, index=features.index)
        
        # Buy when oversold (z-score < -threshold)
        signals[features['Z_Score'] < -entry_threshold] = 1
        # Sell when overbought (z-score > threshold)
        signals[features['Z_Score'] > entry_threshold] = -1
        
        return signals
    
    def _sma_crossover_strategy(self, features: pd.DataFrame, **kwargs) -> pd.Series:
        """
        SMA crossover strategy
        
        Args:
            features: DataFrame with SMAs
            **kwargs: Additional parameters (fast_window, slow_window)
        
        Returns:
            Series with signals
        """
        fast_window = kwargs.get('fast_window', 20)
        slow_window = kwargs.get('slow_window', 50)
        
        fast_sma_col = f'SMA_{fast_window}'
        slow_sma_col = f'SMA_{slow_window}'
        
        if fast_sma_col not in features.columns or slow_sma_col not in features.columns:
            raise ValueError(f"Required SMA columns not found. Need {fast_sma_col} and {slow_sma_col}")
        
        signals = pd.Series(0, index=features.index)
        
        # Buy when fast SMA crosses above slow SMA
        signals[features[fast_sma_col] > features[slow_sma_col]] = 1
        # Sell when fast SMA crosses below slow SMA
        signals[features[fast_sma_col] < features[slow_sma_col]] = -1
        
        return signals
    
    def _rsi_strategy(self, features: pd.DataFrame, **kwargs) -> pd.Series:
        """
        RSI strategy
        
        Args:
            features: DataFrame with RSI
            **kwargs: Additional parameters (oversold, overbought thresholds)
        
        Returns:
            Series with signals
        """
        if 'RSI' not in features.columns:
            raise ValueError("RSI feature not found. Please compute RSI first.")
        
        oversold = kwargs.get('rsi_oversold', 30)
        overbought = kwargs.get('rsi_overbought', 70)
        
        signals = pd.Series(0, index=features.index)
        signals[features['RSI'] < oversold] = 1  # Buy when oversold
        signals[features['RSI'] > overbought] = -1  # Sell when overbought
        
        return signals
    
    def _breakout_strategy(self, data: pd.DataFrame, features: pd.DataFrame, **kwargs) -> pd.Series:
        """
        Breakout strategy using Bollinger Bands
        
        Args:
            data: DataFrame with price data
            features: DataFrame with Bollinger Bands
            **kwargs: Additional parameters
        
        Returns:
            Series with signals
        """
        if 'BB_Upper' not in features.columns or 'BB_Lower' not in features.columns:
            raise ValueError("Bollinger Bands not found. Please compute bollinger first.")
        
        # Get price column
        price_col = 'Close'
        if price_col not in data.columns and isinstance(data.columns, pd.MultiIndex):
            price_col = ('Close', data.columns.get_level_values(1)[0])
        
        signals = pd.Series(0, index=features.index)
        
        # Buy when price breaks above upper band
        signals[data[price_col] > features['BB_Upper']] = 1
        # Sell when price breaks below lower band
        signals[data[price_col] < features['BB_Lower']] = -1
        
        return signals
    
    def _compute_performance(
        self,
        data: pd.DataFrame,
        signals: pd.Series,
        features: pd.DataFrame
    ) -> Dict:
        """
        Compute performance metrics for the strategy
        
        Args:
            data: DataFrame with price data
            signals: Series with trading signals
            features: DataFrame with features including returns
        
        Returns:
            Dictionary with performance metrics
        """
        # Get returns
        if 'Returns' in features.columns:
            returns = features['Returns']
        else:
            price_col = 'Close'
            if price_col not in data.columns and isinstance(data.columns, pd.MultiIndex):
                price_col = ('Close', data.columns.get_level_values(1)[0])
            returns = data[price_col].pct_change()
        
        # Calculate strategy returns (use previous signal for next period return)
        strategy_returns = signals.shift(1) * returns
        strategy_returns = strategy_returns.dropna()
        
        # Compute metrics
        metrics = {}
        
        # Cumulative returns
        cumulative_returns = (1 + strategy_returns).cumprod() - 1
        metrics['total_return'] = cumulative_returns.iloc[-1] if len(cumulative_returns) > 0 else 0
        
        # Annualized return (assuming daily data)
        trading_days = 252
        num_days = len(strategy_returns)
        if num_days > 0:
            metrics['annualized_return'] = (1 + metrics['total_return']) ** (trading_days / num_days) - 1
        else:
            metrics['annualized_return'] = 0
        
        # Volatility
        metrics['volatility'] = strategy_returns.std() * np.sqrt(trading_days)
        
        # Sharpe ratio (assuming 0% risk-free rate)
        if metrics['volatility'] > 0:
            metrics['sharpe_ratio'] = metrics['annualized_return'] / metrics['volatility']
        else:
            metrics['sharpe_ratio'] = 0
        
        # Win/Loss ratio
        winning_trades = strategy_returns[strategy_returns > 0]
        losing_trades = strategy_returns[strategy_returns < 0]
        metrics['num_trades'] = len(strategy_returns[strategy_returns != 0])
        metrics['win_rate'] = len(winning_trades) / metrics['num_trades'] if metrics['num_trades'] > 0 else 0
        
        # Max drawdown
        cumulative = (1 + strategy_returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        metrics['max_drawdown'] = drawdown.min()
        
        # Number of signals
        metrics['num_buy_signals'] = (signals == 1).sum()
        metrics['num_sell_signals'] = (signals == -1).sum()
        
        return metrics
    
    def compare_strategies(
        self,
        data: pd.DataFrame,
        features: pd.DataFrame,
        strategies: list
    ) -> Dict:
        """
        Compare multiple strategies
        
        Args:
            data: DataFrame with price data
            features: DataFrame with features
            strategies: List of strategy names to compare
        
        Returns:
            Dictionary with comparison results
        """
        try:
            results = {}
            
            for strategy in strategies:
                result = self.execute(data, features, strategy)
                if result['status'] == 'success':
                    results[strategy] = result['metrics']
            
            # Find best strategy by Sharpe ratio
            best_strategy = max(results.items(), key=lambda x: x[1]['sharpe_ratio'])
            
            return {
                'status': 'success',
                'agent': self.name,
                'results': results,
                'best_strategy': best_strategy[0],
                'best_sharpe': best_strategy[1]['sharpe_ratio'],
                'message': f"Compared {len(results)} strategies"
            }
            
        except Exception as e:
            logger.error(f"Error comparing strategies: {str(e)}")
            return {
                'status': 'error',
                'agent': self.name,
                'message': f"Error: {str(e)}"
            }
