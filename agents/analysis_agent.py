"""
Analysis Agent
Evaluates trading signals and computes performance metrics
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, List, Optional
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
            signals = self._generate_signals(data, features, strategy, **kwargs)
            
            # Compute performance metrics
            metrics = self._compute_performance(data, signals, features, **kwargs)
            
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

    def _generate_signals(
        self,
        data: pd.DataFrame,
        features: pd.DataFrame,
        strategy: str,
        **kwargs
    ) -> pd.Series:
        """Dispatch a strategy without running a backtest."""
        strategies = {
            'momentum': lambda: self._momentum_strategy(features, **kwargs),
            'mean_reversion': lambda: self._mean_reversion_strategy(features, **kwargs),
            'sma_crossover': lambda: self._sma_crossover_strategy(features, **kwargs),
            'rsi': lambda: self._rsi_strategy(features, **kwargs),
            'breakout': lambda: self._breakout_strategy(data, features, **kwargs),
        }
        if strategy not in strategies:
            raise ValueError(f"Unknown strategy: {strategy}")
        return strategies[strategy]().astype(float)
    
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
        
        if not 0 <= exit_threshold < entry_threshold:
            raise ValueError("exit_threshold must be non-negative and below entry_threshold")

        # Signals represent positions. Hold an open position until the z-score
        # re-enters the exit band; this makes exit_threshold operational.
        positions = []
        position = 0
        for z_score in features['Z_Score']:
            if pd.isna(z_score):
                positions.append(position)
                continue
            if position == 0:
                if z_score < -entry_threshold:
                    position = 1
                elif z_score > entry_threshold:
                    position = -1
            elif position == 1 and z_score >= -exit_threshold:
                position = 0
            elif position == -1 and z_score <= exit_threshold:
                position = 0
            positions.append(position)

        signals = pd.Series(positions, index=features.index, dtype=float)
        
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
        features: pd.DataFrame,
        **kwargs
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
        
        transaction_cost_bps = float(kwargs.get('transaction_cost_bps', 0.0))
        slippage_bps = float(kwargs.get('slippage_bps', 0.0))
        risk_free_rate = float(kwargs.get('risk_free_rate', 0.0))
        if transaction_cost_bps < 0 or slippage_bps < 0:
            raise ValueError("transaction_cost_bps and slippage_bps cannot be negative")

        # A signal observed at close becomes the next period's position.
        # Shift before dropping missing returns so the last observable signal is
        # retained at train/test boundaries and after indicator warm-up rows.
        positions = signals.shift(1).fillna(0.0).rename('position')
        aligned = pd.concat(
            [returns.rename('asset_return'), signals.rename('signal'), positions],
            axis=1,
        ).dropna(subset=['asset_return'])
        aligned['turnover'] = aligned['position'].diff().abs().fillna(
            aligned['position'].abs()
        )
        cost_rate = (transaction_cost_bps + slippage_bps) / 10_000
        aligned['cost'] = aligned['turnover'] * cost_rate
        aligned['gross_strategy_return'] = aligned['position'] * aligned['asset_return']
        aligned['strategy_return'] = aligned['gross_strategy_return'] - aligned['cost']
        strategy_returns = aligned['strategy_return']
        
        # Compute metrics
        metrics = {}
        
        # Cumulative returns
        cumulative_growth = (1 + strategy_returns).cumprod()
        cumulative_returns = cumulative_growth - 1
        metrics['total_return'] = cumulative_returns.iloc[-1] if len(cumulative_returns) > 0 else 0
        
        # Annualized return (assuming daily data)
        trading_days = 252
        num_days = len(strategy_returns)
        if num_days > 0 and metrics['total_return'] > -1:
            metrics['annualized_return'] = (1 + metrics['total_return']) ** (trading_days / num_days) - 1
        elif num_days > 0:
            metrics['annualized_return'] = -1.0
        else:
            metrics['annualized_return'] = 0
        
        # Volatility
        metrics['volatility'] = strategy_returns.std(ddof=1) * np.sqrt(trading_days)
        
        # Sharpe ratio (assuming 0% risk-free rate)
        if metrics['volatility'] > 0:
            metrics['sharpe_ratio'] = (
                metrics['annualized_return'] - risk_free_rate
            ) / metrics['volatility']
        else:
            metrics['sharpe_ratio'] = 0

        # Count completed position episodes, not non-zero daily returns.
        trade_returns = self._completed_trade_returns(
            aligned['position'], aligned['asset_return'], cost_rate
        )
        metrics['num_trades'] = len(trade_returns)
        metrics['win_rate'] = (
            sum(value > 0 for value in trade_returns) / len(trade_returns)
            if trade_returns else 0
        )
        metrics['average_trade_return'] = float(np.mean(trade_returns)) if trade_returns else 0
        
        # Max drawdown
        cumulative = (1 + strategy_returns).cumprod()
        # Include the initial capital of 1.0 as a high-water mark.
        running_max = cumulative.cummax().clip(lower=1.0)
        drawdown = (cumulative - running_max) / running_max
        metrics['max_drawdown'] = drawdown.min()
        
        # Count entries, rather than every period for which a position is held.
        previous_signals = signals.shift(1).fillna(0)
        metrics['num_buy_signals'] = ((signals == 1) & (previous_signals != 1)).sum()
        metrics['num_sell_signals'] = ((signals == -1) & (previous_signals != -1)).sum()

        # Benchmark is an unlevered buy-and-hold of the same asset and dates.
        benchmark_returns = aligned['asset_return']
        benchmark_total = (1 + benchmark_returns).prod() - 1
        benchmark_annualized = (
            (1 + benchmark_total) ** (trading_days / len(benchmark_returns)) - 1
            if len(benchmark_returns) else 0
        )
        benchmark_volatility = benchmark_returns.std(ddof=1) * np.sqrt(trading_days)
        metrics['benchmark_total_return'] = benchmark_total
        metrics['benchmark_annualized_return'] = benchmark_annualized
        metrics['benchmark_sharpe_ratio'] = (
            (benchmark_annualized - risk_free_rate) / benchmark_volatility
            if benchmark_volatility > 0 else 0
        )
        metrics['annualized_alpha'] = metrics['annualized_return'] - benchmark_annualized
        metrics['total_cost'] = aligned['cost'].sum()
        metrics['turnover'] = aligned['turnover'].sum()

        # A two-sided one-sample t-test provides a transparent baseline check.
        sample = strategy_returns.dropna()
        if len(sample) > 1 and sample.std(ddof=1) > 0:
            test = stats.ttest_1samp(sample, popmean=0.0, nan_policy='omit')
            metrics['return_t_statistic'] = float(test.statistic)
            metrics['return_p_value'] = float(test.pvalue)
        else:
            metrics['return_t_statistic'] = 0.0
            metrics['return_p_value'] = 1.0
        metrics['statistically_significant_5pct'] = metrics['return_p_value'] < 0.05
        
        return metrics

    @staticmethod
    def _completed_trade_returns(
        positions: pd.Series,
        asset_returns: pd.Series,
        one_way_cost: float = 0.0
    ) -> List[float]:
        """Return net compounded returns for position episodes that were closed."""
        completed = []
        active_position = 0.0
        growth = 1.0

        for position, asset_return in zip(positions, asset_returns):
            if position != active_position:
                if active_position != 0:
                    completed.append(growth * (1 - one_way_cost) - 1)
                active_position = position
                growth = 1 - one_way_cost if position != 0 else 1.0
            if active_position != 0:
                growth *= 1 + active_position * asset_return

        # An open final position is deliberately excluded from completed trades.
        return completed

    def walk_forward(
        self,
        data: pd.DataFrame,
        features: pd.DataFrame,
        strategy: str,
        parameter_grid: List[Dict],
        train_size: int = 252,
        test_size: int = 63,
        **kwargs
    ) -> Dict:
        """Select parameters on rolling training windows and test out-of-sample."""
        if not parameter_grid:
            raise ValueError("parameter_grid must contain at least one parameter set")
        if train_size < 2 or test_size < 1:
            raise ValueError("train_size must be >= 2 and test_size must be >= 1")

        folds = []
        evaluation_signals = pd.Series(np.nan, index=features.index, dtype=float)
        out_of_sample_index = []
        start = train_size
        while start < len(features):
            stop = min(start + test_size, len(features))
            train_data = data.iloc[start - train_size:start]
            train_features = features.iloc[start - train_size:start]
            candidates = []
            for parameters in parameter_grid:
                candidate_signals = self._generate_signals(
                    train_data, train_features, strategy, **parameters
                )
                candidate_metrics = self._compute_performance(
                    train_data, candidate_signals, train_features, **kwargs
                )
                candidates.append((candidate_metrics['sharpe_ratio'], parameters))
            _, selected = max(candidates, key=lambda item: item[0])

            # Include training history so rolling features/stateful strategies have context,
            # but retain signals only for the unseen test interval.
            window_data = data.iloc[start - train_size:stop]
            window_features = features.iloc[start - train_size:stop]
            window_signals = self._generate_signals(
                window_data, window_features, strategy, **selected
            )
            test_index = features.index[start:stop]
            # Store the signal from the preceding close so the first unseen
            # return in each fold is evaluated with the selected parameters.
            evaluation_signals.loc[features.index[start - 1]] = window_signals.loc[
                features.index[start - 1]
            ]
            evaluation_signals.loc[test_index] = window_signals.loc[test_index]
            out_of_sample_index.extend(test_index)
            folds.append({
                'train_start': train_features.index[0],
                'train_end': train_features.index[-1],
                'test_start': test_index[0],
                'test_end': test_index[-1],
                'parameters': dict(selected),
            })
            start = stop

        if not out_of_sample_index:
            raise ValueError("Not enough observations for one walk-forward fold")
        evaluation_index = evaluation_signals.dropna().index
        evaluation_data = data.loc[evaluation_index]
        evaluation_features = features.loc[evaluation_index].copy()
        if 'Returns' in evaluation_features.columns:
            # The first row is context for signal shifting, not an OOS result.
            evaluation_features.loc[evaluation_index[0], 'Returns'] = np.nan
        metrics = self._compute_performance(
            evaluation_data,
            evaluation_signals.loc[evaluation_index],
            evaluation_features,
            **kwargs
        )
        return {
            'status': 'success',
            'strategy': strategy,
            'signals': evaluation_signals.loc[out_of_sample_index],
            'metrics': metrics,
            'folds': folds,
        }
    
    def compare_strategies(
        self,
        data: pd.DataFrame,
        features: pd.DataFrame,
        strategies: list,
        **kwargs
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
                result = self.execute(data, features, strategy, **kwargs)
                if result['status'] == 'success':
                    results[strategy] = result['metrics']
            
            # Find best strategy by Sharpe ratio
            if not results:
                raise ValueError("No strategy completed successfully")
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
