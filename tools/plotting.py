"""
Plotting Tool for Visualizations
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Tuple
import logging

logger = logging.getLogger(__name__)

# Set style
sns.set_style("darkgrid")
plt.rcParams['figure.figsize'] = (12, 6)


class Plotter:
    """Tool for creating visualizations"""
    
    @staticmethod
    def plot_price_series(
        df: pd.DataFrame,
        price_col: str = 'Close',
        title: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 6),
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot price series
        
        Args:
            df: DataFrame with price data
            price_col: Column name for price
            title: Plot title
            figsize: Figure size
            save_path: Path to save figure
        
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        if price_col not in df.columns:
            if isinstance(df.columns, pd.MultiIndex):
                price_col = ('Close', df.columns.get_level_values(1)[0])
        
        ax.plot(df.index, df[price_col], linewidth=2, label='Price')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Price', fontsize=12)
        ax.set_title(title or 'Price Series', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved plot to {save_path}")
        
        return fig
    
    @staticmethod
    def plot_price_with_indicators(
        df: pd.DataFrame,
        price_col: str = 'Close',
        indicators: Optional[Dict[str, pd.Series]] = None,
        title: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 6),
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot price with technical indicators
        
        Args:
            df: DataFrame with price data
            price_col: Column name for price
            indicators: Dictionary of indicator name -> Series
            title: Plot title
            figsize: Figure size
            save_path: Path to save figure
        
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        if price_col not in df.columns:
            if isinstance(df.columns, pd.MultiIndex):
                price_col = ('Close', df.columns.get_level_values(1)[0])
        
        # Plot price
        ax.plot(df.index, df[price_col], linewidth=2, label='Price', color='black')
        
        # Plot indicators
        if indicators:
            colors = ['blue', 'red', 'green', 'orange', 'purple']
            for idx, (name, series) in enumerate(indicators.items()):
                color = colors[idx % len(colors)]
                ax.plot(series.index, series, linewidth=1.5, label=name, 
                       color=color, alpha=0.7)
        
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Value', fontsize=12)
        ax.set_title(title or 'Price with Indicators', fontsize=14, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved plot to {save_path}")
        
        return fig
    
    @staticmethod
    def plot_returns_distribution(
        returns: pd.Series,
        title: Optional[str] = None,
        figsize: Tuple[int, int] = (10, 6),
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot returns distribution
        
        Args:
            returns: Series with returns
            title: Plot title
            figsize: Figure size
            save_path: Path to save figure
        
        Returns:
            Matplotlib figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Histogram
        ax1.hist(returns.dropna(), bins=50, edgecolor='black', alpha=0.7)
        ax1.axvline(returns.mean(), color='red', linestyle='--', 
                   linewidth=2, label=f'Mean: {returns.mean():.4f}')
        ax1.set_xlabel('Returns', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title('Returns Distribution', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Q-Q plot
        from scipy import stats
        stats.probplot(returns.dropna(), dist="norm", plot=ax2)
        ax2.set_title('Q-Q Plot', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        fig.suptitle(title or 'Returns Analysis', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved plot to {save_path}")
        
        return fig
    
    @staticmethod
    def plot_cumulative_returns(
        returns: pd.Series,
        title: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 6),
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot cumulative returns
        
        Args:
            returns: Series with returns
            title: Plot title
            figsize: Figure size
            save_path: Path to save figure
        
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        cum_returns = (1 + returns).cumprod() - 1
        
        ax.plot(cum_returns.index, cum_returns * 100, linewidth=2, color='blue')
        ax.axhline(y=0, color='black', linestyle='--', linewidth=1)
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Cumulative Returns (%)', fontsize=12)
        ax.set_title(title or 'Cumulative Returns', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved plot to {save_path}")
        
        return fig
    
    @staticmethod
    def plot_correlation_matrix(
        df: pd.DataFrame,
        title: Optional[str] = None,
        figsize: Tuple[int, int] = (10, 8),
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot correlation heatmap
        
        Args:
            df: DataFrame with multiple series
            title: Plot title
            figsize: Figure size
            save_path: Path to save figure
        
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        corr_matrix = df.corr()
        
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                   center=0, square=True, linewidths=1, ax=ax,
                   cbar_kws={"shrink": 0.8})
        
        ax.set_title(title or 'Correlation Matrix', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved plot to {save_path}")
        
        return fig
    
    @staticmethod
    def plot_rolling_metric(
        metric: pd.Series,
        title: Optional[str] = None,
        ylabel: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 6),
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot rolling metric (volatility, correlation, etc.)
        
        Args:
            metric: Series with metric values
            title: Plot title
            ylabel: Y-axis label
            figsize: Figure size
            save_path: Path to save figure
        
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        ax.plot(metric.index, metric, linewidth=2, color='darkblue')
        ax.fill_between(metric.index, metric, alpha=0.3)
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel(ylabel or 'Value', fontsize=12)
        ax.set_title(title or 'Rolling Metric', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved plot to {save_path}")
        
        return fig
    
    @staticmethod
    def plot_strategy_performance(
        df: pd.DataFrame,
        signals: pd.Series,
        price_col: str = 'Close',
        title: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 8),
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot strategy signals on price chart
        
        Args:
            df: DataFrame with price data
            signals: Series with trading signals (1=buy, -1=sell, 0=hold)
            price_col: Column name for price
            title: Plot title
            figsize: Figure size
            save_path: Path to save figure
        
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        if price_col not in df.columns:
            if isinstance(df.columns, pd.MultiIndex):
                price_col = ('Close', df.columns.get_level_values(1)[0])
        
        # Plot price
        ax.plot(df.index, df[price_col], linewidth=2, label='Price', color='black', alpha=0.7)
        
        # Plot buy signals
        buy_signals = signals[signals == 1]
        if len(buy_signals) > 0:
            ax.scatter(buy_signals.index, 
                      df.loc[buy_signals.index, price_col],
                      marker='^', color='green', s=100, 
                      label='Buy Signal', zorder=5)
        
        # Plot sell signals
        sell_signals = signals[signals == -1]
        if len(sell_signals) > 0:
            ax.scatter(sell_signals.index,
                      df.loc[sell_signals.index, price_col],
                      marker='v', color='red', s=100,
                      label='Sell Signal', zorder=5)
        
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Price', fontsize=12)
        ax.set_title(title or 'Strategy Performance', fontsize=14, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved plot to {save_path}")
        
        return fig
