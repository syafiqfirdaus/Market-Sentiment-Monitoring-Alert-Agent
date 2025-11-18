"""
Visualization Agent
Creates plots and charts for analysis results
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.plotting import Plotter
import pandas as pd
from typing import Dict, Optional
import logging
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


class VisualizationAgent:
    """
    Agent responsible for creating visualizations
    """
    
    def __init__(self):
        self.plotter = Plotter()
        self.name = "Visualization Agent"
        logger.info(f"{self.name} initialized")
    
    def execute(
        self,
        data: pd.DataFrame,
        features: Optional[pd.DataFrame] = None,
        signals: Optional[pd.Series] = None,
        plot_type: str = 'price',
        save_dir: str = './logs',
        **kwargs
    ) -> Dict:
        """
        Execute visualization task
        
        Args:
            data: DataFrame with price data
            features: DataFrame with computed features
            signals: Series with trading signals
            plot_type: Type of plot ('price', 'indicators', 'strategy', 'returns', 'correlation')
            save_dir: Directory to save plots
            **kwargs: Additional plotting parameters
        
        Returns:
            Dictionary with status, figure, and save path
        """
        logger.info(f"{self.name} creating {plot_type} plot")
        
        try:
            # Create appropriate plot
            if plot_type == 'price':
                fig = self._plot_price(data, save_dir, **kwargs)
            elif plot_type == 'indicators':
                fig = self._plot_indicators(data, features, save_dir, **kwargs)
            elif plot_type == 'strategy':
                fig = self._plot_strategy(data, signals, save_dir, **kwargs)
            elif plot_type == 'returns':
                fig = self._plot_returns(features, save_dir, **kwargs)
            elif plot_type == 'correlation':
                fig = self._plot_correlation(data, save_dir, **kwargs)
            elif plot_type == 'rolling_metric':
                fig = self._plot_rolling_metric(features, save_dir, **kwargs)
            else:
                raise ValueError(f"Unknown plot type: {plot_type}")
            
            logger.info(f"{self.name} successfully created {plot_type} plot")
            
            return {
                'status': 'success',
                'agent': self.name,
                'figure': fig,
                'plot_type': plot_type,
                'message': f"Created {plot_type} visualization"
            }
            
        except Exception as e:
            logger.error(f"{self.name} failed: {str(e)}")
            return {
                'status': 'error',
                'agent': self.name,
                'figure': None,
                'message': f"Error creating visualization: {str(e)}"
            }
    
    def _plot_price(self, data: pd.DataFrame, save_dir: str, **kwargs) -> plt.Figure:
        """Plot price series"""
        title = kwargs.get('title', 'Price Series')
        save_path = kwargs.get('save_path', f'{save_dir}/price_series.png')
        
        fig = self.plotter.plot_price_series(
            data,
            title=title,
            save_path=save_path
        )
        return fig
    
    def _plot_indicators(
        self,
        data: pd.DataFrame,
        features: pd.DataFrame,
        save_dir: str,
        **kwargs
    ) -> plt.Figure:
        """Plot price with indicators"""
        title = kwargs.get('title', 'Price with Technical Indicators')
        save_path = kwargs.get('save_path', f'{save_dir}/price_with_indicators.png')
        indicator_names = kwargs.get('indicators', ['SMA_20', 'SMA_50'])
        
        # Extract requested indicators
        indicators = {}
        for name in indicator_names:
            if name in features.columns:
                indicators[name] = features[name]
        
        fig = self.plotter.plot_price_with_indicators(
            data,
            indicators=indicators,
            title=title,
            save_path=save_path
        )
        return fig
    
    def _plot_strategy(
        self,
        data: pd.DataFrame,
        signals: pd.Series,
        save_dir: str,
        **kwargs
    ) -> plt.Figure:
        """Plot strategy signals"""
        title = kwargs.get('title', 'Strategy Performance')
        save_path = kwargs.get('save_path', f'{save_dir}/strategy_signals.png')
        
        fig = self.plotter.plot_strategy_performance(
            data,
            signals,
            title=title,
            save_path=save_path
        )
        return fig
    
    def _plot_returns(
        self,
        features: pd.DataFrame,
        save_dir: str,
        **kwargs
    ) -> plt.Figure:
        """Plot returns distribution and cumulative returns"""
        if 'Returns' not in features.columns:
            raise ValueError("Returns not found in features")
        
        title = kwargs.get('title', 'Returns Analysis')
        save_path = kwargs.get('save_path', f'{save_dir}/returns_analysis.png')
        
        fig = self.plotter.plot_returns_distribution(
            features['Returns'],
            title=title,
            save_path=save_path
        )
        return fig
    
    def _plot_correlation(
        self,
        data: pd.DataFrame,
        save_dir: str,
        **kwargs
    ) -> plt.Figure:
        """Plot correlation matrix"""
        title = kwargs.get('title', 'Correlation Matrix')
        save_path = kwargs.get('save_path', f'{save_dir}/correlation_matrix.png')
        
        fig = self.plotter.plot_correlation_matrix(
            data,
            title=title,
            save_path=save_path
        )
        return fig
    
    def _plot_rolling_metric(
        self,
        features: pd.DataFrame,
        save_dir: str,
        **kwargs
    ) -> plt.Figure:
        """Plot rolling metric"""
        metric_name = kwargs.get('metric', 'Volatility')
        
        if metric_name not in features.columns:
            raise ValueError(f"Metric '{metric_name}' not found in features")
        
        title = kwargs.get('title', f'{metric_name} Over Time')
        save_path = kwargs.get('save_path', f'{save_dir}/{metric_name.lower()}.png')
        
        fig = self.plotter.plot_rolling_metric(
            features[metric_name],
            title=title,
            ylabel=metric_name,
            save_path=save_path
        )
        return fig
    
    def create_dashboard(
        self,
        data: pd.DataFrame,
        features: pd.DataFrame,
        signals: pd.Series,
        metrics: Dict,
        save_dir: str = './logs'
    ) -> Dict:
        """
        Create a comprehensive dashboard with multiple plots
        
        Args:
            data: DataFrame with price data
            features: DataFrame with features
            signals: Series with signals
            metrics: Dictionary with performance metrics
            save_dir: Directory to save plots
        
        Returns:
            Dictionary with status and list of created plots
        """
        try:
            plots = []
            
            # Price with indicators
            result = self.execute(
                data, features, signals,
                plot_type='indicators',
                save_dir=save_dir,
                indicators=['SMA_20', 'SMA_50']
            )
            if result['status'] == 'success':
                plots.append('price_with_indicators.png')
            
            # Strategy signals
            result = self.execute(
                data, features, signals,
                plot_type='strategy',
                save_dir=save_dir
            )
            if result['status'] == 'success':
                plots.append('strategy_signals.png')
            
            # Returns analysis
            result = self.execute(
                data, features, signals,
                plot_type='returns',
                save_dir=save_dir
            )
            if result['status'] == 'success':
                plots.append('returns_analysis.png')
            
            # Volatility
            if 'Volatility' in features.columns:
                result = self.execute(
                    data, features, signals,
                    plot_type='rolling_metric',
                    save_dir=save_dir,
                    metric='Volatility'
                )
                if result['status'] == 'success':
                    plots.append('volatility.png')
            
            logger.info(f"{self.name} created dashboard with {len(plots)} plots")
            
            return {
                'status': 'success',
                'agent': self.name,
                'plots': plots,
                'save_dir': save_dir,
                'message': f"Created dashboard with {len(plots)} visualizations"
            }
            
        except Exception as e:
            logger.error(f"Error creating dashboard: {str(e)}")
            return {
                'status': 'error',
                'agent': self.name,
                'message': f"Error: {str(e)}"
            }
