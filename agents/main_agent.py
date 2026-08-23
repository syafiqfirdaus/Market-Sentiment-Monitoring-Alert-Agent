"""
Main Orchestrator Agent
Coordinates all sub-agents and manages the workflow
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.data_agent import DataAgent
from agents.feature_agent import FeatureAgent
from agents.analysis_agent import AnalysisAgent
from agents.visualization_agent import VisualizationAgent
from agents.report_agent import ReportAgent
from agents.portfolio_agent import PortfolioAgent
from agents.multi_asset_agent import MultiAssetAgent
from agents.ml_agent import MLAgent
from agents.alert_agent import AlertAgent
from tools.market_stream import MarketDataStreamer

import pandas as pd
from typing import Dict, List, Optional, Union
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class MainAgent:
    """
    Main orchestrator agent that coordinates all sub-agents
    """
    
    def __init__(self):
        self.name = "Quant Research Analyst"
        self.data_agent = DataAgent()
        self.feature_agent = FeatureAgent()
        self.analysis_agent = AnalysisAgent()
        self.visualization_agent = VisualizationAgent()
        self.report_agent = ReportAgent()
        self.portfolio_agent = PortfolioAgent()
        self.multi_asset_agent = MultiAssetAgent()
        self.ml_agent = MLAgent()
        self.alert_agent = AlertAgent()
        
        # Session storage
        self.session = {
            'data': None,
            'features': None,
            'signals': None,
            'metrics': None,
            'history': []
        }
        
        logger.info(f"{self.name} initialized with all sub-agents")
    
    def analyze(
        self,
        ticker: Union[str, List[str]],
        strategy: str = 'momentum',
        period: str = '1y',
        features: Optional[List[str]] = None,
        create_visualizations: bool = True,
        generate_report: bool = True,
        save_dir: str = './logs',
        **kwargs
    ) -> Dict:
        """
        Execute full quantitative analysis workflow
        
        Args:
            ticker: Stock/ETF ticker(s) to analyze
            strategy: Trading strategy to evaluate
            period: Time period for analysis
            features: List of features to compute
            create_visualizations: Whether to create plots
            generate_report: Whether to generate report
            save_dir: Directory to save outputs
            **kwargs: Additional parameters for agents
        
        Returns:
            Dictionary with complete analysis results
        """
        logger.info(f"\n{'='*80}")
        logger.info(f"{self.name} starting analysis for {ticker}")
        logger.info(f"Strategy: {strategy}, Period: {period}")
        logger.info(f"{'='*80}\n")
        
        start_time = datetime.now()
        results = {'ticker': ticker, 'strategy': strategy}
        
        try:
            # Step 1: Retrieve Data
            logger.info(f"Step 1: Retrieving data...")
            data_result = self.data_agent.execute(
                tickers=ticker,
                period=period,
                **kwargs
            )
            
            if data_result['status'] != 'success':
                return self._handle_error("Data retrieval failed", data_result)
            
            self.session['data'] = data_result['data']
            results['data_metadata'] = data_result['metadata']
            logger.info(f"✓ Data retrieved: {len(data_result['data'])} rows\n")
            
            # Step 2: Engineer Features
            logger.info(f"Step 2: Computing features...")
            feature_result = self.feature_agent.execute(
                data=data_result['data'],
                features=features,
                **kwargs
            )
            
            if feature_result['status'] != 'success':
                return self._handle_error("Feature engineering failed", feature_result)
            
            self.session['features'] = feature_result['data']
            results['features_metadata'] = feature_result['metadata']
            logger.info(f"✓ Features computed: {feature_result['metadata']['num_features']} features\n")
            
            # Step 3: Analyze Strategy
            logger.info(f"Step 3: Analyzing {strategy} strategy...")
            analysis_result = self.analysis_agent.execute(
                data=data_result['data'],
                features=feature_result['data'],
                strategy=strategy,
                **kwargs
            )
            
            if analysis_result['status'] != 'success':
                return self._handle_error("Strategy analysis failed", analysis_result)
            
            self.session['signals'] = analysis_result['signals']
            self.session['metrics'] = analysis_result['metrics']
            results['analysis'] = analysis_result
            logger.info(f"✓ Analysis complete - Sharpe: {analysis_result['metrics']['sharpe_ratio']:.2f}\n")
            
            # Step 4: Create Visualizations
            if create_visualizations:
                logger.info(f"Step 4: Creating visualizations...")
                viz_result = self.visualization_agent.create_dashboard(
                    data=data_result['data'],
                    features=feature_result['data'],
                    signals=analysis_result['signals'],
                    metrics=analysis_result['metrics'],
                    save_dir=save_dir
                )
                
                if viz_result['status'] == 'success':
                    results['visualizations'] = viz_result
                    logger.info(f"✓ Created {len(viz_result['plots'])} visualizations\n")
                else:
                    logger.warning(f"⚠ Visualization creation had issues\n")
            
            # Step 5: Generate Report
            if generate_report:
                logger.info(f"Step 5: Generating report...")
                report_result = self.report_agent.execute(
                    ticker=ticker if isinstance(ticker, str) else ticker[0],
                    data_metadata=data_result['metadata'],
                    features_metadata=feature_result['metadata'],
                    analysis_results=analysis_result,
                    save_path=f"{save_dir}/report_{ticker}_{strategy}.txt"
                )
                
                if report_result['status'] == 'success':
                    results['report'] = report_result['report']
                    logger.info(f"✓ Report generated\n")
                else:
                    logger.warning(f"⚠ Report generation had issues\n")
            
            # Record execution time
            execution_time = (datetime.now() - start_time).total_seconds()
            results['execution_time'] = execution_time
            results['status'] = 'success'
            
            # Store in session history
            self.session['history'].append({
                'timestamp': start_time,
                'ticker': ticker,
                'strategy': strategy,
                'results': results
            })
            
            logger.info(f"\n{'='*80}")
            logger.info(f"{self.name} analysis complete!")
            logger.info(f"Execution time: {execution_time:.2f} seconds")
            logger.info(f"{'='*80}\n")
            
            return results
            
        except Exception as e:
            logger.error(f"Unexpected error in main workflow: {str(e)}")
            return self._handle_error("Workflow error", {'message': str(e)})
    
    def compare_strategies(
        self,
        ticker: str,
        strategies: List[str],
        period: str = '1y',
        features: Optional[List[str]] = None,
        **kwargs
    ) -> Dict:
        """
        Compare multiple strategies for a ticker
        
        Args:
            ticker: Stock/ETF ticker
            strategies: List of strategies to compare
            period: Time period
            features: Features to compute
            **kwargs: Additional parameters
        
        Returns:
            Dictionary with comparison results
        """
        logger.info(f"\n{'='*80}")
        logger.info(f"{self.name} comparing {len(strategies)} strategies for {ticker}")
        logger.info(f"{'='*80}\n")
        
        try:
            # Get data and features once
            data_result = self.data_agent.execute(tickers=ticker, period=period, **kwargs)
            if data_result['status'] != 'success':
                return self._handle_error("Data retrieval failed", data_result)
            
            feature_result = self.feature_agent.execute(
                data=data_result['data'],
                features=features or ['returns', 'volatility', 'sma', 'momentum', 'rsi', 'z_score', 'bollinger'],
                **kwargs
            )
            if feature_result['status'] != 'success':
                return self._handle_error("Feature engineering failed", feature_result)
            
            # Compare strategies
            comparison_result = self.analysis_agent.compare_strategies(
                data=data_result['data'],
                features=feature_result['data'],
                strategies=strategies,
                **kwargs
            )
            
            if comparison_result['status'] != 'success':
                return self._handle_error("Comparison failed", comparison_result)
            
            # Generate comparison report
            report_result = self.report_agent.generate_comparison_report(
                ticker=ticker,
                comparison_results=comparison_result
            )
            
            results = {
                'status': 'success',
                'ticker': ticker,
                'comparison': comparison_result,
                'report': report_result.get('report'),
                'message': f"Compared {len(strategies)} strategies"
            }
            
            logger.info(f"\n✓ Comparison complete")
            logger.info(f"Best strategy: {comparison_result['best_strategy']} "
                       f"(Sharpe: {comparison_result['best_sharpe']:.2f})\n")
            
            return results
            
        except Exception as e:
            logger.error(f"Error in strategy comparison: {str(e)}")
            return self._handle_error("Comparison error", {'message': str(e)})
    
    def optimize_portfolio(
        self,
        tickers: List[str],
        period: str = '2y',
        objective: str = 'max_sharpe',
        **kwargs
    ) -> Dict:
        """Download a universe and produce a constrained long-only allocation."""
        data_result = self.data_agent.execute(tickers=tickers, period=period)
        if data_result['status'] != 'success':
            return self._handle_error("Portfolio data retrieval failed", data_result)
        return self.portfolio_agent.execute(
            data_result['data'], objective=objective, **kwargs
        )

    def analyze_multi_asset(
        self,
        tickers: List[str],
        period: str = '2y',
        **kwargs
    ) -> Dict:
        """Run a cross-sectional momentum backtest for an asset universe."""
        data_result = self.data_agent.execute(tickers=tickers, period=period)
        if data_result['status'] != 'success':
            return self._handle_error("Multi-asset data retrieval failed", data_result)
        return self.multi_asset_agent.execute(data_result['data'], **kwargs)

    def analyze_ml(
        self,
        ticker: str,
        period: str = '5y',
        **kwargs
    ) -> Dict:
        """Train and evaluate a walk-forward machine-learning signal."""
        data_result = self.data_agent.execute(tickers=ticker, period=period)
        if data_result['status'] != 'success':
            return self._handle_error("ML data retrieval failed", data_result)
        return self.ml_agent.execute(data_result['data'], **kwargs)

    def monitor_market(
        self,
        tickers: List[str],
        rules: List[Dict],
        notifiers=None,
        interval: str = '1m',
        poll_seconds: float = 60.0,
        max_updates: Optional[int] = None,
    ) -> List[Dict]:
        """Poll live quotes, evaluate rules, and send notifications."""
        streamer = MarketDataStreamer(tickers=tickers, interval=interval)
        return self.alert_agent.monitor(
            streamer,
            rules,
            notifiers=notifiers,
            poll_seconds=poll_seconds,
            max_updates=max_updates,
        )

    def explain_concept(self, concept: str) -> str:
        """
        Explain a quantitative finance concept
        
        Args:
            concept: Concept to explain
        
        Returns:
            Explanation string
        """
        explanations = {
            'sharpe_ratio': (
                "Sharpe Ratio measures risk-adjusted returns. It's calculated as "
                "(Return - Risk-Free Rate) / Standard Deviation. "
                "A higher Sharpe ratio indicates better risk-adjusted performance. "
                "Generally: >1 is good, >2 is very good, >3 is excellent."
            ),
            'momentum': (
                "Momentum strategy buys assets that have performed well recently "
                "and sells those that have performed poorly. Based on the tendency "
                "of winning stocks to continue winning and losing stocks to continue losing."
            ),
            'mean_reversion': (
                "Mean reversion strategy assumes prices will revert to their average. "
                "When prices deviate significantly (measured by z-score), traders "
                "bet on a return to the mean. Buy when oversold, sell when overbought."
            ),
            'volatility': (
                "Volatility measures price fluctuation. Higher volatility means higher risk "
                "but also potential for higher returns. Calculated as standard deviation "
                "of returns, typically annualized by multiplying by sqrt(252)."
            ),
            'max_drawdown': (
                "Maximum Drawdown is the largest peak-to-trough decline. "
                "It measures the worst loss an investor would have experienced. "
                "Lower (less negative) is better as it indicates less downside risk."
            )
        }
        
        return explanations.get(concept.lower(), f"No explanation available for '{concept}'")
    
    def get_session_summary(self) -> Dict:
        """
        Get summary of current session
        
        Returns:
            Dictionary with session information
        """
        return {
            'num_analyses': len(self.session['history']),
            'has_data': self.session['data'] is not None,
            'has_features': self.session['features'] is not None,
            'has_signals': self.session['signals'] is not None,
            'history': [
                {
                    'timestamp': h['timestamp'].strftime('%Y-%m-%d %H:%M:%S'),
                    'ticker': h['ticker'],
                    'strategy': h['strategy']
                }
                for h in self.session['history']
            ]
        }
    
    def clear_session(self):
        """Clear session data"""
        self.session = {
            'data': None,
            'features': None,
            'signals': None,
            'metrics': None,
            'history': []
        }
        logger.info("Session cleared")
    
    def _handle_error(self, error_type: str, error_data: Dict) -> Dict:
        """Handle errors consistently"""
        logger.error(f"{error_type}: {error_data.get('message', 'Unknown error')}")
        return {
            'status': 'error',
            'error_type': error_type,
            'message': error_data.get('message', 'Unknown error'),
            'details': error_data
        }
