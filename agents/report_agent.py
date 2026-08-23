"""
Report Generation Agent
Produces structured summaries and findings from analysis results
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from typing import Dict, List, Optional
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class ReportAgent:
    """
    Agent responsible for generating reports and summaries
    """
    
    def __init__(self):
        self.name = "Report Generation Agent"
        logger.info(f"{self.name} initialized")
    
    def execute(
        self,
        ticker: str,
        data_metadata: Dict,
        features_metadata: Dict,
        analysis_results: Dict,
        **kwargs
    ) -> Dict:
        """
        Execute report generation task
        
        Args:
            ticker: Stock/ETF ticker symbol
            data_metadata: Metadata from Data Agent
            features_metadata: Metadata from Feature Agent
            analysis_results: Results from Analysis Agent
            **kwargs: Additional parameters
        
        Returns:
            Dictionary with status and report content
        """
        logger.info(f"{self.name} generating report for {ticker}")
        
        try:
            report = self._generate_report(
                ticker,
                data_metadata,
                features_metadata,
                analysis_results,
                **kwargs
            )
            
            # Save report if requested
            save_path = kwargs.get('save_path')
            if save_path:
                with open(save_path, 'w') as f:
                    f.write(report)
                logger.info(f"Saved report to {save_path}")
            
            return {
                'status': 'success',
                'agent': self.name,
                'report': report,
                'message': f"Generated report for {ticker}"
            }
            
        except Exception as e:
            logger.error(f"{self.name} failed: {str(e)}")
            return {
                'status': 'error',
                'agent': self.name,
                'report': None,
                'message': f"Error generating report: {str(e)}"
            }
    
    def _generate_report(
        self,
        ticker: str,
        data_metadata: Dict,
        features_metadata: Dict,
        analysis_results: Dict,
        **kwargs
    ) -> str:
        """Generate formatted report"""
        
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append(f"QUANT RESEARCH REPORT: {ticker}")
        report_lines.append("=" * 80)
        report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")
        
        # Executive Summary
        report_lines.append("EXECUTIVE SUMMARY")
        report_lines.append("-" * 80)
        metrics = analysis_results.get('metrics', {})
        strategy = analysis_results.get('strategy', 'Unknown')
        
        summary = self._generate_summary(ticker, strategy, metrics)
        report_lines.append(summary)
        report_lines.append("")
        
        # Data Summary
        report_lines.append("DATA SUMMARY")
        report_lines.append("-" * 80)
        report_lines.append(f"Ticker: {ticker}")
        if 'ticker_info' in data_metadata and data_metadata['ticker_info']:
            info = data_metadata['ticker_info']
            report_lines.append(f"Name: {info.get('name', 'N/A')}")
            report_lines.append(f"Sector: {info.get('sector', 'N/A')}")
        report_lines.append(f"Date Range: {data_metadata.get('start_date')} to {data_metadata.get('end_date')}")
        report_lines.append(f"Total Trading Days: {data_metadata.get('num_rows', 'N/A')}")
        report_lines.append("")
        
        # Feature Engineering Summary
        report_lines.append("FEATURE ENGINEERING")
        report_lines.append("-" * 80)
        computed_features = features_metadata.get('computed_features', [])
        report_lines.append(f"Number of Features Computed: {len(computed_features)}")
        report_lines.append(f"Features: {', '.join(computed_features)}")
        report_lines.append("")
        
        # Strategy Analysis
        report_lines.append("STRATEGY ANALYSIS")
        report_lines.append("-" * 80)
        report_lines.append(f"Strategy Type: {strategy.upper()}")
        report_lines.append("")
        
        # Performance Metrics
        report_lines.append("PERFORMANCE METRICS")
        report_lines.append("-" * 80)
        report_lines.append(f"Total Return: {metrics.get('total_return', 0):.2%}")
        report_lines.append(f"Annualized Return: {metrics.get('annualized_return', 0):.2%}")
        report_lines.append(f"Volatility (Annualized): {metrics.get('volatility', 0):.2%}")
        report_lines.append(f"Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.2f}")
        report_lines.append(f"Maximum Drawdown: {metrics.get('max_drawdown', 0):.2%}")
        report_lines.append(f"Benchmark Return: {metrics.get('benchmark_total_return', 0):.2%}")
        report_lines.append(f"Annualized Alpha: {metrics.get('annualized_alpha', 0):.2%}")
        report_lines.append(f"Trading Costs: {metrics.get('total_cost', 0):.2%}")
        report_lines.append(
            f"Return t-test p-value: {metrics.get('return_p_value', 1):.4f} "
            f"(5% significant: {metrics.get('statistically_significant_5pct', False)})"
        )
        report_lines.append("")
        
        # Trading Statistics
        report_lines.append("TRADING STATISTICS")
        report_lines.append("-" * 80)
        report_lines.append(f"Completed Trades: {metrics.get('num_trades', 0)}")
        report_lines.append(f"Buy Signals: {metrics.get('num_buy_signals', 0)}")
        report_lines.append(f"Sell Signals: {metrics.get('num_sell_signals', 0)}")
        report_lines.append(f"Win Rate: {metrics.get('win_rate', 0):.2%}")
        report_lines.append(f"Average Completed-Trade Return: {metrics.get('average_trade_return', 0):.2%}")
        report_lines.append("")
        
        # Key Findings
        report_lines.append("KEY FINDINGS")
        report_lines.append("-" * 80)
        findings = self._generate_findings(strategy, metrics)
        for finding in findings:
            report_lines.append(f"• {finding}")
        report_lines.append("")
        
        # Interpretation
        report_lines.append("INTERPRETATION")
        report_lines.append("-" * 80)
        interpretation = self._generate_interpretation(strategy, metrics)
        report_lines.append(interpretation)
        report_lines.append("")
        
        # Next Steps
        report_lines.append("RECOMMENDED NEXT STEPS")
        report_lines.append("-" * 80)
        next_steps = self._generate_next_steps(strategy, metrics)
        for i, step in enumerate(next_steps, 1):
            report_lines.append(f"{i}. {step}")
        report_lines.append("")
        
        report_lines.append("=" * 80)
        report_lines.append("END OF REPORT")
        report_lines.append("=" * 80)
        
        return "\n".join(report_lines)
    
    def _generate_summary(self, ticker: str, strategy: str, metrics: Dict) -> str:
        """Generate executive summary"""
        sharpe = metrics.get('sharpe_ratio', 0)
        total_return = metrics.get('total_return', 0)
        
        if sharpe > 1.0 and total_return > 0:
            assessment = "PROMISING - The strategy shows strong risk-adjusted returns."
        elif sharpe > 0.5 and total_return > 0:
            assessment = "MODERATE - The strategy shows acceptable performance but could be improved."
        elif total_return > 0:
            assessment = "WEAK - Positive returns but poor risk-adjusted performance."
        else:
            assessment = "UNPROMISING - The strategy shows negative returns."
        
        summary = (
            f"Analysis of {ticker} using {strategy.upper()} strategy. "
            f"Assessment: {assessment} "
            f"Sharpe Ratio: {sharpe:.2f}, Total Return: {total_return:.2%}."
        )
        
        return summary
    
    def _generate_findings(self, strategy: str, metrics: Dict) -> List[str]:
        """Generate key findings"""
        findings = []
        
        # Return findings
        total_return = metrics.get('total_return', 0)
        if total_return > 0:
            findings.append(f"Strategy generated positive total return of {total_return:.2%}")
        else:
            findings.append(f"Strategy resulted in negative return of {total_return:.2%}")
        
        # Sharpe ratio findings
        sharpe = metrics.get('sharpe_ratio', 0)
        if sharpe > 1.0:
            findings.append(f"Excellent risk-adjusted returns with Sharpe ratio of {sharpe:.2f}")
        elif sharpe > 0.5:
            findings.append(f"Moderate risk-adjusted returns with Sharpe ratio of {sharpe:.2f}")
        else:
            findings.append(f"Poor risk-adjusted returns with Sharpe ratio of {sharpe:.2f}")
        
        # Drawdown findings
        max_dd = metrics.get('max_drawdown', 0)
        if abs(max_dd) > 0.20:
            findings.append(f"Significant drawdown risk observed: {max_dd:.2%}")
        else:
            findings.append(f"Controlled drawdown: {max_dd:.2%}")
        
        # Win rate findings
        win_rate = metrics.get('win_rate', 0)
        if win_rate > 0.55:
            findings.append(f"Strong win rate of {win_rate:.2%}")
        elif win_rate > 0.45:
            findings.append(f"Balanced win rate of {win_rate:.2%}")
        else:
            findings.append(f"Low win rate of {win_rate:.2%} suggests strategy refinement needed")

        alpha = metrics.get('annualized_alpha', 0)
        findings.append(f"Annualized return versus buy-and-hold: {alpha:+.2%}")

        p_value = metrics.get('return_p_value', 1)
        if p_value < 0.05:
            findings.append(f"Mean daily return is significant at 5% (p={p_value:.4f})")
        else:
            findings.append(f"No 5% statistical significance in mean daily return (p={p_value:.4f})")
        
        return findings
    
    def _generate_interpretation(self, strategy: str, metrics: Dict) -> str:
        """Generate interpretation"""
        sharpe = metrics.get('sharpe_ratio', 0)
        total_return = metrics.get('total_return', 0)
        volatility = metrics.get('volatility', 0)
        
        interpretation = (
            f"The {strategy} strategy "
        )
        
        if sharpe > 1.0 and total_return > 0:
            interpretation += (
                "demonstrates strong performance with good risk-adjusted returns. "
                "The positive Sharpe ratio indicates the strategy effectively manages risk "
                "relative to returns. This signal appears promising for further development."
            )
        elif sharpe > 0 and total_return > 0:
            interpretation += (
                "shows positive but moderate performance. While the strategy generates returns, "
                "the risk-adjusted performance could be improved. Consider parameter optimization "
                "or risk management enhancements."
            )
        else:
            interpretation += (
                "does not appear effective in the current configuration. "
                "The negative or low Sharpe ratio suggests the strategy may not adequately "
                "compensate for the risk taken. Significant revisions or alternative approaches "
                "should be considered."
            )
        
        return interpretation
    
    def _generate_next_steps(self, strategy: str, metrics: Dict) -> List[str]:
        """Generate recommended next steps"""
        steps = []
        
        sharpe = metrics.get('sharpe_ratio', 0)
        
        if sharpe > 1.0:
            steps.append("Perform robustness testing across different time periods")
            steps.append("Test strategy on related instruments or asset classes")
            steps.append("Stress-test transaction-cost and slippage assumptions")
            steps.append("Consider position sizing and portfolio construction")
        elif sharpe > 0:
            steps.append("Optimize strategy parameters for better risk-adjusted returns")
            steps.append("Explore additional filters or confirmation signals")
            steps.append("Analyze individual trades to identify improvement opportunities")
            steps.append("Test on out-of-sample data to validate findings")
        else:
            steps.append("Re-evaluate strategy logic and assumptions")
            steps.append("Explore alternative signal generation methods")
            steps.append("Conduct detailed analysis of losing trades")
            steps.append("Consider combining with other complementary strategies")
        
        # Always add these
        steps.append("Monitor strategy performance in live paper trading")
        steps.append("Document findings and maintain research log")
        
        return steps
    
    def generate_comparison_report(
        self,
        ticker: str,
        comparison_results: Dict,
        **kwargs
    ) -> Dict:
        """
        Generate comparison report for multiple strategies
        
        Args:
            ticker: Stock/ETF ticker
            comparison_results: Results from comparing strategies
            **kwargs: Additional parameters
        
        Returns:
            Dictionary with report
        """
        try:
            report_lines = []
            report_lines.append("=" * 80)
            report_lines.append(f"STRATEGY COMPARISON REPORT: {ticker}")
            report_lines.append("=" * 80)
            report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            report_lines.append("")
            
            results = comparison_results.get('results', {})
            best_strategy = comparison_results.get('best_strategy', 'Unknown')
            
            report_lines.append(f"BEST STRATEGY: {best_strategy.upper()}")
            report_lines.append("")
            
            report_lines.append("STRATEGY COMPARISON")
            report_lines.append("-" * 80)
            report_lines.append(f"{'Strategy':<20} {'Return':<12} {'Sharpe':<10} {'Max DD':<12} {'Win Rate':<10}")
            report_lines.append("-" * 80)
            
            for strategy_name, metrics in results.items():
                report_lines.append(
                    f"{strategy_name:<20} "
                    f"{metrics.get('total_return', 0):>10.2%}  "
                    f"{metrics.get('sharpe_ratio', 0):>8.2f}  "
                    f"{metrics.get('max_drawdown', 0):>10.2%}  "
                    f"{metrics.get('win_rate', 0):>8.2%}"
                )
            
            report_lines.append("")
            report_lines.append("=" * 80)
            
            report = "\n".join(report_lines)
            
            return {
                'status': 'success',
                'agent': self.name,
                'report': report,
                'message': f"Generated comparison report"
            }
            
        except Exception as e:
            logger.error(f"Error generating comparison report: {str(e)}")
            return {
                'status': 'error',
                'agent': self.name,
                'message': f"Error: {str(e)}"
            }
