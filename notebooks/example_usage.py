"""
Example Usage of the Quant Research Agent System
This script demonstrates how to use the multi-agent system for quantitative analysis
"""

import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.main_agent import MainAgent
from utils import setup_logging

# Setup logging
logger = setup_logging()

print("="*80)
print("QUANT RESEARCH AGENT - EXAMPLE USAGE")
print("="*80)
print()

# Initialize the main agent
print("Initializing Quant Research Agent...")
agent = MainAgent()
print("✓ Agent initialized\n")

# ============================================================================
# EXAMPLE 1: Basic Analysis with Momentum Strategy
# ============================================================================
print("\n" + "="*80)
print("EXAMPLE 1: Analyze SPY with Momentum Strategy")
print("="*80)

results = agent.analyze(
    ticker='SPY',
    strategy='momentum',
    period='1y',
    create_visualizations=True,
    generate_report=True
)

if results['status'] == 'success':
    print("\n✓ Analysis Complete!")
    print(f"Sharpe Ratio: {results['analysis']['metrics']['sharpe_ratio']:.2f}")
    print(f"Total Return: {results['analysis']['metrics']['total_return']:.2%}")
    print(f"Execution Time: {results['execution_time']:.2f}s")
    print(f"\nReport saved to: logs/report_SPY_momentum.txt")
else:
    print(f"\n✗ Analysis failed: {results['message']}")

# ============================================================================
# EXAMPLE 2: Custom Analysis with SMA Crossover
# ============================================================================
print("\n" + "="*80)
print("EXAMPLE 2: Analyze AAPL with SMA Crossover Strategy")
print("="*80)

results = agent.analyze(
    ticker='AAPL',
    strategy='sma_crossover',
    period='2y',
    features=['returns', 'volatility', 'sma'],
    sma_windows=[20, 50, 200],  # Custom SMA windows
    fast_window=20,              # Crossover parameters
    slow_window=50,
    create_visualizations=True,
    generate_report=True
)

if results['status'] == 'success':
    metrics = results['analysis']['metrics']
    print("\n✓ Analysis Complete!")
    print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
    print(f"Total Return: {metrics['total_return']:.2%}")
    print(f"Max Drawdown: {metrics['max_drawdown']:.2%}")
    print(f"Win Rate: {metrics['win_rate']:.2%}")

# ============================================================================
# EXAMPLE 3: Compare Multiple Strategies
# ============================================================================
print("\n" + "="*80)
print("EXAMPLE 3: Compare Strategies for SPY")
print("="*80)

strategies_to_compare = [
    'momentum',
    'mean_reversion',
    'rsi',
    'sma_crossover'
]

comparison = agent.compare_strategies(
    ticker='SPY',
    strategies=strategies_to_compare,
    period='1y'
)

if comparison['status'] == 'success':
    print("\n✓ Comparison Complete!")
    print(f"Best Strategy: {comparison['comparison']['best_strategy']}")
    print(f"Best Sharpe: {comparison['comparison']['best_sharpe']:.2f}")
    print("\nComparison Report:")
    print(comparison['report'])

# ============================================================================
# EXAMPLE 4: Mean Reversion Strategy with Custom Parameters
# ============================================================================
print("\n" + "="*80)
print("EXAMPLE 4: Mean Reversion Strategy on QQQ")
print("="*80)

results = agent.analyze(
    ticker='QQQ',
    strategy='mean_reversion',
    period='1y',
    features=['returns', 'volatility', 'z_score'],
    z_score_window=20,
    entry_threshold=2.0,    # Enter when |z-score| > 2
    exit_threshold=0.5,     # Exit when |z-score| < 0.5
    create_visualizations=True,
    generate_report=True
)

if results['status'] == 'success':
    print("\n✓ Analysis Complete!")
    print(f"Strategy: Mean Reversion")
    print(f"Sharpe Ratio: {results['analysis']['metrics']['sharpe_ratio']:.2f}")

# ============================================================================
# EXAMPLE 5: RSI Strategy
# ============================================================================
print("\n" + "="*80)
print("EXAMPLE 5: RSI Strategy on TSLA")
print("="*80)

results = agent.analyze(
    ticker='TSLA',
    strategy='rsi',
    period='1y',
    features=['returns', 'volatility', 'rsi'],
    rsi_period=14,
    rsi_oversold=30,
    rsi_overbought=70,
    create_visualizations=True,
    generate_report=True
)

if results['status'] == 'success':
    print("\n✓ Analysis Complete!")
    print(f"Sharpe Ratio: {results['analysis']['metrics']['sharpe_ratio']:.2f}")
    print(f"Number of Trades: {results['analysis']['metrics']['num_trades']}")

# ============================================================================
# EXAMPLE 6: Explain Concepts
# ============================================================================
print("\n" + "="*80)
print("EXAMPLE 6: Learn About Quant Concepts")
print("="*80)

concepts = ['sharpe_ratio', 'momentum', 'mean_reversion', 'volatility']

for concept in concepts:
    explanation = agent.explain_concept(concept)
    print(f"\n{concept.upper()}:")
    print(explanation)

# ============================================================================
# EXAMPLE 7: Session Management
# ============================================================================
print("\n" + "="*80)
print("EXAMPLE 7: Session Management")
print("="*80)

# Get session summary
summary = agent.get_session_summary()
print(f"\nSession Summary:")
print(f"Number of analyses: {summary['num_analyses']}")
print(f"Has data: {summary['has_data']}")
print(f"Has features: {summary['has_features']}")

print("\nAnalysis History:")
for item in summary['history']:
    print(f"  - {item['timestamp']}: {item['ticker']} ({item['strategy']})")

# ============================================================================
# EXAMPLE 8: Using Individual Agents
# ============================================================================
print("\n" + "="*80)
print("EXAMPLE 8: Using Individual Agents")
print("="*80)

from agents.data_agent import DataAgent
from agents.feature_agent import FeatureAgent

# Initialize individual agents
data_agent = DataAgent()
feature_agent = FeatureAgent()

# Get data
print("\nFetching data for NVDA...")
data_result = data_agent.execute(tickers='NVDA', period='6mo')

if data_result['status'] == 'success':
    print(f"✓ Retrieved {len(data_result['data'])} rows")
    
    # Compute specific features
    print("\nComputing features...")
    features = feature_agent.execute(
        data=data_result['data'],
        features=['returns', 'volatility', 'rsi', 'macd']
    )
    
    if features['status'] == 'success':
        print(f"✓ Computed {features['metadata']['num_features']} features")
        print(f"Features: {', '.join(features['metadata']['computed_features'])}")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*80)
print("EXAMPLES COMPLETED")
print("="*80)
print("\nThe agent system has demonstrated:")
print("✓ Basic strategy analysis")
print("✓ Custom parameter configuration")
print("✓ Multi-strategy comparison")
print("✓ Various trading strategies (momentum, mean reversion, RSI, etc.)")
print("✓ Concept explanations")
print("✓ Session management")
print("✓ Individual agent usage")
print("\nCheck the 'logs/' directory for generated reports and visualizations!")
print("="*80)
