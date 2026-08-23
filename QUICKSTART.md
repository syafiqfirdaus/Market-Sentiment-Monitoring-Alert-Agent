# Quick Start Guide

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Test installation
python test_installation.py

# Launch the web dashboard
streamlit run dashboard.py
```

## Basic Usage

```python
from agents.main_agent import MainAgent

# Initialize agent
agent = MainAgent()

# Run analysis
results = agent.analyze(
    ticker='SPY',
    strategy='momentum',
    period='1y'
)

# Print report
print(results['report'])
```

## Available Strategies

1. **momentum** - Buy assets with positive momentum
2. **mean_reversion** - Trade based on Z-score deviations
3. **sma_crossover** - Simple moving average crossover
4. **rsi** - RSI-based overbought/oversold signals
5. **breakout** - Bollinger Bands breakout strategy

## Key Files

- `agents/main_agent.py` - Main orchestrator
- `notebooks/example_usage.py` - Complete examples
- `dashboard.py` - Interactive web interface
- `deployment/kaggle/` - Kaggle deployment package
- `README.md` - Full documentation
- `test_installation.py` - Installation verification

## Quick Examples

### Analyze with Custom Parameters
```python
results = agent.analyze(
    ticker='AAPL',
    strategy='sma_crossover',
    period='2y',
    fast_window=20,
    slow_window=50
)
```

### Compare Strategies
```python
comparison = agent.compare_strategies(
    ticker='SPY',
    strategies=['momentum', 'rsi', 'sma_crossover'],
    period='1y'
)
print(comparison['report'])
```

### Learn Concepts
```python
explanation = agent.explain_concept('sharpe_ratio')
print(explanation)
```

### Optimize a Portfolio

```python
portfolio = agent.optimize_portfolio(
    ['SPY', 'QQQ', 'TLT', 'GLD'],
    objective='max_sharpe',
    max_weight=0.5,
)
print(portfolio['weights'])
```

### Run a Multi-Asset Strategy

```python
result = agent.analyze_multi_asset(
    ['SPY', 'QQQ', 'IWM', 'EFA', 'EEM'],
    lookback=63,
    rebalance_frequency=21,
    top_n=2,
)
```

### Train a Walk-Forward Model

```python
ml_result = agent.analyze_ml('SPY', period='5y')
print(ml_result['metrics'])
```

## Output Location

All outputs are saved to `logs/` directory:
- Charts: `.png` files
- Reports: `.txt` files
- Logs: `.log` files

## Project Structure

```
/
├── agents/              # All agent implementations
├── tools/               # Data loading, indicators, plotting
├── logs/                # Output directory
├── notebooks/           # Example scripts
├── requirements.txt     # Dependencies
└── README.md           # Full documentation
```

## Next Steps

1. Run `python test_installation.py` to verify setup
2. Try `python notebooks/example_usage.py` for full demo
3. Read `README.md` for comprehensive documentation
4. Experiment with different tickers and strategies!

## Support

For issues or questions, check the code documentation or README.md

---

**Happy Quant Research! 📈**
