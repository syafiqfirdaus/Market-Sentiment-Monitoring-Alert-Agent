# Market Sentiment Monitoring & Alert Agent

A multi-agent quantitative research system for analyzing stocks and ETFs. This system implements a modular architecture with specialized agents for data retrieval, feature engineering, strategy analysis, visualization, and reporting.

## Architecture

The system follows a **multi-agent architecture** with the following components:

### Main Agent: Quant Research Analyst
Coordinates all sub-agents and manages the complete workflow.

### Sub-Agents

1. **Data Retrieval Agent**
   - Downloads price data from Yahoo Finance
   - Cleans and standardizes data
   - Retrieves ticker metadata

2. **Feature Engineering Agent**
   - Computes technical indicators
   - Calculates returns, volatility, moving averages
   - Generates momentum, RSI, MACD, Z-scores, Bollinger Bands

3. **Analysis Agent**
   - Implements trading strategies
   - Evaluates signals and performance metrics
   - Supports: Momentum, Mean Reversion, SMA Crossover, RSI, Breakout

4. **Visualization Agent**
   - Creates price charts with indicators
   - Plots strategy signals
   - Generates dashboards with multiple visualizations

5. **Report Generation Agent**
   - Produces structured analysis reports
   - Provides key findings and interpretations
   - Recommends next steps

## Features

✅ **Easy to Use**: Simple API for running complete analyses  
✅ **Multiple Strategies**: Momentum, mean reversion, RSI, SMA crossover, breakout  
✅ **Comprehensive Metrics**: Sharpe ratio, returns, volatility, drawdown, win rate  
✅ **Visual Analytics**: Automated chart generation and dashboards  
✅ **Detailed Reports**: Structured summaries with interpretations  
✅ **Session Management**: Store and retrieve analysis history  
✅ **Beginner Friendly**: Explanations of quant concepts built-in  

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. Clone or download this repository

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start

### Basic Analysis

```python
from agents.main_agent import MainAgent
from utils import setup_logging

# Setup logging
setup_logging()

# Initialize the main agent
agent = MainAgent()

# Analyze a stock with momentum strategy
results = agent.analyze(
    ticker='SPY',
    strategy='momentum',
    period='1y'
)

# Print the report
print(results['report'])
```

### Compare Multiple Strategies

```python
# Compare different strategies
comparison = agent.compare_strategies(
    ticker='SPY',
    strategies=['momentum', 'mean_reversion', 'rsi', 'sma_crossover'],
    period='1y'
)

print(comparison['report'])
```

### Custom Analysis

```python
# Run analysis with custom parameters
results = agent.analyze(
    ticker='AAPL',
    strategy='sma_crossover',
    period='2y',
    features=['returns', 'volatility', 'sma', 'rsi'],
    sma_windows=[20, 50, 200],  # Custom SMA windows
    fast_window=20,              # SMA crossover parameters
    slow_window=50,
    save_dir='./results'
)
```

## Supported Strategies

### 1. Momentum
Buys assets with positive momentum, sells those with negative momentum.
```python
results = agent.analyze(ticker='SPY', strategy='momentum')
```

### 2. Mean Reversion
Uses Z-scores to identify overbought/oversold conditions.
```python
results = agent.analyze(
    ticker='SPY', 
    strategy='mean_reversion',
    entry_threshold=2.0,
    exit_threshold=0.5  # Close after the Z-score re-enters this band
)
```

### 3. SMA Crossover
Trades based on moving average crossovers.
```python
results = agent.analyze(
    ticker='SPY',
    strategy='sma_crossover',
    fast_window=20,
    slow_window=50
)
```

### 4. RSI Strategy
Uses Relative Strength Index for overbought/oversold signals.
```python
results = agent.analyze(
    ticker='SPY',
    strategy='rsi',
    rsi_oversold=30,
    rsi_overbought=70
)
```

### 5. Breakout Strategy
Trades breakouts using Bollinger Bands.
```python
results = agent.analyze(
    ticker='SPY',
    strategy='breakout',
    bb_window=20,
    bb_std=2.0
)
```

## Available Features

The Feature Engineering Agent supports:

- **returns**: Daily returns
- **log_returns**: Logarithmic returns
- **volatility**: Rolling volatility (annualized)
- **sma**: Simple Moving Averages
- **ema**: Exponential Moving Averages
- **rsi**: Relative Strength Index
- **macd**: Moving Average Convergence Divergence
- **z_score**: Rolling Z-score for mean reversion
- **bollinger**: Bollinger Bands
- **momentum**: 12-1 month momentum

## Research Validation

Backtests delay signals by one period to prevent same-period look-ahead. Realistic
execution assumptions can be supplied in basis points:

```python
results = agent.analyze(
    ticker='SPY',
    strategy='momentum',
    transaction_cost_bps=5,
    slippage_bps=3,
    risk_free_rate=0.04,
)
```

Parameter selection should be performed out of sample. The analysis agent provides
a rolling walk-forward procedure that selects the best training-window Sharpe ratio
and evaluates only the subsequent unseen window:

```python
walk_forward = agent.analysis_agent.walk_forward(
    data=agent.session['data'],
    features=agent.session['features'],
    strategy='mean_reversion',
    parameter_grid=[
        {'entry_threshold': 1.5, 'exit_threshold': 0.25},
        {'entry_threshold': 2.0, 'exit_threshold': 0.5},
        {'entry_threshold': 2.5, 'exit_threshold': 0.75},
    ],
    train_size=252,
    test_size=63,
    transaction_cost_bps=5,
    slippage_bps=3,
)
```

This is a research baseline rather than evidence that a strategy will generalize.
The reported t-test tests whether mean daily strategy return differs from zero; it
does not correct for trying many strategies or parameters.

## Performance Metrics

The system computes comprehensive performance metrics:

- **Total Return**: Cumulative strategy return
- **Annualized Return**: Annualized performance
- **Volatility**: Annualized standard deviation
- **Sharpe Ratio**: Risk-adjusted returns
- **Maximum Drawdown**: Largest peak-to-trough decline
- **Benchmark Return / Alpha**: Comparison with buy-and-hold over the same dates
- **Trading Costs and Turnover**: Costs charged whenever the executed position changes
- **Win Rate**: Percentage of profitable completed position episodes
- **Number of Trades**: Completed position episodes; an open final position is excluded
- **Return t-statistic / p-value**: Baseline statistical-significance check

## Output Files

Analysis outputs are saved to the `logs/` directory by default:

- `price_with_indicators.png`: Price chart with technical indicators
- `strategy_signals.png`: Trading signals on price chart
- `returns_analysis.png`: Returns distribution and Q-Q plot
- `volatility.png`: Rolling volatility chart
- `report_[ticker]_[strategy].txt`: Detailed text report

## Project Structure

```
/quant-agent
│
├── agents/
│   ├── __init__.py
│   ├── main_agent.py          # Main orchestrator
│   ├── data_agent.py          # Data retrieval
│   ├── feature_agent.py       # Feature engineering
│   ├── analysis_agent.py      # Strategy analysis
│   ├── visualization_agent.py # Plotting
│   └── report_agent.py        # Report generation
│
├── tools/
│   ├── __init__.py
│   ├── data_loader.py         # Yahoo Finance integration
│   ├── indicators.py          # Technical indicators
│   └── plotting.py            # Visualization tools
│
├── logs/                       # Output directory
├── notebooks/                  # Example notebooks
├── tests/                      # Unit tests
├── utils.py                    # Utility functions
├── requirements.txt            # Dependencies
└── README.md                   # This file
```

## Advanced Usage

### Session Management

```python
# View session history
summary = agent.get_session_summary()
print(summary)

# Clear session data
agent.clear_session()
```

### Concept Explanations

```python
# Get explanation of quant concepts
explanation = agent.explain_concept('sharpe_ratio')
print(explanation)
```

### Individual Agent Usage

```python
# Use agents independently
from agents.data_agent import DataAgent
from agents.feature_agent import FeatureAgent

data_agent = DataAgent()
feature_agent = FeatureAgent()

# Get data
data_result = data_agent.execute(tickers='SPY', period='1y')

# Compute features
features = feature_agent.execute(
    data=data_result['data'],
    features=['returns', 'volatility', 'rsi']
)
```

## Beginner-Friendly Tasks

The system supports common beginner quantitative tasks:

- ✅ Single-asset exploratory data analysis
- ✅ ETF comparison
- ✅ Basic risk-return summary
- ✅ Correlation matrix and heatmap
- ✅ Signal backtesting (SMA, momentum, RSI, mean reversion)

## Observability

The system includes comprehensive logging:

- Agent decisions and actions
- Execution time tracking
- Error handling and reporting
- Session history

Logs are saved to `logs/agent_run_[timestamp].log`

## Future Enhancements

- [ ] Portfolio optimization
- [ ] Multi-asset strategies
- [ ] Machine learning integration
- [ ] Real-time data streaming
- [ ] Alert notifications
- [ ] Web dashboard interface
- [ ] Deployment on Kaggle Notebooks

## Contributing

This is a beginner-focused research tool. Contributions welcome!

### Contributors

- [Syafiq Firdaus](https://github.com/syafiqfirdaus) — creator and maintainer
- [Codex AI](https://openai.com/codex/) — quantitative validation, tests, and repository hygiene

## License

This project is open source and available for educational purposes.

## Disclaimer

This tool is for educational and research purposes only. It should not be used for actual trading without proper validation and risk management. Past performance does not guarantee future results.

## Support

For questions or issues, please refer to the code documentation or create an issue in the repository.

---

**Built with**: Python, pandas, yfinance, matplotlib, seaborn

**Agent Architecture**: Multi-agent system with specialized sub-agents

**Target Users**: Beginner quant researchers, finance students, retail traders
