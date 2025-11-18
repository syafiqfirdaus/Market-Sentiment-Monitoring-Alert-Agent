# Quant Research Assistant Agent — Blueprint (Market Sentiment Monitoring & Alert Agent)

## 1. Overview
A Quant Research Assistant Agent designed for beginners, focusing on ETFs, equities, and simple statistical signals. The agent retrieves market data, analyzes returns, computes correlations, generates simple features, and proposes trading ideas. It also produces visualizations, reports, and explanations.

## 2. Agent Architecture

### **Main Agent: Quant Research Analyst**
- Takes user's quant research question.
- Chooses which sub-agent(s) to activate.
- Coordinates multi-step workflows.

### **Sub-Agents**
1. **Data Retrieval Agent**
   - Downloads price data (Yahoo Finance or Kaggle datasets).
   - Cleans data and returns standardized DataFrame.

2. **Feature Engineering Agent**
   - Computes:
     - Returns
     - Rolling volatility
     - Rolling correlations
     - Moving averages
     - Z‑scores
   - Outputs structured metrics.

3. **Analysis Agent**
   - Tests simple signals:
     - Momentum
     - Mean reversion
     - Breakout
   - Evaluates using:
     - Sharpe ratio
     - Cumulative returns
     - Win/loss ratio

4. **Visualization Agent**
   - Plots price series and indicator lines.
   - Plots rolling metrics or signal-based strategies.

5. **Report Generation Agent**
   - Produces a clean summary:
     - What was analyzed
     - Key findings
     - Whether the signal seems promising
     - Next steps

## 3. Multi-Agent Workflow Design (Sequential Pipeline)
1. User asks for analysis.
2. Main Agent delegates to Data Agent.
3. Data Agent returns cleaned data.
4. Main Agent sends data to Feature Agent.
5. Feature Agent returns engineered features.
6. Main Agent sends features to Analysis Agent.
7. Analysis Agent evaluates a trading rule and returns performance.
8. Visualization Agent generates plots.
9. Report Agent produces final findings.

## 4. Tools and Systems to Include
### **LLM Tools**
- Natural language interpretation.
- Explanation of quant concepts.

### **Custom Tools**
- Python execution tool for computing signals.
- DataLoader tool for ETF/stock retrieval.
- Plotting tool for charts.

### **Sessions & Memory**
- Store previous analyses.
- Allow follow-up tasks like:
  - “Compare today’s results with yesterday’s.”
  - “Add this stock to my watchlist.”

### **State Management**
- Use in-memory session service.
- Store DataFrames or serialized states.

### **Observability**
- Logs: every agent decision
- Metrics: execution time, number of steps
- Tracing: which agent handled which part

### **Agent Evaluation**
- Evaluate:
  - Latency per run
  - Accuracy of feature calculations
  - Stability of execution

### **Optional: A2A Protocol & Deployment**
- Deploy on Kaggle Notebook
- Support REST-like interface using A2A

## 5. Supported Beginner Quant Tasks
- Single-asset exploratory data analysis
- ETF comparison
- Basic risk–return summary
- Correlation matrix + heatmap
- Signal backtesting:
  - SMA crossover
  - Momentum (12-1)
  - RSI
  - Z-score mean reversion

## 6. Sample User Interaction
**User:** "Analyze SPY for momentum and tell me if it's positive this month."

**Main Agent:** Interprets intent → sends to Data Agent → Feature Agent → Analysis Agent → Report Agent.

**Output:**
- Chart
- Momentum signal result
- Interpretation
- Beginner-level explanation

## 7. File Structure Suggestion
```
/quant-agent
│
├── agents/
│   ├── main_agent.py
│   ├── data_agent.py
│   ├── feature_agent.py
│   ├── analysis_agent.py
│   ├── visualization_agent.py
│   └── report_agent.py
│
├── tools/
│   ├── data_loader.py
│   ├── indicators.py
│   └── plotting.py
│
├── logs/
├── notebooks/
├── tests/
└── README.md
```

## 8. Next Steps
1. Define specific agent interfaces (inputs/outputs).
2. Implement the Data Retrieval Agent.
3. Implement Feature Engineering.
4. Add Analysis Agent with simple strategies.
5. Connect everything through Main Agent.
6. Add logging and session memory.
7. Deploy to Kaggle.

