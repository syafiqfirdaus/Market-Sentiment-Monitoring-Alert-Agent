"""Interactive Streamlit dashboard for the Quant Research Agent system."""

import pandas as pd
import streamlit as st

from agents.alert_agent import AlertAgent, WebhookNotifier
from agents.main_agent import MainAgent
from tools.market_stream import MarketDataStreamer
from utils import setup_logging


st.set_page_config(
    page_title="Market Sentiment & Quant Research",
    page_icon="📈",
    layout="wide",
)
setup_logging()


@st.cache_resource
def get_agent():
    return MainAgent()


def tickers_from(text):
    return [value.strip().upper() for value in text.split(",") if value.strip()]


def metric_row(metrics, fields):
    columns = st.columns(len(fields))
    for column, (label, key, formatter) in zip(columns, fields):
        column.metric(label, formatter(metrics.get(key, 0)))


agent = get_agent()
st.title("Market Sentiment & Quant Research")
st.caption("Backtests, allocation research, machine-learning signals, and live market alerts in one workspace.")

research_tab, portfolio_tab, multi_tab, ml_tab, live_tab = st.tabs(
    ["Strategy Research", "Portfolio", "Multi-Asset", "Machine Learning", "Live Alerts"]
)

with research_tab:
    left, right = st.columns([1, 2])
    with left:
        ticker = st.text_input("Ticker", "SPY", key="research_ticker").upper()
        strategy = st.selectbox(
            "Strategy", ["momentum", "mean_reversion", "sma_crossover", "rsi", "breakout"]
        )
        period = st.selectbox("History", ["6mo", "1y", "2y", "5y"], index=1)
        transaction_cost = st.number_input("Transaction cost (bps)", 0.0, 100.0, 5.0)
        slippage = st.number_input("Slippage (bps)", 0.0, 100.0, 3.0)
        run_research = st.button("Run strategy", type="primary", use_container_width=True)
    with right:
        if run_research:
            with st.spinner("Running research workflow…"):
                result = agent.analyze(
                    ticker=ticker,
                    strategy=strategy,
                    period=period,
                    create_visualizations=False,
                    generate_report=False,
                    transaction_cost_bps=transaction_cost,
                    slippage_bps=slippage,
                    features=["returns", "volatility", "sma", "momentum", "rsi", "z_score", "bollinger"],
                )
            if result["status"] == "success":
                metrics = result["analysis"]["metrics"]
                metric_row(metrics, [
                    ("Total return", "total_return", lambda value: f"{value:.2%}"),
                    ("Sharpe", "sharpe_ratio", lambda value: f"{value:.2f}"),
                    ("Max drawdown", "max_drawdown", lambda value: f"{value:.2%}"),
                    ("Alpha", "annualized_alpha", lambda value: f"{value:.2%}"),
                ])
                chart = pd.DataFrame({"Signal": result["analysis"]["signals"]})
                st.line_chart(chart)
                st.json({key: value for key, value in metrics.items() if not hasattr(value, "to_dict")})
            else:
                st.error(result.get("message", "Analysis failed"))

with portfolio_tab:
    universe = st.text_input("Portfolio universe", "SPY, QQQ, IWM, TLT, GLD")
    objective = st.radio("Objective", ["max_sharpe", "min_volatility", "equal_weight"], horizontal=True)
    max_weight = st.slider("Maximum asset weight", 0.20, 1.00, 0.50, 0.05)
    if st.button("Optimize allocation", type="primary"):
        with st.spinner("Optimizing portfolio…"):
            result = agent.optimize_portfolio(
                tickers_from(universe), period="2y", objective=objective, max_weight=max_weight
            )
        if result["status"] == "success":
            weights = pd.Series(result["weights"], name="Weight")
            metric_row(result["metrics"], [
                ("Expected return", "expected_annual_return", lambda value: f"{value:.2%}"),
                ("Volatility", "annualized_volatility", lambda value: f"{value:.2%}"),
                ("Sharpe", "sharpe_ratio", lambda value: f"{value:.2f}"),
            ])
            first, second = st.columns(2)
            first.bar_chart(weights)
            second.line_chart(result["cumulative_returns"].rename("Portfolio growth"))
            st.dataframe(result["correlation"].style.format("{:.2f}"), use_container_width=True)
        else:
            st.error(result["message"])

with multi_tab:
    multi_universe = st.text_input("Strategy universe", "SPY, QQQ, IWM, EFA, EEM", key="multi_universe")
    col1, col2, col3 = st.columns(3)
    lookback = col1.number_input("Momentum lookback", 5, 252, 63)
    rebalance = col2.number_input("Rebalance every (days)", 1, 126, 21)
    top_n = col3.number_input("Assets per side", 1, 5, 1)
    long_short = st.toggle("Long/short portfolio")
    if st.button("Run multi-asset backtest", type="primary"):
        with st.spinner("Ranking and backtesting the universe…"):
            result = agent.analyze_multi_asset(
                tickers_from(multi_universe),
                period="2y",
                lookback=int(lookback),
                rebalance_frequency=int(rebalance),
                top_n=int(top_n),
                long_short=long_short,
                transaction_cost_bps=5,
                slippage_bps=3,
            )
        if result["status"] == "success":
            metric_row(result["metrics"], [
                ("Total return", "total_return", lambda value: f"{value:.2%}"),
                ("Benchmark", "benchmark_total_return", lambda value: f"{value:.2%}"),
                ("Sharpe", "sharpe_ratio", lambda value: f"{value:.2f}"),
                ("Rebalances", "num_rebalances", lambda value: f"{int(value)}"),
            ])
            st.line_chart(((1 + result["returns"]).cumprod() - 1).rename("Strategy"))
            st.dataframe(pd.DataFrame(result["selections"]).tail(12), use_container_width=True)
        else:
            st.error(result["message"])

with ml_tab:
    ml_ticker = st.text_input("ML ticker", "SPY").upper()
    threshold = st.slider("Long probability threshold", 0.50, 0.75, 0.55, 0.01)
    if st.button("Train walk-forward model", type="primary"):
        with st.spinner("Training through time without future leakage…"):
            result = agent.analyze_ml(
                ml_ticker,
                period="5y",
                probability_threshold=threshold,
                transaction_cost_bps=5,
                slippage_bps=3,
            )
        if result["status"] == "success":
            metric_row(result["metrics"], [
                ("Accuracy", "accuracy", lambda value: f"{value:.2%}"),
                ("ROC AUC", "roc_auc", lambda value: f"{value:.3f}"),
                ("Strategy return", "total_return", lambda value: f"{value:.2%}"),
                ("Predictions", "num_predictions", lambda value: f"{int(value)}"),
            ])
            st.line_chart(result["probabilities"].rename("Probability of positive next return"))
            st.bar_chart(pd.Series(result["feature_importance"]).sort_values())
        else:
            st.error(result["message"])

with live_tab:
    st.info("Live snapshots use intraday Yahoo Finance data. Notification delivery happens only when you press the button.")
    live_tickers = st.text_input("Live tickers", "SPY, QQQ", key="live_tickers")
    alert_ticker = st.text_input("Alert ticker", "SPY").upper()
    operator = st.selectbox("Rule", ["price_above", "price_below", "change_above", "change_below"])
    default_threshold = 0.01 if operator.startswith("change") else 100.0
    alert_threshold = st.number_input("Threshold (decimal for change rules)", value=default_threshold)
    webhook_url = st.text_input("Webhook URL (optional)", type="password")
    if st.button("Fetch live snapshot and evaluate", type="primary"):
        with st.spinner("Fetching the latest market snapshot…"):
            snapshot = MarketDataStreamer(tickers_from(live_tickers)).snapshot()
            rules = [{"ticker": alert_ticker, "operator": operator, "threshold": alert_threshold}]
            alerts = AlertAgent().evaluate(snapshot, rules)
            deliveries = []
            if alerts and webhook_url:
                deliveries = AlertAgent.notify(alerts, [WebhookNotifier(webhook_url)])
        st.dataframe(pd.DataFrame(snapshot["tickers"]).T, use_container_width=True)
        if alerts:
            st.warning(alerts[0]["message"])
            if deliveries:
                st.json(deliveries)
        else:
            st.success("No alert rules triggered.")

st.divider()
st.caption("Educational research only—not investment advice. Validate assumptions before any live use.")
