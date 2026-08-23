"""Kaggle-ready end-to-end research example.

Push this directory with `kaggle kernels push -p deployment/kaggle`.
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd


REPOSITORY_URL = "https://github.com/syafiqfirdaus/Market-Sentiment-Monitoring-Alert-Agent.git"
WORKING_DIRECTORY = Path("/kaggle/working/market-sentiment-agent")
OUTPUT_DIRECTORY = Path("/kaggle/working/output")


def prepare_repository():
    if not WORKING_DIRECTORY.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", REPOSITORY_URL, str(WORKING_DIRECTORY)],
            check=True,
        )
    sys.path.insert(0, str(WORKING_DIRECTORY))


def main():
    prepare_repository()
    from agents.main_agent import MainAgent

    OUTPUT_DIRECTORY.mkdir(exist_ok=True)
    agent = MainAgent()

    portfolio = agent.optimize_portfolio(
        ["SPY", "QQQ", "TLT", "GLD"],
        period="2y",
        objective="max_sharpe",
        max_weight=0.50,
    )
    if portfolio["status"] != "success":
        raise RuntimeError(portfolio["message"])
    pd.Series(portfolio["weights"], name="weight").to_csv(
        OUTPUT_DIRECTORY / "portfolio_weights.csv"
    )
    portfolio["cumulative_returns"].rename("cumulative_return").to_csv(
        OUTPUT_DIRECTORY / "portfolio_performance.csv"
    )

    strategy = agent.analyze_multi_asset(
        ["SPY", "QQQ", "IWM", "EFA", "EEM"],
        period="2y",
        lookback=63,
        rebalance_frequency=21,
        top_n=2,
        transaction_cost_bps=5,
        slippage_bps=3,
    )
    if strategy["status"] != "success":
        raise RuntimeError(strategy["message"])
    strategy["returns"].rename("strategy_return").to_csv(
        OUTPUT_DIRECTORY / "multi_asset_returns.csv"
    )

    print("Portfolio metrics:", portfolio["metrics"])
    print("Multi-asset metrics:", strategy["metrics"])
    print(f"Saved Kaggle outputs to {OUTPUT_DIRECTORY}")


if __name__ == "__main__":
    main()
