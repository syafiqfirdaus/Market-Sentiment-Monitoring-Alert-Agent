"""Tests for the roadmap enhancement agents."""

import json
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from agents.alert_agent import AlertAgent
from agents.ml_agent import MLAgent
from agents.multi_asset_agent import MultiAssetAgent
from agents.portfolio_agent import PortfolioAgent
from tools.market_stream import MarketDataStreamer


def synthetic_prices(rows=360, assets=4):
    index = pd.date_range("2022-01-03", periods=rows, freq="B")
    values = {}
    steps = np.arange(rows)
    for asset in range(assets):
        returns = (
            0.0003 * (asset + 1)
            + 0.006 * np.sin(steps / (7 + asset))
            + 0.002 * np.cos(steps / (3 + asset))
        )
        values[f"Asset_{asset + 1}"] = 100 * np.cumprod(1 + returns)
    return pd.DataFrame(values, index=index)


class EnhancementTests(unittest.TestCase):
    def test_portfolio_optimizer_produces_feasible_weights(self):
        result = PortfolioAgent().execute(
            synthetic_prices(), objective="min_volatility", max_weight=0.50
        )
        self.assertEqual(result["status"], "success")
        self.assertAlmostEqual(sum(result["weights"].values()), 1.0, places=6)
        self.assertTrue(all(0 <= weight <= 0.50 + 1e-7 for weight in result["weights"].values()))
        self.assertGreater(result["metrics"]["annualized_volatility"], 0)

    def test_multi_asset_strategy_is_cost_aware(self):
        prices = synthetic_prices()
        agent = MultiAssetAgent()
        without_costs = agent.execute(prices, lookback=20, top_n=1, rebalance_frequency=10)
        with_costs = agent.execute(
            prices,
            lookback=20,
            top_n=1,
            rebalance_frequency=10,
            transaction_cost_bps=10,
        )
        self.assertEqual(with_costs["status"], "success")
        self.assertGreater(with_costs["metrics"]["num_rebalances"], 1)
        self.assertGreater(with_costs["metrics"]["total_cost"], 0)
        self.assertLess(with_costs["metrics"]["total_return"], without_costs["metrics"]["total_return"])

    def test_ml_agent_generates_walk_forward_predictions(self):
        close = synthetic_prices(rows=320, assets=1).rename(columns={"Asset_1": "Close"})
        result = MLAgent().execute(
            close,
            min_train_size=60,
            retrain_frequency=20,
            probability_threshold=0.5,
            transaction_cost_bps=2,
        )
        self.assertEqual(result["status"], "success")
        self.assertGreater(result["metrics"]["num_predictions"], 100)
        self.assertGreaterEqual(result["metrics"]["roc_auc"], 0)
        self.assertLessEqual(result["metrics"]["roc_auc"], 1)
        self.assertEqual(set(result["signals"].unique()).difference({-1.0, 1.0}), set())

    def test_streamer_normalizes_provider_snapshot(self):
        prices = pd.DataFrame(
            {"SPY": [100.0, 101.0], "QQQ": [200.0, 198.0]},
            index=pd.date_range("2024-01-01", periods=2, freq="min"),
        )
        snapshot = MarketDataStreamer(["SPY", "QQQ"], provider=lambda: prices).snapshot()
        self.assertAlmostEqual(snapshot["tickers"]["SPY"]["change_pct"], 0.01)
        self.assertEqual(snapshot["tickers"]["QQQ"]["price"], 198.0)

    def test_alert_agent_deduplicates_until_rule_resets(self):
        agent = AlertAgent()
        rules = [{"ticker": "SPY", "operator": "price_above", "threshold": 100}]
        high = {"timestamp": "now", "tickers": {"SPY": {"price": 101, "change_pct": 0.01}}}
        low = {"timestamp": "later", "tickers": {"SPY": {"price": 99, "change_pct": -0.01}}}
        self.assertEqual(len(agent.evaluate(high, rules)), 1)
        self.assertEqual(len(agent.evaluate(high, rules)), 0)
        self.assertEqual(len(agent.evaluate(low, rules)), 0)
        self.assertEqual(len(agent.evaluate(high, rules)), 1)

    def test_kaggle_metadata_is_valid_and_points_to_script(self):
        deployment = Path(__file__).parents[1] / "deployment" / "kaggle"
        metadata = json.loads((deployment / "kernel-metadata.json").read_text())
        self.assertEqual(metadata["kernel_type"], "script")
        self.assertTrue((deployment / metadata["code_file"]).exists())

    def test_dashboard_loads_without_runtime_errors(self):
        dashboard = Path(__file__).parents[1] / "dashboard.py"
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="coroutine 'expire_cache' was never awaited",
                category=RuntimeWarning,
            )
            app = AppTest.from_file(str(dashboard)).run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.title[0].value, "Market Sentiment & Quant Research")


if __name__ == "__main__":
    unittest.main()
