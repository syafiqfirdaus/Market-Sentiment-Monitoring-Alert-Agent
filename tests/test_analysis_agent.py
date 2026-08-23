"""Deterministic tests for signal generation and backtest accounting."""

import unittest

import numpy as np
import pandas as pd

from agents.analysis_agent import AnalysisAgent


class AnalysisAgentTests(unittest.TestCase):
    def setUp(self):
        self.agent = AnalysisAgent()

    def test_mean_reversion_uses_entry_and_exit_thresholds(self):
        index = pd.date_range("2024-01-01", periods=8, freq="D")
        features = pd.DataFrame(
            {"Z_Score": [0.0, -2.1, -1.0, -0.4, 0.0, 2.2, 1.0, 0.4]},
            index=index,
        )

        signals = self.agent._mean_reversion_strategy(
            features, entry_threshold=2.0, exit_threshold=0.5
        )

        self.assertEqual(signals.tolist(), [0, 1, 1, 0, 0, -1, -1, 0])

    def test_performance_counts_completed_trades_and_applies_costs(self):
        index = pd.date_range("2024-01-01", periods=8, freq="D")
        returns = pd.Series([0.50, 0.10, 0.10, 0.00, -0.05, -0.05, 0.00, 0.00], index=index)
        signals = pd.Series([1, 1, 0, -1, -1, 0, 0, 0], index=index)
        data = pd.DataFrame({"Close": 100 * (1 + returns).cumprod()}, index=index)
        features = pd.DataFrame({"Returns": returns}, index=index)

        metrics = self.agent._compute_performance(
            data,
            signals,
            features,
            transaction_cost_bps=10,
            slippage_bps=5,
        )

        self.assertEqual(metrics["num_trades"], 2)
        self.assertEqual(metrics["win_rate"], 1.0)
        self.assertAlmostEqual(metrics["turnover"], 4.0)
        self.assertAlmostEqual(metrics["total_cost"], 0.006)
        # The first 50% return cannot be captured by a same-period signal.
        self.assertLess(metrics["total_return"], 0.50)

    def test_performance_includes_benchmark_and_significance(self):
        index = pd.date_range("2024-01-01", periods=20, freq="D")
        returns = pd.Series(np.linspace(-0.01, 0.02, 20), index=index)
        signals = pd.Series(1.0, index=index)
        data = pd.DataFrame({"Close": 100 * (1 + returns).cumprod()}, index=index)
        features = pd.DataFrame({"Returns": returns}, index=index)

        metrics = self.agent._compute_performance(data, signals, features)

        self.assertIn("benchmark_total_return", metrics)
        self.assertIn("annualized_alpha", metrics)
        self.assertGreaterEqual(metrics["return_p_value"], 0.0)
        self.assertLessEqual(metrics["return_p_value"], 1.0)

    def test_walk_forward_returns_only_out_of_sample_results(self):
        index = pd.date_range("2024-01-01", periods=30, freq="D")
        momentum = pd.Series(np.where(np.arange(30) % 2 == 0, 1.0, -1.0), index=index)
        returns = momentum.shift(1).fillna(0) * np.linspace(0.005, 0.02, 30)
        data = pd.DataFrame({"Close": 100 * (1 + returns).cumprod()}, index=index)
        features = pd.DataFrame({"Returns": returns, "Momentum": momentum}, index=index)

        result = self.agent.walk_forward(
            data,
            features,
            strategy="momentum",
            parameter_grid=[{"momentum_threshold": 0}, {"momentum_threshold": 2}],
            train_size=10,
            test_size=5,
        )

        self.assertEqual(result["status"], "success")
        self.assertEqual(len(result["folds"]), 4)
        self.assertEqual(len(result["signals"]), 20)
        self.assertTrue(all(fold["parameters"]["momentum_threshold"] == 0 for fold in result["folds"]))


if __name__ == "__main__":
    unittest.main()
