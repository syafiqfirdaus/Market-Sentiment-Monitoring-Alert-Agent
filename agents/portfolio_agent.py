"""Long-only mean-variance portfolio optimization agent."""

import logging
from typing import Dict

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from tools.data_utils import extract_close_prices

logger = logging.getLogger(__name__)


class PortfolioAgent:
    """Optimize diversified allocations from historical close prices."""

    def __init__(self):
        self.name = "Portfolio Optimization Agent"

    def execute(
        self,
        data: pd.DataFrame,
        objective: str = "max_sharpe",
        risk_free_rate: float = 0.0,
        max_weight: float = 1.0,
        trading_days: int = 252,
    ) -> Dict:
        try:
            prices = extract_close_prices(data)
            if prices.shape[1] < 2:
                raise ValueError("Portfolio optimization requires at least two assets")
            if not 0 < max_weight <= 1 or max_weight * prices.shape[1] < 1:
                raise ValueError("max_weight is infeasible for the number of assets")

            returns = prices.pct_change().dropna(how="any")
            if len(returns) < 2:
                raise ValueError("At least two complete return observations are required")
            expected_returns = returns.mean() * trading_days
            covariance = returns.cov() * trading_days
            asset_count = len(expected_returns)
            initial = np.repeat(1 / asset_count, asset_count)

            def statistics(weights):
                expected = float(weights @ expected_returns.values)
                volatility = float(np.sqrt(weights @ covariance.values @ weights))
                sharpe = (expected - risk_free_rate) / volatility if volatility > 0 else 0.0
                return expected, volatility, sharpe

            if objective == "equal_weight":
                weights = initial
                optimization_success = True
                message = "Equal-weight allocation"
            else:
                if objective == "max_sharpe":
                    target = lambda weights: -statistics(weights)[2]
                elif objective == "min_volatility":
                    target = lambda weights: statistics(weights)[1]
                else:
                    raise ValueError("objective must be max_sharpe, min_volatility, or equal_weight")
                result = minimize(
                    target,
                    initial,
                    method="SLSQP",
                    bounds=[(0.0, max_weight)] * asset_count,
                    constraints={"type": "eq", "fun": lambda values: values.sum() - 1.0},
                )
                if not result.success:
                    raise ValueError(f"Optimization failed: {result.message}")
                weights = result.x
                optimization_success = bool(result.success)
                message = str(result.message)

            expected, volatility, sharpe = statistics(weights)
            portfolio_returns = returns.mul(weights, axis=1).sum(axis=1)
            cumulative_returns = (1 + portfolio_returns).cumprod() - 1
            weight_map = {
                asset: float(weight) for asset, weight in zip(expected_returns.index, weights)
            }
            return {
                "status": "success",
                "agent": self.name,
                "objective": objective,
                "weights": weight_map,
                "metrics": {
                    "expected_annual_return": expected,
                    "annualized_volatility": volatility,
                    "sharpe_ratio": sharpe,
                    "historical_total_return": float(cumulative_returns.iloc[-1]),
                },
                "portfolio_returns": portfolio_returns,
                "cumulative_returns": cumulative_returns,
                "correlation": returns.corr(),
                "optimization": {"success": optimization_success, "message": message},
            }
        except Exception as error:
            logger.error("%s failed: %s", self.name, error)
            return {"status": "error", "agent": self.name, "message": str(error)}
