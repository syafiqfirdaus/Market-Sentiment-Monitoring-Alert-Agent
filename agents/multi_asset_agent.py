"""Cross-sectional multi-asset strategy agent."""

import logging
from typing import Dict

import numpy as np
import pandas as pd

from tools.data_utils import extract_close_prices

logger = logging.getLogger(__name__)


class MultiAssetAgent:
    """Backtest periodically rebalanced cross-sectional momentum portfolios."""

    def __init__(self):
        self.name = "Multi-Asset Strategy Agent"

    def execute(
        self,
        data: pd.DataFrame,
        lookback: int = 63,
        top_n: int = 1,
        rebalance_frequency: int = 21,
        long_short: bool = False,
        transaction_cost_bps: float = 0.0,
        slippage_bps: float = 0.0,
        trading_days: int = 252,
    ) -> Dict:
        try:
            prices = extract_close_prices(data)
            asset_count = prices.shape[1]
            if asset_count < 2:
                raise ValueError("Multi-asset strategies require at least two assets")
            if lookback < 1 or rebalance_frequency < 1:
                raise ValueError("lookback and rebalance_frequency must be positive")
            if top_n < 1 or top_n * (2 if long_short else 1) > asset_count:
                raise ValueError("top_n is infeasible for the selected universe")

            asset_returns = prices.pct_change()
            momentum = prices.pct_change(lookback)
            target_weights = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
            rebalance_dates = prices.index[lookback::rebalance_frequency]
            selections = []
            for date in rebalance_dates:
                scores = momentum.loc[date].dropna().sort_values(ascending=False)
                if len(scores) < top_n * (2 if long_short else 1):
                    continue
                weights = pd.Series(0.0, index=prices.columns)
                long_assets = list(scores.head(top_n).index)
                weights.loc[long_assets] = 1.0 / top_n
                short_assets = []
                if long_short:
                    short_assets = list(scores.tail(top_n).index)
                    weights.loc[short_assets] = -1.0 / top_n
                target_weights.loc[date] = weights
                selections.append({"date": date, "long": long_assets, "short": short_assets})

            if not selections:
                raise ValueError("Not enough history for one rebalance")
            target_weights = target_weights.ffill().fillna(0.0)
            # Rebalance decisions at a close become positions for the next period.
            positions = target_weights.shift(1).fillna(0.0)
            turnover = positions.diff().abs().sum(axis=1).fillna(positions.abs().sum(axis=1))
            cost_rate = (transaction_cost_bps + slippage_bps) / 10_000
            strategy_returns = positions.mul(asset_returns).sum(axis=1).fillna(0.0) - turnover * cost_rate
            active = strategy_returns.loc[rebalance_dates[0]:]
            benchmark = asset_returns.mean(axis=1).loc[active.index].fillna(0.0)
            total_return = float((1 + active).prod() - 1)
            benchmark_return = float((1 + benchmark).prod() - 1)
            volatility = float(active.std(ddof=1) * np.sqrt(trading_days))
            annualized_return = (
                (1 + total_return) ** (trading_days / len(active)) - 1 if len(active) else 0.0
            )
            return {
                "status": "success",
                "agent": self.name,
                "weights": positions,
                "returns": active,
                "selections": selections,
                "metrics": {
                    "total_return": total_return,
                    "annualized_return": annualized_return,
                    "annualized_volatility": volatility,
                    "sharpe_ratio": annualized_return / volatility if volatility > 0 else 0.0,
                    "benchmark_total_return": benchmark_return,
                    "total_cost": float((turnover * cost_rate).loc[active.index].sum()),
                    "num_rebalances": len(selections),
                },
            }
        except Exception as error:
            logger.error("%s failed: %s", self.name, error)
            return {"status": "error", "agent": self.name, "message": str(error)}
