"""Walk-forward machine-learning signal agent."""

import logging
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tools.data_utils import extract_single_close

logger = logging.getLogger(__name__)


class MLAgent:
    """Train logistic classifiers using only information available at each date."""

    def __init__(self):
        self.name = "Machine Learning Agent"

    @staticmethod
    def build_dataset(data: pd.DataFrame) -> pd.DataFrame:
        close = extract_single_close(data)
        returns = close.pct_change()
        dataset = pd.DataFrame(index=close.index)
        for lag in range(1, 6):
            dataset[f"return_lag_{lag}"] = returns.shift(lag - 1)
        dataset["momentum_5"] = close.pct_change(5)
        dataset["momentum_20"] = close.pct_change(20)
        dataset["volatility_10"] = returns.rolling(10).std()
        dataset["distance_sma_20"] = close / close.rolling(20).mean() - 1
        next_return = returns.shift(-1)
        dataset["target"] = (next_return > 0).astype(float)
        dataset.loc[next_return.isna(), "target"] = np.nan
        dataset["asset_return"] = returns
        return dataset

    def execute(
        self,
        data: pd.DataFrame,
        min_train_size: int = 126,
        retrain_frequency: int = 21,
        probability_threshold: float = 0.5,
        transaction_cost_bps: float = 0.0,
        slippage_bps: float = 0.0,
        trading_days: int = 252,
    ) -> Dict:
        try:
            if min_train_size < 30 or retrain_frequency < 1:
                raise ValueError("min_train_size must be >= 30 and retrain_frequency positive")
            if not 0 < probability_threshold < 1:
                raise ValueError("probability_threshold must be between 0 and 1")

            dataset = self.build_dataset(data)
            feature_columns = [
                column for column in dataset.columns if column not in {"target", "asset_return"}
            ]
            complete_features = dataset[feature_columns].dropna()
            if len(complete_features) <= min_train_size:
                raise ValueError("Not enough observations for walk-forward ML training")

            probabilities = pd.Series(np.nan, index=dataset.index, dtype=float)
            model = None
            last_fit_position = None
            for position in range(min_train_size, len(complete_features)):
                prediction_date = complete_features.index[position]
                train_dates = complete_features.index[:position]
                train = dataset.loc[train_dates].dropna(subset=["target"])
                if train["target"].nunique() < 2:
                    continue
                if model is None or position - last_fit_position >= retrain_frequency:
                    model = Pipeline([
                        ("scale", StandardScaler()),
                        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
                    ])
                    model.fit(train[feature_columns], train["target"].astype(int))
                    last_fit_position = position
                probabilities.loc[prediction_date] = model.predict_proba(
                    dataset.loc[[prediction_date], feature_columns]
                )[0, 1]

            valid_probabilities = probabilities.dropna()
            if valid_probabilities.empty:
                raise ValueError("The training windows did not contain both target classes")
            signals = pd.Series(0.0, index=dataset.index)
            signals.loc[valid_probabilities.index] = np.where(
                valid_probabilities >= probability_threshold, 1.0, -1.0
            )
            positions = signals.shift(1).fillna(0.0)
            turnover = positions.diff().abs().fillna(positions.abs())
            cost_rate = (transaction_cost_bps + slippage_bps) / 10_000
            strategy_returns = positions * dataset["asset_return"] - turnover * cost_rate
            strategy_returns = strategy_returns.loc[valid_probabilities.index[0]:].dropna()

            evaluation = dataset.loc[valid_probabilities.index].dropna(subset=["target"])
            evaluated_probabilities = valid_probabilities.loc[evaluation.index]
            predictions = (evaluated_probabilities >= probability_threshold).astype(int)
            truth = evaluation["target"].astype(int)
            total_return = float((1 + strategy_returns).prod() - 1)
            volatility = float(strategy_returns.std(ddof=1) * np.sqrt(trading_days))
            annualized_return = (
                (1 + total_return) ** (trading_days / len(strategy_returns)) - 1
                if len(strategy_returns) else 0.0
            )

            classifier = model.named_steps["classifier"]
            feature_importance = dict(zip(feature_columns, classifier.coef_[0].astype(float)))
            return {
                "status": "success",
                "agent": self.name,
                "probabilities": valid_probabilities,
                "signals": signals.loc[valid_probabilities.index],
                "returns": strategy_returns,
                "feature_importance": feature_importance,
                "metrics": {
                    "accuracy": float(accuracy_score(truth, predictions)),
                    "precision": float(precision_score(truth, predictions, zero_division=0)),
                    "roc_auc": (
                        float(roc_auc_score(truth, evaluated_probabilities))
                        if truth.nunique() > 1 else 0.5
                    ),
                    "total_return": total_return,
                    "annualized_return": annualized_return,
                    "annualized_volatility": volatility,
                    "sharpe_ratio": annualized_return / volatility if volatility > 0 else 0.0,
                    "total_cost": float((turnover * cost_rate).loc[strategy_returns.index].sum()),
                    "num_predictions": len(evaluation),
                },
            }
        except Exception as error:
            logger.error("%s failed: %s", self.name, error)
            return {"status": "error", "agent": self.name, "message": str(error)}
