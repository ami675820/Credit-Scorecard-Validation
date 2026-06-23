from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from .metrics import compute_classification_metrics
from .utils import TARGET_COL


@dataclass
class ChallengerArtifacts:
    model: Pipeline
    probabilities: np.ndarray
    metrics: dict[str, float]
    comparison_narrative: str


def run_challenger_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    seed: int,
) -> ChallengerArtifacts:
    feature_columns = numeric_features + categorical_features
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_features),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )
    model = XGBClassifier(
        n_estimators=250,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        min_child_weight=2,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=seed,
    )
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
    pipeline.fit(train_df[feature_columns], train_df[TARGET_COL])
    probabilities = pipeline.predict_proba(test_df[feature_columns])[:, 1]
    metrics = compute_classification_metrics(test_df[TARGET_COL], probabilities)
    narrative = (
        "The challenger XGBoost model is included as a benchmark for predictive lift. "
        "Any performance uplift should be weighed against materially lower transparency, "
        "more complex governance, and reduced ease of reason-code generation relative to a logistic scorecard."
    )
    return ChallengerArtifacts(
        model=pipeline,
        probabilities=probabilities,
        metrics=metrics,
        comparison_narrative=narrative,
    )
