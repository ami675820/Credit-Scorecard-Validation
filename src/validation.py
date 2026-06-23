from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import brier_score_loss

from .metrics import compute_classification_metrics
from .utils import TARGET_COL
from .woe_iv import ScorecardWOETransformer


@dataclass
class ScorecardArtifacts:
    model: Any
    transformer: ScorecardWOETransformer
    selected_features: list[str]
    train_probabilities: np.ndarray
    test_probabilities: np.ndarray
    train_woe: pd.DataFrame
    test_woe: pd.DataFrame
    iv_summary: pd.DataFrame
    woe_detail: pd.DataFrame
    coefficients: pd.DataFrame
    calibration_applied: bool
    calibration_note: str


def fit_logistic_scorecard(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    seed: int,
    min_iv: float = 0.02,
    max_features: int = 12,
    max_bins: int = 5,
    excluded_features: list[str] | None = None,
    force_features: list[str] | None = None,
) -> ScorecardArtifacts:
    excluded_features = excluded_features or []
    feature_columns = [column for column in train_df.columns if column != TARGET_COL and column not in excluded_features]

    transformer = ScorecardWOETransformer(max_bins=max_bins)
    X_train = train_df[feature_columns]
    y_train = train_df[TARGET_COL]
    X_test = test_df[feature_columns]

    train_woe_all = transformer.fit_transform(X_train, y_train)
    test_woe_all = transformer.transform(X_test)
    iv_summary = transformer.iv_summary.copy() if transformer.iv_summary is not None else pd.DataFrame()
    selected_features = force_features or transformer.selected_features(min_iv=min_iv, max_features=max_features)
    if not selected_features:
        selected_features = feature_columns[: min(8, len(feature_columns))]

    train_woe = train_woe_all[selected_features]
    test_woe = test_woe_all[selected_features]

    logistic = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
    logistic.fit(train_woe, y_train)
    train_probabilities = logistic.predict_proba(train_woe)[:, 1]
    test_probabilities = logistic.predict_proba(test_woe)[:, 1]

    observed_rate = float(y_train.mean())
    calibration_gap = abs(float(train_probabilities.mean()) - observed_rate)
    calibration_applied = calibration_gap > 0.03 and brier_score_loss(y_train, train_probabilities) > 0.16
    final_model: Any = logistic
    calibration_note = (
        "Calibration not applied because the base logistic model was already reasonably aligned "
        f"with observed bad-rate incidence (gap {calibration_gap:.3f})."
    )
    if calibration_applied:
        calibrated = CalibratedClassifierCV(
            estimator=LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
            method="sigmoid",
            cv=3,
        )
        calibrated.fit(train_woe, y_train)
        train_probabilities = calibrated.predict_proba(train_woe)[:, 1]
        test_probabilities = calibrated.predict_proba(test_woe)[:, 1]
        final_model = calibrated
        calibration_note = (
            "Sigmoid calibration was applied because the uncalibrated logistic output showed a meaningful "
            f"alignment gap of {calibration_gap:.3f} against observed training bad rates."
        )

    coefficients = pd.DataFrame(
        {
            "feature": selected_features,
            "coefficient": logistic.coef_.ravel(),
            "odds_multiplier": np.exp(logistic.coef_.ravel()),
        }
    ).sort_values("coefficient", ascending=False)

    return ScorecardArtifacts(
        model=final_model,
        transformer=transformer,
        selected_features=selected_features,
        train_probabilities=train_probabilities,
        test_probabilities=test_probabilities,
        train_woe=train_woe,
        test_woe=test_woe,
        iv_summary=iv_summary,
        woe_detail=transformer.export_woe_tables(),
        coefficients=coefficients.reset_index(drop=True),
        calibration_applied=calibration_applied,
        calibration_note=calibration_note,
    )


def compute_vif(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["feature", "vif"])
    records: list[dict[str, float | str]] = []
    if frame.shape[1] == 1:
        return pd.DataFrame([{"feature": frame.columns[0], "vif": 1.0}])
    for feature in frame.columns:
        predictors = frame.drop(columns=[feature])
        target = frame[feature]
        model = LinearRegression()
        model.fit(predictors, target)
        r_squared = model.score(predictors, target)
        vif = float("inf") if r_squared >= 0.999 else float(1 / (1 - r_squared))
        records.append({"feature": feature, "vif": vif})
    return pd.DataFrame(records).sort_values("vif", ascending=False).reset_index(drop=True)


def leakage_checks(train_df: pd.DataFrame, iv_summary: pd.DataFrame) -> pd.DataFrame:
    feature_only = train_df.drop(columns=[TARGET_COL])
    duplicate_rate = float(feature_only.duplicated().mean())
    suspicious_iv = iv_summary[iv_summary["iv"] > 0.50]["feature"].tolist() if not iv_summary.empty else []
    numeric_features = [column for column in feature_only.columns if pd.api.types.is_numeric_dtype(feature_only[column])]
    high_corr = []
    for column in numeric_features:
        correlation = abs(np.corrcoef(train_df[column], train_df[TARGET_COL])[0, 1])
        if np.isfinite(correlation) and correlation > 0.70:
            high_corr.append(column)

    records = [
        {
            "check": "Duplicate feature rows",
            "result": f"{duplicate_rate:.2%}",
            "severity": "High" if duplicate_rate > 0.05 else "Low",
            "observation": "Elevated duplication can indicate train/test contamination risk." if duplicate_rate > 0.05 else "No material duplication pattern observed.",
        },
        {
            "check": "Suspiciously high IV features",
            "result": ", ".join(suspicious_iv) if suspicious_iv else "None",
            "severity": "High" if suspicious_iv else "Low",
            "observation": "Very high IV can indicate target proxying or leakage and needs challenge review."
            if suspicious_iv
            else "No feature breached the IV threshold commonly associated with proxy leakage.",
        },
        {
            "check": "Numeric target correlation screen",
            "result": ", ".join(high_corr) if high_corr else "None",
            "severity": "Medium" if high_corr else "Low",
            "observation": "Materially high raw correlation warrants source-data tracing."
            if high_corr
            else "No numeric variable showed extreme direct correlation with the bad-rate target.",
        },
    ]
    return pd.DataFrame(records)


def sensitivity_analysis(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    base_artifacts: ScorecardArtifacts,
    base_metrics: dict[str, float],
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    strongest_feature = base_artifacts.iv_summary.iloc[0]["feature"] if not base_artifacts.iv_summary.empty else None
    if strongest_feature:
        stressed = fit_logistic_scorecard(train_df, test_df, seed=seed, excluded_features=[strongest_feature])
        stressed_metrics = compute_classification_metrics(test_df[TARGET_COL], stressed.test_probabilities)
        rows.append(
            _stress_row(
                "Remove strongest IV variable",
                f"Removed {strongest_feature}",
                base_metrics,
                stressed_metrics,
                "A large decline here indicates concentrated dependency on a single driver."
            )
        )

    perturbed = fit_logistic_scorecard(train_df, test_df, seed=seed, max_bins=3)
    perturbed_metrics = compute_classification_metrics(test_df[TARGET_COL], perturbed.test_probabilities)
    rows.append(
        _stress_row(
            "Perturb WoE bins",
            "Reduced numeric bin granularity from 5 to 3 bins",
            base_metrics,
            perturbed_metrics,
            "This probes whether score power is stable to reasonable binning judgment changes."
        )
    )

    varied_seed_metrics: list[dict[str, float]] = []
    for alt_seed in [seed + 1, seed + 7, seed + 21]:
        sampled_train = train_df.sample(frac=0.95, random_state=alt_seed).reset_index(drop=True)
        sampled_test = test_df.sample(frac=0.95, random_state=alt_seed).reset_index(drop=True)
        variant = fit_logistic_scorecard(sampled_train, sampled_test, seed=alt_seed)
        varied_seed_metrics.append(compute_classification_metrics(sampled_test[TARGET_COL], variant.test_probabilities))
    avg_seed_metrics = {
        metric: float(np.mean([result[metric] for result in varied_seed_metrics])) for metric in ["auc", "ks", "gini"]
    }
    rows.append(
        _stress_row(
            "Small train/test variations",
            "Repeated on 95% subsamples under three nearby seeds",
            base_metrics,
            avg_seed_metrics,
            "This approximates split sensitivity without changing the underlying development data source."
        )
    )

    top_features = base_artifacts.iv_summary["feature"].head(3).tolist()
    removal_metrics: list[dict[str, float]] = []
    for feature in top_features:
        stressed = fit_logistic_scorecard(train_df, test_df, seed=seed, excluded_features=[feature])
        metrics = compute_classification_metrics(test_df[TARGET_COL], stressed.test_probabilities)
        metrics["feature"] = feature
        removal_metrics.append(metrics)
    if removal_metrics:
        worst_case = min(removal_metrics, key=lambda record: record["auc"])
        rows.append(
            _stress_row(
                "Feature removal experiments",
                f"Worst case after one-at-a-time removal among top features: {worst_case['feature']}",
                base_metrics,
                worst_case,
                "This isolates how broadly the model depends on the leading predictors rather than one specific variable."
            )
        )

    return pd.DataFrame(rows)


def compile_risk_findings(
    train_metrics: dict[str, float],
    test_metrics: dict[str, float],
    psi_value: float,
    vif_table: pd.DataFrame,
    leakage_table: pd.DataFrame,
    sensitivity_table: pd.DataFrame,
) -> pd.DataFrame:
    findings: list[dict[str, str]] = []
    auc_gap = train_metrics["auc"] - test_metrics["auc"]
    findings.append(
        {
            "category": "Overfitting",
            "severity": "High" if auc_gap > 0.08 else ("Medium" if auc_gap > 0.04 else "Low"),
            "finding": f"Train-test AUC gap is {auc_gap:.3f}.",
            "implication": "Large gaps suggest the replicated scorecard may not generalize consistently to new production populations.",
        }
    )
    findings.append(
        {
            "category": "Stability",
            "severity": "High" if psi_value > 0.25 else ("Medium" if psi_value >= 0.10 else "Low"),
            "finding": f"Portfolio drift PSI is {psi_value:.3f}.",
            "implication": "Population drift above policy thresholds implies monitoring, recalibration, or redevelopment may be needed.",
        }
    )
    max_vif = float(vif_table["vif"].replace([np.inf], 99).max()) if not vif_table.empty else 1.0
    findings.append(
        {
            "category": "Multicollinearity",
            "severity": "High" if max_vif > 5 else ("Medium" if max_vif > 3 else "Low"),
            "finding": f"Maximum VIF is {max_vif:.2f}.",
            "implication": "Higher multicollinearity weakens coefficient stability and can complicate factor-level interpretation.",
        }
    )
    highest_leakage = "Low"
    if not leakage_table.empty and "High" in leakage_table["severity"].values:
        highest_leakage = "High"
    elif not leakage_table.empty and "Medium" in leakage_table["severity"].values:
        highest_leakage = "Medium"
    findings.append(
        {
            "category": "Data leakage",
            "severity": highest_leakage,
            "finding": "Source-data screening completed using duplication, IV, and raw correlation checks.",
            "implication": "Any high-severity leakage finding would block approval until lineage and source controls are remediated.",
        }
    )
    worst_auc_delta = float(sensitivity_table["delta_auc"].min()) if not sensitivity_table.empty else 0.0
    findings.append(
        {
            "category": "Sensitivity",
            "severity": "High" if worst_auc_delta < -0.08 else ("Medium" if worst_auc_delta < -0.04 else "Low"),
            "finding": f"Worst stressed AUC delta is {worst_auc_delta:.3f}.",
            "implication": "Material degradation under reasonable perturbations implies score dependence on unstable development choices.",
        }
    )
    return pd.DataFrame(findings)


def _stress_row(
    test_name: str,
    scenario: str,
    base_metrics: dict[str, float],
    stressed_metrics: dict[str, float],
    interpretation: str,
) -> dict[str, Any]:
    return {
        "test_name": test_name,
        "scenario": scenario,
        "auc": stressed_metrics["auc"],
        "ks": stressed_metrics["ks"],
        "gini": stressed_metrics["gini"],
        "delta_auc": stressed_metrics["auc"] - base_metrics["auc"],
        "delta_ks": stressed_metrics["ks"] - base_metrics["ks"],
        "delta_gini": stressed_metrics["gini"] - base_metrics["gini"],
        "interpretation": interpretation,
    }
