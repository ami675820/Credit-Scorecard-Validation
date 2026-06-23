from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mplconfig"))

from src.challenger import run_challenger_model
from src.metrics import (
    calculate_population_stability,
    compute_classification_metrics,
    ks_table,
    plot_categorical_bars,
    plot_correlation_heatmap,
    plot_ks_curve,
    plot_metric_comparison,
    plot_numeric_histograms,
    plot_psi,
    plot_roc_curve,
    psi_label,
)
from src.preprocessing import (
    categorical_summary,
    correlation_frame,
    feature_metadata,
    identify_feature_types,
    load_raw_dataset,
    missing_value_summary,
    numeric_summary,
    save_processed_dataset,
    split_dataset,
    target_distribution,
)
from src.utils import (
    TARGET_COL,
    basis_points,
    build_project_paths,
    ensure_directories,
    percentage,
    recommendation_from_findings,
    render_bullets,
    save_dataframe,
    write_text,
)
from src.validation import compute_vif, compile_risk_findings, fit_logistic_scorecard, leakage_checks, sensitivity_analysis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the credit scorecard validation project.")
    parser.add_argument("--data-path", type=Path, default=PROJECT_ROOT / "data" / "raw" / "german.data")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    return parser.parse_args()


def run_validation_pipeline(data_path: Path, output_dir: Path, seed: int, test_size: float) -> dict[str, object]:
    resolved_output_dir = output_dir if output_dir.is_absolute() else PROJECT_ROOT / output_dir
    paths = build_project_paths(PROJECT_ROOT, output_root=resolved_output_dir)
    ensure_directories(
        [
            paths.raw_data,
            paths.processed_data,
            paths.outputs,
            paths.plots,
            paths.metrics,
            paths.tables,
            paths.report,
            paths.notebooks,
        ]
    )

    df = load_raw_dataset(data_path)
    processed_path = paths.processed_data / "german_credit_processed.csv"
    save_processed_dataset(df, processed_path)

    numeric_features, categorical_features = identify_feature_types(df)
    metadata = feature_metadata(df)
    missing_summary = missing_value_summary(df)
    target_summary = target_distribution(df)
    numeric_stats = numeric_summary(df, numeric_features)
    categorical_stats = categorical_summary(df, categorical_features)
    corr = correlation_frame(df, numeric_features)

    train_df, test_df = split_dataset(df, test_size=test_size, seed=seed)
    scorecard = fit_logistic_scorecard(train_df, test_df, seed=seed)
    train_metrics = compute_classification_metrics(train_df[TARGET_COL], scorecard.train_probabilities)
    test_metrics = compute_classification_metrics(test_df[TARGET_COL], scorecard.test_probabilities)
    ks_frame = ks_table(test_df[TARGET_COL], scorecard.test_probabilities)
    psi_value, psi_frame = calculate_population_stability(scorecard.train_probabilities, scorecard.test_probabilities)
    vif_table = compute_vif(scorecard.train_woe)
    leakage_table = leakage_checks(train_df, scorecard.iv_summary)
    sensitivity_table = sensitivity_analysis(train_df, test_df, scorecard, test_metrics, seed=seed)
    risk_findings = compile_risk_findings(train_metrics, test_metrics, psi_value, vif_table, leakage_table, sensitivity_table)

    challenger = run_challenger_model(train_df, test_df, numeric_features, categorical_features, seed=seed)
    comparison = pd.DataFrame(
        [
            {"model": "Logistic scorecard", **{key: test_metrics[key] for key in ["auc", "ks", "gini", "precision", "recall"]}},
            {"model": "XGBoost challenger", **{key: challenger.metrics[key] for key in ["auc", "ks", "gini", "precision", "recall"]}},
        ]
    )

    predicted_probabilities = test_df[[TARGET_COL]].copy()
    predicted_probabilities["scorecard_probability"] = scorecard.test_probabilities
    predicted_probabilities["challenger_probability"] = challenger.probabilities

    plot_numeric_histograms(df, numeric_features, paths.plots / "numeric_histograms.png")
    plot_categorical_bars(df, categorical_features[:6], paths.plots / "categorical_bars.png")
    plot_correlation_heatmap(corr, paths.plots / "correlation_heatmap.png")
    plot_roc_curve(test_df[TARGET_COL], scorecard.test_probabilities, paths.plots / "roc_curve.png")
    plot_ks_curve(ks_frame, paths.plots / "ks_curve.png")
    plot_psi(psi_frame, paths.plots / "psi_distribution.png")
    plot_metric_comparison(comparison, paths.plots / "challenger_comparison.png")

    save_dataframe(metadata, paths.tables / "feature_metadata.csv")
    save_dataframe(metadata, paths.tables / "feature_metadata.md")
    save_dataframe(missing_summary, paths.tables / "missing_value_summary.csv")
    save_dataframe(target_summary, paths.tables / "target_distribution.csv")
    save_dataframe(numeric_stats, paths.tables / "numeric_summary.csv")
    save_dataframe(categorical_stats, paths.tables / "categorical_summary.csv")
    save_dataframe(scorecard.iv_summary, paths.tables / "iv_summary.csv")
    save_dataframe(scorecard.woe_detail, paths.tables / "woe_detail.csv")
    save_dataframe(scorecard.coefficients, paths.tables / "logistic_coefficients.csv")
    save_dataframe(vif_table, paths.tables / "vif_table.csv")
    save_dataframe(leakage_table, paths.tables / "leakage_checks.csv")
    save_dataframe(sensitivity_table, paths.tables / "sensitivity_analysis.csv")
    save_dataframe(risk_findings, paths.tables / "risk_findings.csv")
    save_dataframe(comparison, paths.metrics / "model_comparison.csv")
    save_dataframe(predicted_probabilities, paths.metrics / "predicted_probabilities.csv")
    save_dataframe(ks_frame, paths.metrics / "ks_table.csv")
    save_dataframe(psi_frame, paths.metrics / "psi_table.csv")
    save_dataframe(pd.DataFrame([train_metrics]), paths.metrics / "train_metrics.csv")
    save_dataframe(pd.DataFrame([test_metrics]), paths.metrics / "validation_metrics.csv")

    recommendation = recommendation_from_findings(
        high_count=int((risk_findings["severity"] == "High").sum()),
        medium_count=int((risk_findings["severity"] == "Medium").sum()),
        auc=test_metrics["auc"],
        psi=psi_value,
    )
    report = build_validation_report(
        train_df=train_df,
        test_df=test_df,
        metadata=metadata,
        test_metrics=test_metrics,
        train_metrics=train_metrics,
        psi_value=psi_value,
        comparison=comparison,
        sensitivity_table=sensitivity_table,
        risk_findings=risk_findings,
        scorecard=scorecard,
        challenger_narrative=challenger.comparison_narrative,
        recommendation=recommendation,
    )
    write_text(paths.report / "validation_report.md", report)

    summary = {
        "processed_path": str(processed_path),
        "test_metrics": test_metrics,
        "train_metrics": train_metrics,
        "psi": psi_value,
        "psi_label": psi_label(psi_value),
        "recommendation": recommendation,
        "selected_features": scorecard.selected_features,
        "calibration_note": scorecard.calibration_note,
    }
    write_text(paths.metrics / "run_summary.json", json.dumps(summary, indent=2))
    return summary


def build_validation_report(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    metadata: pd.DataFrame,
    test_metrics: dict[str, float],
    train_metrics: dict[str, float],
    psi_value: float,
    comparison: pd.DataFrame,
    sensitivity_table: pd.DataFrame,
    risk_findings: pd.DataFrame,
    scorecard,
    challenger_narrative: str,
    recommendation: str,
) -> str:
    executive_summary = [
        f"The replicated logistic scorecard produced a test ROC-AUC of {test_metrics['auc']:.3f}, KS of {test_metrics['ks']:.3f}, and Gini of {test_metrics['gini']:.3f}.",
        f"Population stability between development and validation samples measured PSI at {psi_value:.3f}, indicating {psi_label(psi_value)}.",
        f"The independent validation recommendation is **{recommendation}**.",
    ]
    methodology = [
        "Developer model replicated as a stratified 80/20 logistic regression scorecard using WoE-transformed predictors.",
        "Independent validation assessed discrimination, calibration posture, portfolio stability, sensitivity, challenger performance, and governance diagnostics.",
        scorecard.calibration_note,
    ]
    findings_lines = [
        f"**{row.category} ({row.severity})**: {row.finding} {row.implication}"
        for row in risk_findings.itertuples(index=False)
    ]
    sensitivity_lines = [
        f"**{row.test_name}**: delta AUC {row.delta_auc:.3f}, delta KS {row.delta_ks:.3f}, delta Gini {row.delta_gini:.3f}. {row.interpretation}"
        for row in sensitivity_table.itertuples(index=False)
    ]
    comparison_table = comparison.to_markdown(index=False, floatfmt=".3f")
    metadata_excerpt = metadata[["feature", "role", "business_description"]].to_markdown(index=False)
    report = f"""# Credit Scorecard Validation Report

## 1. Executive Summary
{render_bullets(executive_summary)}

## 2. Objective
This validation reviewed a replicated credit scorecard built on the German Credit dataset to assess discriminatory power, stability, governance suitability, and overall fitness for continued use in a banking scorecard context.

## 3. Scope
The review covered dataset understanding, scorecard replication, independent validation metrics, challenger benchmarking, sensitivity testing, and model risk diagnostics over a development sample of {len(train_df)} records and a validation sample of {len(test_df)} records.

## 4. Methodology
{render_bullets(methodology)}

## 5. Dataset Description
The source dataset contains 20 borrower attributes spanning liquidity, credit history, affordability, and collateral proxies. The validation target was recoded as `bad=1` and `good=0`.

{metadata_excerpt}

## 6. Model Replication
The replicated scorecard selected the following WoE-transformed features: {", ".join(scorecard.selected_features)}.

Key coefficient evidence is available in `outputs/tables/logistic_coefficients.csv`, while detailed WoE evidence is stored in `outputs/tables/woe_detail.csv`.

## 7. Validation Metrics
- ROC-AUC: {test_metrics['auc']:.3f}
- KS Statistic: {test_metrics['ks']:.3f}
- Gini Coefficient: {test_metrics['gini']:.3f}
- Precision: {test_metrics['precision']:.3f}
- Recall: {test_metrics['recall']:.3f}
- F1 Score: {test_metrics['f1']:.3f}
- PSI: {psi_value:.3f} ({psi_label(psi_value)})

Business interpretation: the scorecard demonstrates {'acceptable' if test_metrics['auc'] >= 0.70 else 'modest'} rank-order power, with portfolio stability judged as {psi_label(psi_value)}. This suggests the model {'can differentiate higher-risk obligors with room for monitoring' if test_metrics['auc'] >= 0.70 else 'should be treated cautiously because discriminatory power is limited'}.

## 8. Challenger Model Results
{comparison_table}

{challenger_narrative}

## 9. Sensitivity Analysis
{render_bullets(sensitivity_lines)}

## 10. Model Risk Findings
{render_bullets(findings_lines)}

## 11. Severity Ratings
High findings: {(risk_findings['severity'] == 'High').sum()}  
Medium findings: {(risk_findings['severity'] == 'Medium').sum()}  
Low findings: {(risk_findings['severity'] == 'Low').sum()}

## 12. Final Recommendation
**{recommendation}**

Rationale: the recommendation reflects the balance of discriminatory performance, stability evidence, and residual model risk findings. Validation would expect quarterly monitoring, documented remediation, and governance sign-off before any production reliance.
"""
    return report


if __name__ == "__main__":
    arguments = parse_args()
    summary = run_validation_pipeline(arguments.data_path, arguments.output_dir, arguments.seed, arguments.test_size)
    print(json.dumps(summary, indent=2))
