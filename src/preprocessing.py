from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from .utils import TARGET_COL

RAW_COLUMNS = [
    "checking_status",
    "duration_months",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_status",
    "employment_status",
    "installment_rate",
    "personal_status_sex",
    "other_debtors",
    "residence_since",
    "property_type",
    "age_years",
    "other_installment_plans",
    "housing",
    "existing_credits",
    "job",
    "num_dependents",
    "telephone",
    "foreign_worker",
    "credit_risk",
]

BUSINESS_DESCRIPTIONS = {
    "checking_status": "Status of existing checking account and immediate liquidity signal.",
    "duration_months": "Requested loan tenor in months.",
    "credit_history": "Observed repayment behavior on prior obligations.",
    "purpose": "Declared use of proceeds.",
    "credit_amount": "Original principal balance requested by the borrower.",
    "savings_status": "Savings balance tier as a proxy for financial resilience.",
    "employment_status": "Employment tenure grouping.",
    "installment_rate": "Installment burden as a share of disposable income.",
    "personal_status_sex": "Applicant demographic status code supplied by the source dataset.",
    "other_debtors": "Presence of guarantors or co-applicants.",
    "residence_since": "Years at current residence bucket.",
    "property_type": "Collateral or property ownership proxy.",
    "age_years": "Borrower age in years.",
    "other_installment_plans": "External installment commitments.",
    "housing": "Housing occupancy status.",
    "existing_credits": "Count of concurrent credit facilities.",
    "job": "Employment skill band.",
    "num_dependents": "Number of dependents maintained by the borrower.",
    "telephone": "Availability of a registered telephone line.",
    "foreign_worker": "Foreign worker indicator from the source dataset.",
    TARGET_COL: "Binary validation target where 1 indicates bad credit performance.",
}


def load_raw_dataset(data_path: Path) -> pd.DataFrame:
    df = pd.read_csv(data_path, sep=r"\s+", header=None, names=RAW_COLUMNS)
    df[TARGET_COL] = (df["credit_risk"] == 2).astype(int)
    df = df.drop(columns=["credit_risk"])

    categorical_columns = [column for column in df.columns if df[column].dtype == "object"]
    for column in categorical_columns:
        df[column] = df[column].astype(str).str.strip().str.lower()

    return df


def save_processed_dataset(df: pd.DataFrame, processed_path: Path) -> None:
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_path, index=False)


def feature_metadata(df: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for column in df.columns:
        series = df[column]
        records.append(
            {
                "feature": column,
                "dtype": str(series.dtype),
                "n_unique": int(series.nunique(dropna=False)),
                "missing_count": int(series.isna().sum()),
                "role": "target" if column == TARGET_COL else ("numeric" if pd.api.types.is_numeric_dtype(series) else "categorical"),
                "business_description": BUSINESS_DESCRIPTIONS.get(column, ""),
            }
        )
    return pd.DataFrame(records)


def identify_feature_types(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    feature_columns = [column for column in df.columns if column != TARGET_COL]
    numeric_features = [column for column in feature_columns if pd.api.types.is_numeric_dtype(df[column])]
    categorical_features = [column for column in feature_columns if column not in numeric_features]
    return numeric_features, categorical_features


def split_dataset(
    df: pd.DataFrame,
    test_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df[TARGET_COL],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def missing_value_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = pd.DataFrame(
        {
            "feature": df.columns,
            "missing_count": df.isna().sum().values,
            "missing_rate": df.isna().mean().values,
        }
    )
    return summary.sort_values(["missing_count", "feature"], ascending=[False, True]).reset_index(drop=True)


def target_distribution(df: pd.DataFrame) -> pd.DataFrame:
    distribution = (
        df[TARGET_COL]
        .value_counts(normalize=False)
        .rename_axis("target_bad")
        .reset_index(name="count")
        .sort_values("target_bad")
        .reset_index(drop=True)
    )
    distribution["share"] = distribution["count"] / distribution["count"].sum()
    distribution["class_label"] = distribution["target_bad"].map({0: "good", 1: "bad"})
    return distribution[["class_label", "target_bad", "count", "share"]]


def numeric_summary(df: pd.DataFrame, numeric_features: list[str]) -> pd.DataFrame:
    if not numeric_features:
        return pd.DataFrame()
    return df[numeric_features].describe().T.reset_index().rename(columns={"index": "feature"})


def categorical_summary(df: pd.DataFrame, categorical_features: list[str], top_n: int = 5) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for feature in categorical_features:
        counts = df[feature].fillna("missing").value_counts(dropna=False).head(top_n)
        for category, count in counts.items():
            records.append(
                {
                    "feature": feature,
                    "category": category,
                    "count": int(count),
                    "share": count / len(df),
                }
            )
    return pd.DataFrame(records)


def correlation_frame(df: pd.DataFrame, numeric_features: list[str]) -> pd.DataFrame:
    columns = numeric_features + [TARGET_COL]
    return df[columns].corr(numeric_only=True)
