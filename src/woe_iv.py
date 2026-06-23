from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class BinningRule:
    feature: str
    kind: str
    edges: list[float] | None = None
    categories: list[str] | None = None


class ScorecardWOETransformer:
    def __init__(self, max_bins: int = 5, min_bin_size: float = 0.05, smoothing: float = 0.5) -> None:
        self.max_bins = max_bins
        self.min_bin_size = min_bin_size
        self.smoothing = smoothing
        self.binning_rules: dict[str, BinningRule] = {}
        self.woe_maps: dict[str, dict[str, float]] = {}
        self.woe_tables: dict[str, pd.DataFrame] = {}
        self.iv_summary: pd.DataFrame | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ScorecardWOETransformer":
        iv_records: list[dict[str, Any]] = []
        for feature in X.columns:
            series = X[feature]
            rule = self._fit_rule(feature, series)
            grouped = self._group_series(series, rule)
            table = self._build_woe_table(feature, grouped, y)
            self.binning_rules[feature] = rule
            self.woe_tables[feature] = table
            self.woe_maps[feature] = dict(zip(table["bin_label"], table["woe"]))
            iv_value = float(table["iv_component"].sum())
            iv_records.append(
                {
                    "feature": feature,
                    "iv": iv_value,
                    "iv_strength": classify_iv(iv_value),
                    "n_bins": int(table["bin_label"].nunique()),
                }
            )
        self.iv_summary = pd.DataFrame(iv_records).sort_values("iv", ascending=False).reset_index(drop=True)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        transformed = pd.DataFrame(index=X.index)
        for feature, rule in self.binning_rules.items():
            grouped = self._group_series(X[feature], rule)
            woe_map = self.woe_maps[feature]
            fallback = float(np.mean(list(woe_map.values()))) if woe_map else 0.0
            transformed[feature] = grouped.map(woe_map).fillna(fallback).astype(float)
        return transformed

    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        self.fit(X, y)
        return self.transform(X)

    def export_woe_tables(self) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for feature, table in self.woe_tables.items():
            frame = table.copy()
            if "feature" not in frame.columns:
                frame.insert(0, "feature", feature)
            frames.append(frame)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def selected_features(self, min_iv: float = 0.02, max_features: int = 12) -> list[str]:
        if self.iv_summary is None or self.iv_summary.empty:
            return []
        eligible = self.iv_summary[self.iv_summary["iv"] >= min_iv]["feature"].tolist()
        if not eligible:
            eligible = self.iv_summary["feature"].head(min(max_features, len(self.iv_summary))).tolist()
        return eligible[:max_features]

    def _fit_rule(self, feature: str, series: pd.Series) -> BinningRule:
        if pd.api.types.is_numeric_dtype(series):
            clean = series.dropna()
            if clean.nunique() <= 1:
                return BinningRule(feature=feature, kind="categorical", categories=[str(clean.iloc[0]) if not clean.empty else "missing"])
            quantiles = np.linspace(0, 1, self.max_bins + 1)
            edges = np.array(clean.quantile(quantiles).drop_duplicates().to_numpy(dtype=float), dtype=float, copy=True)
            if len(edges) < 2:
                midpoint = float(clean.median())
                edges = np.array([clean.min(), midpoint, clean.max()], dtype=float)
            edges[0] = -np.inf
            edges[-1] = np.inf
            edges = np.unique(edges)
            if len(edges) < 3:
                value = float(clean.iloc[0])
                edges = np.array([-np.inf, value, np.inf], dtype=float)
            return BinningRule(feature=feature, kind="numeric", edges=edges.tolist())
        categories = sorted(series.fillna("missing").astype(str).unique().tolist())
        return BinningRule(feature=feature, kind="categorical", categories=categories)

    def _group_series(self, series: pd.Series, rule: BinningRule) -> pd.Series:
        if rule.kind == "numeric":
            binned = pd.cut(series, bins=rule.edges, include_lowest=True)
            labels = binned.astype(str)
            return labels.where(~series.isna(), "missing")
        categories = series.fillna("missing").astype(str)
        known = set(rule.categories or [])
        return categories.where(categories.isin(known), "unseen")

    def _build_woe_table(self, feature: str, grouped: pd.Series, y: pd.Series) -> pd.DataFrame:
        frame = pd.DataFrame({"bin_label": grouped, "target": y})
        summary = frame.groupby("bin_label", dropna=False)["target"].agg(["count", "sum"]).reset_index()
        summary = summary.rename(columns={"sum": "bad_count", "count": "total_count"})
        summary["good_count"] = summary["total_count"] - summary["bad_count"]

        total_good = summary["good_count"].sum()
        total_bad = summary["bad_count"].sum()

        summary["good_dist"] = (summary["good_count"] + self.smoothing) / (total_good + self.smoothing * len(summary))
        summary["bad_dist"] = (summary["bad_count"] + self.smoothing) / (total_bad + self.smoothing * len(summary))
        summary["woe"] = np.log(summary["good_dist"] / summary["bad_dist"])
        summary["iv_component"] = (summary["good_dist"] - summary["bad_dist"]) * summary["woe"]
        summary["bad_rate"] = summary["bad_count"] / summary["total_count"].clip(lower=1)
        summary["feature"] = feature
        return summary[
            [
                "feature",
                "bin_label",
                "total_count",
                "good_count",
                "bad_count",
                "good_dist",
                "bad_dist",
                "woe",
                "iv_component",
                "bad_rate",
            ]
        ]


def classify_iv(iv_value: float) -> str:
    if iv_value < 0.02:
        return "useless"
    if iv_value < 0.10:
        return "weak"
    if iv_value < 0.30:
        return "medium"
    return "strong"
