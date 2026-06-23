from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

TARGET_COL = "target_bad"
EVENT_NAME = "bad"
NON_EVENT_NAME = "good"


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    raw_data: Path
    processed_data: Path
    outputs: Path
    plots: Path
    metrics: Path
    tables: Path
    report: Path
    notebooks: Path


def build_project_paths(project_root: Path, output_root: Path | None = None) -> ProjectPaths:
    resolved_output_root = output_root or (project_root / "outputs")
    return ProjectPaths(
        root=project_root,
        raw_data=project_root / "data" / "raw",
        processed_data=project_root / "data" / "processed",
        outputs=resolved_output_root,
        plots=resolved_output_root / "plots",
        metrics=resolved_output_root / "metrics",
        tables=resolved_output_root / "tables",
        report=project_root / "report",
        notebooks=project_root / "notebooks",
    )


def ensure_directories(paths: Iterable[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def save_dataframe(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".csv":
        df.to_csv(path, index=index)
    elif path.suffix.lower() == ".md":
        path.write_text(df.to_markdown(index=index), encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file suffix for dataframe export: {path.suffix}")


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def percentage(value: float, digits: int = 2) -> str:
    return f"{value * 100:.{digits}f}%"


def basis_points(delta: float) -> str:
    return f"{delta * 10000:.0f} bps"


def render_bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


def recommendation_from_findings(high_count: int, medium_count: int, auc: float, psi: float) -> str:
    if auc < 0.65 or psi > 0.25 or high_count > 0:
        return "Rejected"
    if auc >= 0.65 and psi <= 0.25 and medium_count <= 3:
        return "Conditionally Approved"
    return "Conditionally Approved"


def severity_bucket(score: float, high_threshold: float, medium_threshold: float) -> str:
    if score >= high_threshold:
        return "High"
    if score >= medium_threshold:
        return "Medium"
    return "Low"
