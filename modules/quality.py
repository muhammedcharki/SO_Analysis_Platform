"""
quality.py
==========
The automatic data quality report (a bonus feature).

`build_quality_report` looks at the dataset once and returns everything the
Dashboard and the PDF report need: a 0-100 score, a list of named checks with
their status, and a per-column issue table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data_cleaning import (
    detect_inconsistent_text,
    iqr_bounds,
    missing_summary,
    sentinel_value_counts,
    unknown_marker_counts,
)
from .data_loader import column_groups, infer_semantic_type, to_numeric


def _status(ok: bool, warn: bool = False) -> str:
    if ok:
        return "pass"
    return "warning" if warn else "fail"


def build_quality_report(frame: pd.DataFrame) -> dict:
    """Full quality assessment of a DataFrame."""
    rows = max(len(frame), 1)
    columns = max(frame.shape[1], 1)
    groups = column_groups(frame)
    missing = missing_summary(frame)
    total_missing = int(frame.isna().sum().sum())
    missing_pct = total_missing / (rows * columns) * 100
    duplicates = int(frame.duplicated().sum())
    duplicate_pct = duplicates / rows * 100

    constant_columns = [c for c in frame.columns if frame[c].nunique(dropna=False) <= 1]
    high_missing_columns = missing[missing["Missing %"] > config.HIGH_MISSING_PCT]["Column"].tolist()

    text_issues = detect_inconsistent_text(frame)
    placeholders = unknown_marker_counts(frame)
    sentinels = sentinel_value_counts(frame)

    numeric_columns = groups["numeric"]
    outlier_heavy: list[str] = []
    outlier_total = 0
    for column in numeric_columns[:60]:
        stats = iqr_bounds(frame[column])
        outlier_total += stats["count"]
        if stats["pct"] > 5:
            outlier_heavy.append(column)

    numeric_as_text = [
        c for c in frame.columns
        if infer_semantic_type(frame[c], c) == "numeric"
        and not pd.api.types.is_numeric_dtype(frame[c])
    ]

    # ---- named checks -----------------------------------------------------
    checks = [
        {"Check": "Missing values", "Result": _status(total_missing == 0, missing_pct < 10),
         "Detail": f"{total_missing:,} missing cells ({missing_pct:.2f}% of the table)"},
        {"Check": "Duplicate rows", "Result": _status(duplicates == 0, duplicate_pct < 1),
         "Detail": f"{duplicates:,} exact duplicate rows ({duplicate_pct:.2f}%)"},
        {"Check": "Constant columns", "Result": _status(not constant_columns, len(constant_columns) <= 2),
         "Detail": f"{len(constant_columns)} column(s) hold a single value"
                   + (f": {', '.join(constant_columns[:5])}" if constant_columns else "")},
        {"Check": "Columns above 40% missing",
         "Result": _status(not high_missing_columns, len(high_missing_columns) <= 2),
         "Detail": f"{len(high_missing_columns)} column(s)"
                   + (f": {', '.join(high_missing_columns[:5])}" if high_missing_columns else "")},
        {"Check": "Text formatting", "Result": _status(text_issues.empty),
         "Detail": f"{0 if text_issues.empty else len(text_issues)} column(s) contain values that differ "
                   "only by case or spacing"},
        {"Check": "Placeholder answers", "Result": _status(placeholders.empty),
         "Detail": f"{0 if placeholders.empty else len(placeholders)} column(s) contain Unknown / N/A style values"},
        {"Check": "Placeholder numbers", "Result": _status(sentinels.empty, True),
         "Detail": f"{0 if sentinels.empty else len(sentinels)} column(s) contain sentinel numbers (999, -1, ...)"},
        {"Check": "Outliers (IQR)", "Result": _status(outlier_total == 0, len(outlier_heavy) <= 2),
         "Detail": f"{outlier_total:,} outlier values in numeric columns; "
                   f"{len(outlier_heavy)} column(s) above 5% outliers"},
        {"Check": "Numbers stored as text", "Result": _status(not numeric_as_text, True),
         "Detail": f"{len(numeric_as_text)} column(s) hold numeric values in a text column"
                   + (f": {', '.join(numeric_as_text[:5])}" if numeric_as_text else "")},
        {"Check": "Empty dataset", "Result": _status(rows > 0 and columns > 0),
         "Detail": f"{rows:,} rows x {columns} columns"},
    ]

    # ---- score ------------------------------------------------------------
    penalty = 0.0
    penalty += min(30.0, missing_pct * 1.5)
    penalty += min(20.0, duplicate_pct * 4)
    penalty += min(10.0, len(constant_columns) * 2.0)
    penalty += min(10.0, len(high_missing_columns) * 1.5)
    penalty += min(10.0, len(text_issues) * 1.0)
    penalty += min(10.0, len(placeholders) * 1.0)
    penalty += min(10.0, len(outlier_heavy) * 1.0)
    penalty += min(5.0, len(numeric_as_text) * 1.0)
    score = float(max(0.0, min(100.0, 100.0 - penalty)))

    # ---- per column issues ------------------------------------------------
    issue_rows = []
    for column in frame.columns:
        issues: list[str] = []
        series = frame[column]
        miss = float(series.isna().mean() * 100)
        if miss > 0:
            issues.append(f"{miss:.1f}% missing")
        if series.nunique(dropna=False) <= 1:
            issues.append("constant")
        if column in numeric_as_text:
            issues.append("numbers stored as text")
        if not text_issues.empty and column in text_issues["Column"].values:
            issues.append("inconsistent text formatting")
        if not placeholders.empty and column in placeholders["Column"].values:
            issues.append("placeholder answers")
        if column in outlier_heavy:
            issues.append("many outliers")
        numeric = to_numeric(series)
        if numeric.notna().sum() and int((numeric < 0).sum()) > 0 and infer_semantic_type(series, column) == "numeric":
            issues.append(f"{int((numeric < 0).sum())} negative value(s)")
        if issues:
            issue_rows.append({
                "Column": column,
                "Detected type": infer_semantic_type(series, column),
                "Missing %": round(miss, 2),
                "Unique": int(series.nunique(dropna=True)),
                "Issues": ", ".join(issues),
            })

    return {
        "score": score,
        "grade": quality_grade(score),
        "checks": pd.DataFrame(checks),
        "column_issues": pd.DataFrame(issue_rows),
        "missing_table": missing,
        "total_missing": total_missing,
        "missing_pct": round(missing_pct, 2),
        "duplicates": duplicates,
        "duplicate_pct": round(duplicate_pct, 2),
        "constant_columns": constant_columns,
        "outlier_total": outlier_total,
        "groups": groups,
        "rows": rows,
        "columns": columns,
    }


def quality_grade(score: float) -> str:
    """A short label for the quality score."""
    if score >= 90:
        return "Excellent"
    if score >= 75:
        return "Good"
    if score >= 60:
        return "Fair"
    if score >= 40:
        return "Poor"
    return "Critical"


def quality_summary_text(report: dict) -> str:
    """One paragraph a student can quote in the documentation."""
    return (
        f"The dataset scores {report['score']:.0f}/100 ({report['grade']}). "
        f"It contains {report['total_missing']:,} missing cells "
        f"({report['missing_pct']}% of the table), {report['duplicates']:,} exact duplicate rows "
        f"and {report['outlier_total']:,} IQR outliers. "
        f"{len(report['constant_columns'])} column(s) are constant."
    )
