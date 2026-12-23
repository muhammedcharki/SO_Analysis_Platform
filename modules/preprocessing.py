"""
preprocessing.py
================
Turning a cleaned dataset into a model-ready one: imputation, Label Encoding,
One-Hot Encoding, StandardScaler and MinMaxScaler.

Functional Requirement 5 lives here. Scaling is restricted to numeric columns
by construction: `numeric_targets` filters the selection and reports the
columns it refused, so the app can warn instead of failing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from . import config
from .data_loader import infer_semantic_type, to_numeric


def numeric_targets(frame: pd.DataFrame, columns: list[str]) -> tuple[list[str], list[str]]:
    """Split a selection into numeric columns and the ones that cannot be scaled."""
    accepted, rejected = [], []
    for column in columns:
        if column not in frame.columns:
            continue
        numeric = to_numeric(frame[column])
        if numeric.notna().sum() >= 2 and numeric.nunique() > 0:
            accepted.append(column)
        else:
            rejected.append(column)
    return accepted, rejected


def impute_missing(frame: pd.DataFrame, columns: list[str], strategy: str = "mean"
                   ) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Fill missing values with scikit-learn's SimpleImputer.

    Returns the frame, a small before/after table and a message.
    """
    columns = [c for c in columns if c in frame.columns]
    if not columns:
        return frame, pd.DataFrame(), "No columns were selected."

    out = frame.copy()
    numeric_cols, other_cols = numeric_targets(out, columns)
    report_rows = []
    if strategy in {"mean", "median"}:
        targets, skipped = numeric_cols, other_cols
        if not targets:
            return frame, pd.DataFrame(), (
                "Mean/median imputation needs numeric columns; every selected column is "
                "categorical. Use 'most frequent' instead."
            )
    else:
        targets, skipped = columns, []

    imputer_strategy = {"mean": "mean", "median": "median",
                        "most frequent": "most_frequent",
                        "constant": "constant"}.get(strategy, "most_frequent")

    for column in targets:
        before_missing = int(out[column].isna().sum())
        if imputer_strategy in {"mean", "median"}:
            values = to_numeric(out[column]).to_numpy().reshape(-1, 1)
        else:
            values = out[column].astype(object).to_numpy().reshape(-1, 1)
        imputer = SimpleImputer(strategy=imputer_strategy, fill_value=0)
        try:
            filled = imputer.fit_transform(values).ravel()
        except Exception:  # pragma: no cover - defensive
            continue
        if imputer_strategy in {"mean", "median"}:
            out[column] = filled
        else:
            out[column] = pd.Series(filled, index=out.index).where(out[column].isna(), out[column])
        report_rows.append({"Column": column, "Missing before": before_missing,
                            "Missing after": int(out[column].isna().sum()),
                            "Strategy": strategy})

    for column in skipped:
        report_rows.append({"Column": column, "Missing before": int(out[column].isna().sum()),
                            "Missing after": int(out[column].isna().sum()),
                            "Strategy": f"skipped ({strategy} needs numbers)"})

    message = (f"Imputed {len(targets)} column(s) with '{strategy}'. "
               f"{len(skipped)} column(s) were skipped because they are not numeric.")
    return out, pd.DataFrame(report_rows), message


def label_encode(frame: pd.DataFrame, columns: list[str]
                 ) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Encode categories as integers (0, 1, 2, ... in order of appearance)."""
    columns = [c for c in columns if c in frame.columns]
    if not columns:
        return frame, pd.DataFrame(), "No columns were selected."
    out = frame.copy()
    rows = []
    for column in columns:
        series = out[column].astype("string")
        categories = pd.Categorical(series)
        out[column] = pd.Series(categories.codes, index=out.index).replace(-1, np.nan).astype("Int64")
        mapping = pd.DataFrame({
            "Column": column,
            "Value": [str(v) for v in categories.categories],
            "Encoded": range(len(categories.categories)),
        })
        rows.append(mapping)
    table = pd.concat(rows, ignore_index=True)
    return out, table, f"Label encoded {len(columns)} column(s)."


def one_hot_encode(frame: pd.DataFrame, columns: list[str], drop_first: bool = False,
                   max_categories: int = config.MAX_ONEHOT_CATEGORIES
                   ) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """One-Hot encode the selected columns, guarding against huge expansions."""
    columns = [c for c in columns if c in frame.columns]
    if not columns:
        return frame, pd.DataFrame(), "No columns were selected."

    usable, skipped = [], []
    for column in columns:
        unique = frame[column].nunique(dropna=True)
        if unique > max_categories:
            skipped.append((column, unique))
        else:
            usable.append(column)

    if not usable:
        detail = ", ".join(f"{c} ({u} values)" for c, u in skipped)
        return frame, pd.DataFrame(), (
            f"Every selected column has more than {max_categories} distinct values ({detail}), so "
            "one-hot encoding would create thousands of columns. Use Label Encoding instead."
        )

    out = frame.copy()
    before_columns = out.shape[1]
    dummies = pd.get_dummies(out[usable].astype("string"), prefix=usable,
                             drop_first=drop_first, dtype=int)
    out = pd.concat([out.drop(columns=usable), dummies], axis=1)
    table = pd.DataFrame({
        "Original column": usable,
        "New columns": [dummies.filter(like=f"{c}_").shape[1] for c in usable],
    })
    message = (f"One-hot encoded {len(usable)} column(s): {before_columns} -> {out.shape[1]} columns.")
    if skipped:
        message += " Skipped (too many categories): " + ", ".join(c for c, _ in skipped) + "."
    return out, table, message


def scale_columns(frame: pd.DataFrame, columns: list[str], method: str = "standard"
                  ) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """StandardScaler or MinMaxScaler on numeric columns only."""
    accepted, rejected = numeric_targets(frame, columns)
    if not accepted:
        return frame, pd.DataFrame(), (
            "None of the selected columns is numeric, so no scaling was applied. "
            "Scaling only makes sense for numeric data."
        )

    out = frame.copy()
    data = pd.DataFrame({c: to_numeric(out[c]) for c in accepted})
    data = data.dropna(how="all")
    if data.empty:
        return frame, pd.DataFrame(), "The selected numeric columns have no values to scale."

    scaler = StandardScaler() if method == "standard" else MinMaxScaler()
    scaled = pd.DataFrame(scaler.fit_transform(data), columns=accepted, index=data.index)
    for column in accepted:
        out.loc[scaled.index, column] = scaled[column]

    comparison = pd.DataFrame({
        "Column": accepted,
        "Mean before": [round(float(data[c].mean()), 4) for c in accepted],
        "Mean after": [round(float(scaled[c].mean()), 4) for c in accepted],
        "Std before": [round(float(data[c].std()), 4) for c in accepted],
        "Std after": [round(float(scaled[c].std()), 4) for c in accepted],
        "Min after": [round(float(scaled[c].min()), 4) for c in accepted],
        "Max after": [round(float(scaled[c].max()), 4) for c in accepted],
    })
    label = "StandardScaler" if method == "standard" else "MinMaxScaler"
    message = f"{label} applied to {len(accepted)} numeric column(s)."
    if rejected:
        message += f" Skipped non-numeric: {', '.join(rejected[:5])}."
    return out, comparison, message


def numeric_only(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep only the numeric columns, with numeric text converted."""
    columns, _ = numeric_targets(frame, list(frame.columns))
    return pd.DataFrame({c: to_numeric(frame[c]) for c in columns}, index=frame.index)


def encoding_plan(frame: pd.DataFrame, max_categories: int = config.MAX_ONEHOT_CATEGORIES
                  ) -> pd.DataFrame:
    """Suggest an encoding per column, the way a student would explain it."""
    rows = []
    for column in frame.columns:
        semantic = infer_semantic_type(frame[column], column)
        unique = int(frame[column].nunique(dropna=True))
        if semantic == "numeric":
            suggestion = "keep as numeric (scale if needed)"
        elif semantic == "datetime":
            suggestion = "convert to datetime features"
        elif unique <= max_categories:
            suggestion = "One-Hot Encoding"
        elif unique <= 200:
            suggestion = "Label Encoding"
        else:
            suggestion = "high cardinality - drop, hash or keep as text"
        rows.append({"Column": column, "Detected type": semantic,
                     "Unique values": unique, "Suggested treatment": suggestion})
    return pd.DataFrame(rows)
