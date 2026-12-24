"""
data_cleaning.py
================
Detecting and fixing data quality problems.

Every function takes a DataFrame and returns a new one (plus, where useful, a
small report describing what changed). No function mutates the caller's frame,
so the app can always show "before" and "after" and let the user undo by
reloading the original upload.

Functional Requirement 2 lives here.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

from . import config
from .data_loader import infer_semantic_type, to_numeric


# --------------------------------------------------------------------------- #
# Missing values
# --------------------------------------------------------------------------- #


def missing_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Count and percentage of missing values for every column."""
    total = max(len(frame), 1)
    counts = frame.isna().sum()
    table = pd.DataFrame({
        "Column": counts.index,
        "Missing": counts.to_numpy(),
        "Missing %": (counts.to_numpy() / total * 100).round(2),
        "Detected type": [infer_semantic_type(frame[c], c) for c in counts.index],
    })
    return table.sort_values("Missing", ascending=False).reset_index(drop=True)


def impute_column(frame: pd.DataFrame, column: str, strategy: str,
                  constant: object | None = None) -> tuple[pd.DataFrame, str]:
    """Fill the missing values of one column with the chosen strategy.

    Strategies: mean, median, mode, constant.  Mean/median are only allowed on
    numeric data; the app checks that before calling, and this function raises
    a readable error if it is asked to do something impossible.
    """
    if column not in frame.columns:
        raise KeyError(f"Column '{column}' is not in the dataset.")
    out = frame.copy()
    series = out[column]
    missing_before = int(series.isna().sum())
    if missing_before == 0:
        return out, f"'{column}' has no missing values - nothing to fill."

    strategy = strategy.lower().strip()
    if strategy in {"mean", "median"}:
        numeric = to_numeric(series)
        if numeric.notna().sum() == 0:
            raise ValueError(
                f"'{column}' is not numeric, so its {strategy} cannot be computed. "
                "Use mode or a constant instead."
            )
        value = numeric.mean() if strategy == "mean" else numeric.median()
        out[column] = series.where(series.notna(), value)
        return out, f"Filled {missing_before} missing values in '{column}' with the {strategy} ({value:.4g})."

    if strategy == "mode":
        modes = series.mode(dropna=True)
        if modes.empty:
            raise ValueError(f"'{column}' has no values at all, so it has no mode.")
        out[column] = series.where(series.notna(), modes.iloc[0])
        return out, f"Filled {missing_before} missing values in '{column}' with the mode ('{modes.iloc[0]}')."

    if strategy == "constant":
        fill = 0 if constant in (None, "") else constant
        out[column] = series.where(series.notna(), fill)
        return out, f"Filled {missing_before} missing values in '{column}' with the constant '{fill}'."

    raise ValueError(f"Unknown strategy '{strategy}'. Choose mean, median, mode or constant.")


def drop_missing_rows(frame: pd.DataFrame, columns: list[str] | None = None,
                      how: str = "any") -> tuple[pd.DataFrame, str]:
    """Remove rows that contain missing values in the selected columns."""
    columns = columns or list(frame.columns)
    before = len(frame)
    out = frame.dropna(subset=columns, how=how)
    removed = before - len(out)
    return out.reset_index(drop=True), (
        f"Removed {removed} rows with missing values in {len(columns)} column(s)."
    )


def drop_columns(frame: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, str]:
    """Remove whole columns."""
    present = [c for c in columns if c in frame.columns]
    if not present:
        return frame, "No columns were selected, so nothing was removed."
    out = frame.drop(columns=present)
    return out, f"Removed {len(present)} column(s): {', '.join(present[:8])}" + (
        " ..." if len(present) > 8 else "")


# --------------------------------------------------------------------------- #
# Duplicates
# --------------------------------------------------------------------------- #


def _as_text(value) -> str:
    """One cell as text, with missing values rendered as an empty string.

    pandas 3 keeps missing values as NA inside a text column, so a plain
    astype(str) still leaves floats in the row and joining them fails.
    """
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def _row_keys(frame: pd.DataFrame, separator: str = "|") -> pd.Series:
    """Join every row into one comparable string, missing values as empty text."""
    joined = [separator.join(_as_text(v) for v in row)
              for row in frame.itertuples(index=False, name=None)]
    return pd.Series(joined, index=frame.index, dtype=object)


def exact_duplicates(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows that are exact copies of an earlier row."""
    mask = frame.duplicated(keep="first")
    return frame[mask]


def remove_exact_duplicates(frame: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Drop exact duplicate rows, keeping the first occurrence."""
    before = len(frame)
    out = frame.drop_duplicates(keep="first").reset_index(drop=True)
    return out, f"Removed {before - len(out)} exact duplicate rows."


def near_duplicates(frame: pd.DataFrame, ignore_columns: list[str] | None = None
                    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rows that match on every column except the ignored ones.

    This is the "partial duplicate" case: the same record entered twice with a
    different identifier. Returns (all rows involved, one representative per
    duplicate group).
    """
    ignore = [c for c in (ignore_columns or []) if c in frame.columns]
    compare = frame.drop(columns=ignore) if ignore else frame
    if compare.shape[1] == 0:
        return pd.DataFrame(), pd.DataFrame()
    duplicated_mask = compare.duplicated(keep=False)
    involved = frame[duplicated_mask]
    if involved.empty:
        return involved, involved
    representatives = (
        frame[duplicated_mask]
        .assign(**{"__group_key": _row_keys(compare[duplicated_mask])})
        .drop_duplicates(subset="__group_key")
        .drop(columns="__group_key")
    )
    return involved, representatives


def remove_near_duplicates(frame: pd.DataFrame, ignore_columns: list[str] | None = None
                           ) -> tuple[pd.DataFrame, str]:
    """Drop partial duplicates, keeping the first row of each group."""
    ignore = [c for c in (ignore_columns or []) if c in frame.columns]
    before = len(frame)
    subset = [c for c in frame.columns if c not in ignore]
    if not subset:
        return frame, "Every column is ignored, so no comparison is possible."
    out = frame.drop_duplicates(subset=subset, keep="first").reset_index(drop=True)
    return out, f"Removed {before - len(out)} partial duplicate rows (compared on {len(subset)} columns)."


def fuzzy_duplicates(frame: pd.DataFrame, columns: list[str], threshold: float = 0.9,
                     limit: int = 1500) -> pd.DataFrame:
    """Find text rows that are *almost* identical (typing mistakes, spacing).

    Only the first `limit` rows are compared so the search stays fast on large
    files. Returns a table of candidate pairs with their similarity score.
    """
    columns = [c for c in columns if c in frame.columns]
    if not columns or len(frame) < 2:
        return pd.DataFrame()
    sample = frame[columns].head(limit)
    keys = [key.lower().strip() for key in _row_keys(sample, separator=" | ")]
    pairs = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            score = SequenceMatcher(None, keys[i], keys[j]).ratio()
            if score >= threshold:
                pairs.append({
                    "Row A": frame.index[i],
                    "Row B": frame.index[j],
                    "Similarity": round(score, 3),
                    "Value A": keys[i][:80],
                    "Value B": keys[j][:80],
                })
                if len(pairs) >= 200:
                    return pd.DataFrame(pairs)
    return pd.DataFrame(pairs)


# --------------------------------------------------------------------------- #
# Outliers (IQR method)
# --------------------------------------------------------------------------- #


def iqr_bounds(series: pd.Series, multiplier: float = 1.5) -> dict:
    """Q1, Q3, IQR and the lower/upper fences for one numeric column."""
    numeric = to_numeric(series).dropna()
    if numeric.empty:
        return {"q1": np.nan, "q3": np.nan, "iqr": np.nan,
                "lower": np.nan, "upper": np.nan, "count": 0, "pct": 0.0}
    q1 = float(numeric.quantile(0.25))
    q3 = float(numeric.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    outliers = int(((numeric < lower) | (numeric > upper)).sum())
    return {
        "q1": round(q1, 4), "q3": round(q3, 4), "iqr": round(iqr, 4),
        "lower": round(lower, 4), "upper": round(upper, 4),
        "count": outliers, "pct": round(outliers / len(numeric) * 100, 2),
    }


def outlier_summary(frame: pd.DataFrame, columns: list[str] | None = None,
                    multiplier: float = 1.5) -> pd.DataFrame:
    """IQR outlier table for every selected numeric column."""
    columns = columns if columns is not None else [
        c for c in frame.columns if infer_semantic_type(frame[c], c) == "numeric"
    ]
    rows = []
    for column in columns:
        stats = iqr_bounds(frame[column], multiplier)
        if np.isnan(stats["q1"]):
            continue
        rows.append({"Column": column, **{k: stats[k] for k in
                                          ("q1", "q3", "iqr", "lower", "upper", "count", "pct")}})
    table = pd.DataFrame(rows)
    if not table.empty:
        table = table.sort_values("count", ascending=False).reset_index(drop=True)
    return table


def outlier_mask(frame: pd.DataFrame, column: str, multiplier: float = 1.5) -> pd.Series:
    """Boolean mask of the rows that fall outside the IQR fences."""
    numeric = to_numeric(frame[column])
    stats = iqr_bounds(frame[column], multiplier)
    if np.isnan(stats["lower"]):
        return pd.Series(False, index=frame.index)
    return (numeric < stats["lower"]) | (numeric > stats["upper"])


def treat_outliers(frame: pd.DataFrame, column: str, method: str,
                   multiplier: float = 1.5) -> tuple[pd.DataFrame, str]:
    """Handle outliers in one column: keep, remove, cap or mark as missing."""
    method = method.lower()
    if method == "keep":
        return frame, f"Kept the outliers in '{column}' (no change)."
    mask = outlier_mask(frame, column, multiplier)
    count = int(mask.sum())
    if count == 0:
        return frame, f"'{column}' has no outliers with a {multiplier} x IQR fence."
    out = frame.copy()
    if method == "remove":
        out = out.loc[~mask].reset_index(drop=True)
        return out, f"Removed {count} outlier rows from '{column}'."
    if method == "cap":
        stats = iqr_bounds(frame[column], multiplier)
        numeric = to_numeric(out[column])
        out[column] = numeric.clip(lower=stats["lower"], upper=stats["upper"])
        return out, f"Capped {count} outliers in '{column}' to [{stats['lower']}, {stats['upper']}]."
    if method in {"mark missing", "nan"}:
        out.loc[mask, column] = np.nan
        return out, f"Replaced {count} outliers in '{column}' with missing values."
    raise ValueError(f"Unknown outlier method '{method}'.")


# --------------------------------------------------------------------------- #
# Data types and text formatting
# --------------------------------------------------------------------------- #

CONVERSION_TARGETS = ["numeric (float)", "integer", "datetime", "category", "text"]


def convert_column_type(frame: pd.DataFrame, column: str, target: str
                        ) -> tuple[pd.DataFrame, str]:
    """Convert one column to a different data type, reporting what was lost."""
    if column not in frame.columns:
        raise KeyError(f"Column '{column}' is not in the dataset.")
    out = frame.copy()
    series = out[column]
    before = str(series.dtype)

    if target.startswith("numeric"):
        converted = to_numeric(series)
        lost = int(series.notna().sum() - converted.notna().sum())
        out[column] = converted
        message = f"Converted '{column}' from {before} to numeric."
        if lost:
            message += f" {lost} value(s) could not be read as numbers and became missing."
        return out, message

    if target == "integer":
        converted = to_numeric(series)
        out[column] = converted.round().astype("Int64")
        return out, f"Converted '{column}' from {before} to integer."

    if target == "datetime":
        try:
            converted = pd.to_datetime(series, errors="coerce", format="mixed")
        except (ValueError, TypeError):
            converted = pd.to_datetime(series, errors="coerce")
        lost = int(series.notna().sum() - converted.notna().sum())
        out[column] = converted
        message = f"Converted '{column}' from {before} to datetime."
        if lost:
            message += f" {lost} value(s) were not valid dates and became missing."
        return out, message

    if target == "category":
        out[column] = series.astype("category")
        return out, f"Converted '{column}' from {before} to category."

    if target == "text":
        out[column] = series.astype("string")
        return out, f"Converted '{column}' from {before} to text."

    raise ValueError(f"Unknown target type '{target}'.")


def normalize_text(frame: pd.DataFrame, column: str, mode: str) -> tuple[pd.DataFrame, str]:
    """Standardise the spelling of a text column: trim, case, collapse spaces."""
    if column not in frame.columns:
        raise KeyError(f"Column '{column}' is not in the dataset.")
    out = frame.copy()
    series = out[column].astype("string")
    cleaned = series.str.replace(r"\s+", " ", regex=True).str.strip()
    if mode == "lower":
        cleaned = cleaned.str.lower()
    elif mode == "upper":
        cleaned = cleaned.str.upper()
    elif mode == "title":
        cleaned = cleaned.str.title()
    elif mode != "trim":
        raise ValueError(f"Unknown text normalisation mode '{mode}'.")
    changed = int((series.fillna("") != cleaned.fillna("")).sum())
    out[column] = cleaned
    return out, f"Normalised {changed} value(s) in '{column}' ({mode})."


def detect_inconsistent_text(frame: pd.DataFrame, columns: list[str] | None = None,
                             top: int = 5) -> pd.DataFrame:
    """Find columns whose text values differ only by case or extra spaces."""
    candidates = columns if columns is not None else [
        c for c in frame.columns
        if infer_semantic_type(frame[c], c) in {"categorical", "text"}
    ]
    rows = []
    for column in candidates:
        series = frame[column].dropna().astype(str)
        if series.empty or series.nunique() > 2000:
            # free text and identifiers are not categories; comparing their
            # spellings would be meaningless and slow.
            continue
        whitespace = int((series != series.str.strip()).sum())
        double_space = int(series.str.contains(r"\s{2,}", regex=True).sum())
        # values that collapse into the same lowercase form but were spelled
        # differently -> case variants
        variant_map: dict[str, set[str]] = {}
        for value in series.unique():
            variant_map.setdefault(value.strip().lower(), set()).add(value)
        variants = {k: v for k, v in variant_map.items() if len(v) > 1}
        case_groups = len(variants)
        if whitespace or double_space or case_groups:
            examples = list(variants.values())[:2]
            example_text = "; ".join(" / ".join(sorted(v)[:3]) for v in examples)
            rows.append({
                "Column": column,
                "Values with extra spaces": whitespace,
                "Values with double spaces": double_space,
                "Case-variant groups": case_groups,
                "Examples": example_text[:90],
            })
    table = pd.DataFrame(rows)
    if not table.empty:
        table = table.sort_values("Case-variant groups", ascending=False).head(top * 4)
    return table


def unknown_marker_counts(frame: pd.DataFrame) -> pd.DataFrame:
    """Count placeholder answers such as 'Unknown', 'N/A' or 'Not Specified'."""
    rows = []
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series):
            continue
        lowered = series.dropna().astype(str).str.strip().str.lower()
        hits = int(lowered.isin(config.UNKNOWN_MARKERS).sum())
        if hits:
            rows.append({"Column": column, "Placeholder values": hits,
                         "Examples": ", ".join(sorted(set(lowered[lowered.isin(config.UNKNOWN_MARKERS)]))[:4])})
    table = pd.DataFrame(rows)
    if not table.empty:
        table = table.sort_values("Placeholder values", ascending=False).reset_index(drop=True)
    return table


def sentinel_value_counts(frame: pd.DataFrame) -> pd.DataFrame:
    """Numeric columns holding obvious placeholder numbers (999, -1, ...)."""
    rows = []
    for column in frame.columns:
        numeric = to_numeric(frame[column])
        if numeric.notna().sum() == 0:
            continue
        hits = int(numeric.isin(config.SENTINEL_VALUES).sum())
        negatives = int((numeric < 0).sum())
        if hits or negatives:
            rows.append({"Column": column, "Placeholder numbers": hits,
                         "Negative values": negatives})
    return pd.DataFrame(rows)


def detect_implausible_values(frame: pd.DataFrame, column: str,
                              min_value: float | None = None,
                              max_value: float | None = None) -> pd.DataFrame:
    """Rows whose value is outside a plausible range (or not a number at all)."""
    numeric = to_numeric(frame[column])
    text = frame[column].astype(str)
    unparsed = frame[column].notna() & numeric.isna()
    mask = pd.Series(False, index=frame.index)
    if min_value is not None:
        mask |= numeric < min_value
    if max_value is not None:
        mask |= numeric > max_value
    mask |= unparsed
    return frame.loc[mask]


def clean_text_keys(frame: pd.DataFrame, column: str) -> pd.Series:
    """A comparable version of a text column (trimmed, collapsed, lowercased)."""
    return (
        frame[column].astype("string")
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.lower()
    )


def value_variants(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Every spelling of the same value, grouped by its cleaned form."""
    cleaned = clean_text_keys(frame, column)
    table = (
        pd.DataFrame({"cleaned": cleaned, "original": frame[column].astype(str)})
        .dropna(subset=["cleaned"])
        .drop_duplicates()
        .groupby("cleaned")["original"]
        .agg(lambda values: sorted(set(values)))
        .reset_index()
    )
    table["variants"] = table["original"].apply(len)
    return table.sort_values("variants", ascending=False).reset_index(drop=True)


def clean_numeric_column(frame: pd.DataFrame, column: str) -> pd.Series:
    """Numbers with stray spaces and commas removed (' 42 ' -> 42)."""
    series = frame[column]
    if pd.api.types.is_numeric_dtype(series):
        return series
    text = series.astype(str).str.replace(",", "", regex=False).str.strip()
    text = text.replace({"": np.nan, "nan": np.nan, "None": np.nan})
    return pd.to_numeric(text, errors="coerce")


def is_probably_identifier(frame: pd.DataFrame, column: str) -> bool:
    """True when a column is a row identifier rather than a measurement."""
    series = frame[column]
    if len(series) == 0:
        return False
    unique_ratio = series.nunique(dropna=True) / max(series.notna().sum(), 1)
    name = column.lower()
    return unique_ratio > 0.95 and bool(re.search(r"(id|uuid|key|code)$", name))
