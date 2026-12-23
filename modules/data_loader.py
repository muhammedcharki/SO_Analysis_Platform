"""
data_loader.py
==============
Reading uploaded files and describing them.

Nothing in this module knows the name of a single column: every function works
from whatever the uploaded file contains. That is what makes the application
dynamic (Functional Requirement 1 and the Bonus "automatic data type
detection").
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config

# --------------------------------------------------------------------------- #
# Reading files
# --------------------------------------------------------------------------- #


class DataLoadError(Exception):
    """Raised with a human readable message when a file cannot be read."""


def excel_sheet_names(file_bytes: bytes) -> list[str]:
    """Return the sheet names of an Excel workbook."""
    try:
        with pd.ExcelFile(io.BytesIO(file_bytes)) as book:
            return list(book.sheet_names)
    except Exception as exc:  # pragma: no cover - depends on the file
        raise DataLoadError(
            "This Excel file could not be opened. It may be corrupt or "
            f"password protected. Details: {exc}"
        ) from exc


def read_csv_bytes(file_bytes: bytes) -> pd.DataFrame:
    """Read a CSV file, trying the usual encodings and separators."""
    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        for separator in (None, ",", ";", "\t"):
            try:
                frame = pd.read_csv(
                    io.BytesIO(file_bytes),
                    encoding=encoding,
                    sep=separator,
                    engine="python" if separator is None else "c",
                    low_memory=False,
                )
                if frame.shape[1] == 1 and separator is None:
                    continue  # nothing was actually split
                return sanitize_columns(frame)
            except Exception as exc:  # noqa: BLE001 - we try the next option
                last_error = exc
    raise DataLoadError(
        "The CSV file could not be parsed. Check that it is a text file with a "
        f"header row. Details: {last_error}"
    )


def read_excel_sheet(file_bytes: bytes, sheet_name: str | int = 0) -> pd.DataFrame:
    """Read one sheet of an Excel workbook."""
    try:
        frame = pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name)
    except Exception as exc:  # pragma: no cover - depends on the file
        raise DataLoadError(f"The sheet could not be read. Details: {exc}") from exc
    return sanitize_columns(frame)


def load_dataframe(file_bytes: bytes, file_name: str,
                   sheet_name: str | int | None = None) -> pd.DataFrame:
    """Load CSV or Excel bytes into a DataFrame and tidy the column names."""
    name = (file_name or "").lower()
    if name.endswith((".xlsx", ".xls", ".xlsm")):
        return read_excel_sheet(file_bytes, sheet_name if sheet_name is not None else 0)
    if name.endswith((".csv", ".txt", ".tsv")):
        return read_csv_bytes(file_bytes)
    # Unknown extension: sniff the first bytes.
    if file_bytes[:2] == b"PK":
        return read_excel_sheet(file_bytes, sheet_name if sheet_name is not None else 0)
    return read_csv_bytes(file_bytes)


def sanitize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Strip column names, name unnamed columns, remove duplicate names."""
    frame = frame.copy()
    cleaned: list[str] = []
    seen: dict[str, int] = {}
    for position, column in enumerate(frame.columns, start=1):
        name = str(column).strip()
        if not name or name.lower().startswith("unnamed"):
            name = f"Column_{position}"
        name = re.sub(r"\s+", " ", name)
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        cleaned.append(name)
    frame.columns = cleaned
    return frame


# --------------------------------------------------------------------------- #
# Automatic data type detection
# --------------------------------------------------------------------------- #


@dataclass
class ColumnInfo:
    """Everything the app knows about one column."""

    name: str
    dtype: str
    semantic: str          # numeric | datetime | boolean | categorical | text | identifier
    non_null: int
    missing: int
    missing_pct: float
    unique: int
    unique_ratio: float
    sample: list = field(default_factory=list)

    @property
    def is_numeric(self) -> bool:
        return self.semantic == "numeric"

    @property
    def is_categorical(self) -> bool:
        return self.semantic in {"categorical", "boolean", "text"}


_ID_HINTS = ("id", "uuid", "guid", "key", "code_id", "response")


def _looks_like_identifier(name: str, unique_ratio: float, unique: int) -> bool:
    lowered = name.lower()
    if unique <= 1:
        return False
    if lowered in {"id", "index", "unnamed: 0"}:
        return True
    if unique_ratio > config.HIGH_CARDINALITY_RATIO and unique > 50:
        # A near-unique column is an identifier only when its name says so,
        # otherwise it is free text (comments, addresses, ...).
        return any(hint in lowered for hint in _ID_HINTS)
    return False


def _numeric_like(series: pd.Series) -> tuple[bool, float]:
    """Can this text column be read as numbers? Returns (verdict, ratio)."""
    sample = series.dropna()
    if sample.empty:
        return False, 0.0
    if len(sample) > 5000:
        sample = sample.sample(5000, random_state=0)
    converted = pd.to_numeric(sample.astype(str).str.strip(), errors="coerce")
    ratio = float(converted.notna().mean())
    return ratio >= config.NUMERIC_PARSE_THRESHOLD, ratio


def _datetime_like(series: pd.Series) -> bool:
    sample = series.dropna()
    if sample.empty or len(sample) < 5:
        return False
    if len(sample) > 2000:
        sample = sample.sample(2000, random_state=0)
    try:
        parsed = pd.to_datetime(sample.astype(str), errors="coerce", format="mixed")
    except (ValueError, TypeError):
        return False
    return float(parsed.notna().mean()) >= config.DATETIME_PARSE_THRESHOLD


def infer_semantic_type(series: pd.Series, name: str = "") -> str:
    """Guess what kind of data a column holds, without knowing its name."""
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        unique_ratio = series.nunique(dropna=True) / max(series.notna().sum(), 1)
        if _looks_like_identifier(name, unique_ratio, series.nunique(dropna=True)):
            return "identifier"
        return "numeric"

    text = series.dropna().astype(str)
    unique = text.nunique()
    unique_ratio = unique / max(len(text), 1)
    if unique == 0:
        return "text"
    if unique <= 2 and set(text.str.strip().str.lower().unique()) <= {"true", "false", "yes", "no", "y", "n", "0", "1"}:
        return "boolean"
    # An identifier is an identifier even when it is written with digits:
    # ResponseId, student_id and similar columns must never be treated as a
    # measurement, or they would pollute every statistic and chart.
    if _looks_like_identifier(name, unique_ratio, unique):
        return "identifier"
    numeric_ok, _ = _numeric_like(series)
    if numeric_ok:
        return "numeric"
    if _datetime_like(series):
        return "datetime"
    if unique <= max(50, int(0.05 * len(text))) or unique_ratio < 0.5:
        return "categorical"
    return "text"


def profile_columns(frame: pd.DataFrame) -> list[ColumnInfo]:
    """Build the column profile table used by the Data Explorer page."""
    total = max(len(frame), 1)
    profiles: list[ColumnInfo] = []
    for column in frame.columns:
        series = frame[column]
        non_null = int(series.notna().sum())
        missing = int(series.isna().sum())
        unique = int(series.nunique(dropna=True))
        samples = series.dropna().astype(str).head(3).tolist()
        profiles.append(
            ColumnInfo(
                name=column,
                dtype=str(series.dtype),
                semantic=infer_semantic_type(series, column),
                non_null=non_null,
                missing=missing,
                missing_pct=round(missing / total * 100, 2),
                unique=unique,
                unique_ratio=round(unique / max(non_null, 1), 4),
                sample=samples,
            )
        )
    return profiles


def column_groups(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Group the columns of a DataFrame by detected semantic type."""
    groups: dict[str, list[str]] = {
        "numeric": [], "categorical": [], "datetime": [],
        "boolean": [], "text": [], "identifier": [],
    }
    for info in profile_columns(frame):
        groups.setdefault(info.semantic, []).append(info.name)
    return groups


def numeric_columns(frame: pd.DataFrame) -> list[str]:
    """Numeric columns, including numbers that were stored as text."""
    return column_groups(frame)["numeric"]


def categorical_columns(frame: pd.DataFrame) -> list[str]:
    groups = column_groups(frame)
    return groups["categorical"] + groups["boolean"]


def profile_table(frame: pd.DataFrame) -> pd.DataFrame:
    """A DataFrame version of the column profile, ready for st.dataframe."""
    rows = [
        {
            "Column": info.name,
            "Pandas dtype": info.dtype,
            "Detected type": info.semantic,
            "Non-null": info.non_null,
            "Missing": info.missing,
            "Missing %": info.missing_pct,
            "Unique": info.unique,
            "Example values": " | ".join(info.sample)[:60],
        }
        for info in profile_columns(frame)
    ]
    return pd.DataFrame(rows)


def to_numeric(series: pd.Series) -> pd.Series:
    """Coerce a column to numbers, keeping unparseable values as NaN."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    return pd.to_numeric(series.astype(str).str.strip(), errors="coerce")


def numeric_frame(frame: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Return a DataFrame of numeric-convertible columns only."""
    columns = columns if columns is not None else list(frame.columns)
    out = pd.DataFrame(index=frame.index)
    for column in columns:
        converted = to_numeric(frame[column])
        if converted.notna().sum() >= max(2, int(0.5 * frame[column].notna().sum())):
            out[column] = converted
    return out


def coerce_numeric_like_columns(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Convert text columns that hold numbers into real numbers."""
    frame = frame.copy()
    converted: list[str] = []
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            continue
        ok, _ = _numeric_like(series)
        if ok:
            frame[column] = to_numeric(series)
            converted.append(column)
    return frame, converted


# --------------------------------------------------------------------------- #
# Descriptions used by the Dashboard and the Data Explorer
# --------------------------------------------------------------------------- #


def dataset_overview(frame: pd.DataFrame) -> dict:
    """Headline numbers about a dataset."""
    groups = column_groups(frame)
    cells = frame.shape[0] * max(frame.shape[1], 1)
    missing = int(frame.isna().sum().sum())
    return {
        "rows": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
        "numeric_columns": len(groups["numeric"]),
        "categorical_columns": len(groups["categorical"]) + len(groups["boolean"]),
        "datetime_columns": len(groups["datetime"]),
        "identifier_columns": len(groups["identifier"]),
        "text_columns": len(groups["text"]),
        "missing_cells": missing,
        "missing_pct": round(missing / cells * 100, 2) if cells else 0.0,
        "duplicate_rows": int(frame.duplicated().sum()),
        "memory_mb": round(frame.memory_usage(deep=True).sum() / 1_048_576, 2),
        "constant_columns": int(sum(frame[c].nunique(dropna=False) <= 1 for c in frame.columns)),
    }


def descriptive_statistics(frame: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Count, mean, median, mode, std, min, max, quartiles for numeric columns."""
    numeric = numeric_frame(frame, columns)
    if numeric.empty:
        return pd.DataFrame()
    rows = []
    for column in numeric.columns:
        series = numeric[column].dropna()
        if series.empty:
            continue
        mode_values = series.mode()
        rows.append({
            "Column": column,
            "Count": int(series.count()),
            "Mean": round(float(series.mean()), 4),
            "Median": round(float(series.median()), 4),
            "Mode": round(float(mode_values.iloc[0]), 4) if not mode_values.empty else np.nan,
            "Std": round(float(series.std()), 4) if len(series) > 1 else 0.0,
            "Min": round(float(series.min()), 4),
            "Q1": round(float(series.quantile(0.25)), 4),
            "Q3": round(float(series.quantile(0.75)), 4),
            "Max": round(float(series.max()), 4),
            "Skew": round(float(series.skew()), 4) if len(series) > 2 else 0.0,
        })
    return pd.DataFrame(rows)


def categorical_summary(frame: pd.DataFrame, columns: list[str] | None = None,
                        top_n: int = 5) -> pd.DataFrame:
    """Most frequent values of every categorical column."""
    columns = columns if columns is not None else categorical_columns(frame)
    rows = []
    for column in columns:
        counts = frame[column].astype("string").fillna("<missing>").value_counts().head(top_n)
        rows.append({
            "Column": column,
            "Unique values": int(frame[column].nunique(dropna=True)),
            "Most frequent": "; ".join(f"{idx} ({val})" for idx, val in counts.items()),
        })
    return pd.DataFrame(rows)


def preview(frame: pd.DataFrame, rows: int = 10, tail: bool = False) -> pd.DataFrame:
    """First or last rows of the dataset."""
    return frame.tail(rows) if tail else frame.head(rows)
