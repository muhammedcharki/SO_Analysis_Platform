"""
data_analysis.py
================
Exploratory data analysis: descriptive statistics, frequency tables, group-by
aggregation, correlation and two-column relationship analysis.

Functional Requirement 3 lives here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data_loader import infer_semantic_type, numeric_frame, to_numeric


# --------------------------------------------------------------------------- #
# Descriptive statistics
# --------------------------------------------------------------------------- #


def descriptive_table(frame: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Mean, median, mode, standard deviation, minimum and maximum per column."""
    columns = columns if columns is not None else list(frame.columns)
    rows = []
    for column in columns:
        series = to_numeric(frame[column]).dropna()
        if series.empty:
            continue
        modes = series.mode()
        rows.append({
            "Column": column,
            "Count": int(series.count()),
            "Mean": round(float(series.mean()), 4),
            "Median": round(float(series.median()), 4),
            "Mode": round(float(modes.iloc[0]), 4) if not modes.empty else np.nan,
            "Std": round(float(series.std()), 4) if len(series) > 1 else 0.0,
            "Min": round(float(series.min()), 4),
            "Max": round(float(series.max()), 4),
            "Range": round(float(series.max() - series.min()), 4),
            "Skew": round(float(series.skew()), 4) if len(series) > 2 else 0.0,
        })
    return pd.DataFrame(rows)


def frequency_table(frame: pd.DataFrame, column: str, top_n: int = 20,
                    include_missing: bool = True) -> pd.DataFrame:
    """How often each value of a column appears, with its percentage."""
    series = frame[column]
    if pd.api.types.is_numeric_dtype(series) and series.nunique() > 50:
        series = pd.cut(series, bins=min(10, max(3, series.nunique() // 5)),
                        include_lowest=True).astype(str)
    counts = series.astype("string")
    if include_missing:
        counts = counts.fillna("<missing>")
    counts = counts.value_counts(dropna=not include_missing).head(top_n)
    table = counts.rename_axis("Value").reset_index(name="Count")
    total = max(int(counts.sum()), 1)
    table["Percent"] = (table["Count"] / total * 100).round(2)
    table["Cumulative %"] = table["Percent"].cumsum().round(2)
    return table


def groupby_aggregate(frame: pd.DataFrame, by: str, value: str | None,
                      aggregation: str = "mean", top_n: int = 20) -> pd.DataFrame:
    """Group by one column and aggregate another (or simply count rows)."""
    if by not in frame.columns:
        raise KeyError(f"Column '{by}' is not in the dataset.")
    if aggregation == "count" or not value:
        table = (frame.groupby(by, dropna=False).size()
                 .rename("Count").reset_index().sort_values("Count", ascending=False))
        return table.head(top_n).reset_index(drop=True)

    if value not in frame.columns:
        raise KeyError(f"Column '{value}' is not in the dataset.")
    working = frame[[by]].copy()
    working["__value"] = to_numeric(frame[value])
    grouped = working.groupby(by, dropna=False)["__value"]
    result = grouped.agg(aggregation).rename("Result").reset_index()
    counts = working.groupby(by, dropna=False)["__value"].count().rename("Rows used").reset_index()
    result = result.merge(counts, on=by, how="left")
    result = result.sort_values("Result", ascending=False).head(top_n)
    return result.reset_index(drop=True)


def value_counts_frame(frame: pd.DataFrame, column: str, top_n: int = 20) -> pd.DataFrame:
    """Alias used by the UI for a quick 'top values' table."""
    return frequency_table(frame, column, top_n=top_n)


# --------------------------------------------------------------------------- #
# Correlation
# --------------------------------------------------------------------------- #


def correlation_matrix(frame: pd.DataFrame, columns: list[str] | None = None,
                       method: str = "pearson") -> pd.DataFrame:
    """Correlation matrix of the numeric columns that hold enough data."""
    numeric = numeric_frame(frame, columns)
    usable = [c for c in numeric.columns if numeric[c].notna().sum() >= 3 and numeric[c].nunique() > 1]
    if len(usable) < 2:
        return pd.DataFrame()
    matrix = numeric[usable].corr(method=method, numeric_only=True)
    return matrix.round(3)


def top_correlations(matrix: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """The strongest (absolute) correlations in a matrix, without duplicates."""
    if matrix.empty:
        return pd.DataFrame()
    pairs = []
    columns = list(matrix.columns)
    for i, first in enumerate(columns):
        for second in columns[i + 1:]:
            value = matrix.loc[first, second]
            if pd.isna(value):
                continue
            pairs.append({"Column A": first, "Column B": second,
                          "Correlation": round(float(value), 3),
                          "Strength": correlation_strength(float(value))})
    table = pd.DataFrame(pairs)
    if table.empty:
        return table
    table["abs"] = table["Correlation"].abs()
    return table.sort_values("abs", ascending=False).drop(columns="abs").head(k).reset_index(drop=True)


def correlation_strength(value: float) -> str:
    """A word for a correlation coefficient."""
    magnitude = abs(value)
    if magnitude >= 0.7:
        return "strong"
    if magnitude >= 0.4:
        return "moderate"
    if magnitude >= 0.2:
        return "weak"
    return "very weak"


def eta_squared(categories: pd.Series, values: pd.Series) -> float:
    """Share of a numeric column's variance explained by a categorical column."""
    data = pd.DataFrame({"cat": categories, "val": to_numeric(values)}).dropna()
    if data.empty or data["cat"].nunique() < 2:
        return 0.0
    overall = data["val"].var(ddof=0)
    if not overall or np.isnan(overall):
        return 0.0
    grouped = data.groupby("cat")["val"]
    between = sum(len(g) * (g.mean() - data["val"].mean()) ** 2 for _, g in grouped) / len(data)
    return float(max(0.0, min(1.0, between / overall)))


# --------------------------------------------------------------------------- #
# Two-column relationships
# --------------------------------------------------------------------------- #


def relationship_analysis(frame: pd.DataFrame, first: str, second: str) -> dict:
    """Describe how two selected columns relate to each other."""
    if first not in frame.columns or second not in frame.columns:
        raise KeyError("One of the selected columns is not in the dataset.")
    if first == second:
        raise ValueError("Pick two different columns to study a relationship.")

    type_a = infer_semantic_type(frame[first], first)
    type_b = infer_semantic_type(frame[second], second)
    both_numeric = type_a == "numeric" and type_b == "numeric"

    if both_numeric:
        pair = pd.DataFrame({first: to_numeric(frame[first]), second: to_numeric(frame[second])}).dropna()
        if len(pair) < 3:
            return {"kind": "numeric", "summary": "Not enough complete rows for a correlation.",
                    "tables": {}, "pearson": np.nan, "spearman": np.nan}
        pearson = float(pair[first].corr(pair[second]))
        spearman = float(pair[first].corr(pair[second], method="spearman"))
        table = pd.DataFrame({
            "Measure": ["Rows compared", "Pearson r", "Spearman rho", "Strength (Pearson)"],
            "Value": [len(pair), round(pearson, 4), round(spearman, 4), correlation_strength(pearson)],
        })
        summary = (
            f"{first} and {second} have a {correlation_strength(pearson)} "
            f"{'positive' if pearson >= 0 else 'negative'} linear relationship "
            f"(Pearson r = {pearson:.3f}, Spearman rho = {spearman:.3f}) over {len(pair):,} rows."
        )
        return {"kind": "numeric", "summary": summary, "tables": {"Correlation": table},
                "pearson": pearson, "spearman": spearman}

    # One categorical side (or both): group the numeric column by the category.
    if both_numeric is False and type_a == "numeric" and type_b != "numeric":
        numeric_col, categorical_col = first, second
    elif type_a != "numeric" and type_b == "numeric":
        numeric_col, categorical_col = second, first
    else:
        numeric_col, categorical_col = None, first

    if numeric_col is None:
        table = pd.crosstab(frame[first].astype("string"), frame[second].astype("string"))
        return {"kind": "categorical", "summary":
                f"Both columns are categorical: the table shows how often each pair of values occurs "
                f"({table.shape[0]} x {table.shape[1]} combinations).",
                "tables": {"Cross-tabulation": table.reset_index()}}

    grouped = (pd.DataFrame({categorical_col: frame[categorical_col].astype("string"),
                             numeric_col: to_numeric(frame[numeric_col])})
               .dropna()
               .groupby(categorical_col)[numeric_col]
               .agg(["count", "mean", "median", "std", "min", "max"])
               .reset_index()
               .sort_values("mean", ascending=False)
               .head(20))
    score = eta_squared(frame[categorical_col], frame[numeric_col])
    summary = (
        f"{categorical_col} explains about {score * 100:.1f}% of the variance of {numeric_col} "
        f"(eta squared = {score:.3f}). The table shows the {len(grouped)} largest groups by mean."
    )
    return {"kind": "mixed", "summary": summary, "tables": {"Group summary": grouped},
            "eta_squared": score}


def multi_column_profile(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """A compact profile of several selected columns at once."""
    rows = []
    for column in columns:
        series = frame[column]
        numeric = to_numeric(series)
        rows.append({
            "Column": column,
            "Detected type": infer_semantic_type(series, column),
            "Non-null": int(series.notna().sum()),
            "Missing %": round(float(series.isna().mean() * 100), 2),
            "Unique": int(series.nunique(dropna=True)),
            "Mean": round(float(numeric.mean()), 3) if numeric.notna().sum() else np.nan,
            "Median": round(float(numeric.median()), 3) if numeric.notna().sum() else np.nan,
            "Top value": (series.astype("string").value_counts().index[0]
                          if series.notna().any() else ""),
        })
    return pd.DataFrame(rows)


def split_multiselect(series: pd.Series, separator: str = ";") -> pd.Series:
    """Count the individual choices inside 'a;b;c' style cells."""
    exploded = (
        series.dropna().astype(str)
        .str.split(separator)
        .explode()
        .str.strip()
    )
    exploded = exploded[(exploded != "") & exploded.notna()]
    return exploded.value_counts()


def binned_counts(frame: pd.DataFrame, column: str, bins: int = 8) -> pd.DataFrame:
    """Frequency table of a numeric column split into equal-width bins."""
    numeric = to_numeric(frame[column]).dropna()
    if numeric.empty:
        return pd.DataFrame()
    cut = pd.cut(numeric, bins=bins, include_lowest=True)
    table = cut.value_counts().sort_index().rename_axis("Range").reset_index(name="Count")
    table["Percent"] = (table["Count"] / table["Count"].sum() * 100).round(2)
    return table
