"""
visualization.py
================
Building the seven required chart types from user-selected columns, and telling
the user when their choice does not suit the chart (Functional Requirement 4).

Every function returns a Matplotlib figure. The app converts it to PNG once and
uses the same bytes for the screen and for the download, so what the user sees
is exactly what they export.
"""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import config
from .data_analysis import correlation_matrix
from .data_loader import infer_semantic_type, to_numeric

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.autolayout": True,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "font.size": 9,
})

FIGURE_SIZE = (9.0, 4.8)


# --------------------------------------------------------------------------- #
# Validation: does the chosen chart suit the chosen columns?
# --------------------------------------------------------------------------- #


def validate_chart(chart_type: str, frame: pd.DataFrame, x: str | None,
                   y: str | None = None) -> tuple[bool, str, str]:
    """Return (allowed, message, level) where level is 'ok', 'warning' or 'error'."""
    if frame is None or frame.empty:
        return False, "Load a dataset first.", "error"

    if chart_type == "Correlation heatmap":
        numeric = [c for c in frame.columns
                   if infer_semantic_type(frame[c], c) == "numeric"]
        if len(numeric) < 2:
            return False, ("A correlation heatmap needs at least two numeric columns. "
                           f"This dataset has {len(numeric)}."), "error"
        return True, f"Correlation of {min(len(numeric), config.MAX_HEATMAP_COLUMNS)} numeric columns.", "ok"

    if not x or x not in frame.columns:
        return False, "Choose a column for the X axis.", "error"

    type_x = infer_semantic_type(frame[x], x)
    type_y = infer_semantic_type(frame[y], y) if y and y in frame.columns else None

    if chart_type == "Histogram":
        if type_x != "numeric":
            return False, (f"'{x}' is {type_x}, not numeric. A histogram shows the distribution of a "
                           "numeric column - use a bar chart for categories."), "error"
        return True, f"Distribution of '{x}' in {config.MAX_CATEGORIES} bins.", "ok"

    if chart_type == "Bar chart":
        if type_x == "numeric" and frame[x].nunique() > 50:
            return True, (f"'{x}' is numeric with {frame[x].nunique()} distinct values, so the bars will be "
                          "binned into ranges. Pick a categorical column for exact categories."), "warning"
        return True, f"Bar chart of '{x}'.", "ok"

    if chart_type == "Pie chart":
        if type_x == "numeric":
            return False, (f"'{x}' is numeric, so its values cannot be shown as shares of a whole. "
                           "Use a histogram, or a bar chart of counts."), "error"
        unique = frame[x].nunique(dropna=True)
        if unique > 12:
            return True, (f"'{x}' has {unique} distinct values; only the top 12 slices plus 'Other' "
                          "will be drawn so the chart stays readable."), "warning"
        return True, f"Pie chart of '{x}' with {unique} slices.", "ok"

    if chart_type == "Box plot":
        target = y or x
        if infer_semantic_type(frame[target], target) != "numeric":
            return False, (f"'{target}' is not numeric. A box plot needs a numeric column to show "
                           "its quartiles and outliers."), "error"
        return True, f"Box plot of '{target}'.", "ok"

    if chart_type == "Scatter plot":
        if not y:
            return False, "A scatter plot needs both an X and a Y column.", "error"
        if type_x != "numeric" or type_y != "numeric":
            bad = x if type_x != "numeric" else y
            return False, (f"'{bad}' is not numeric. A scatter plot needs two numeric columns; "
                           "for categories use a bar chart or a box plot."), "error"
        return True, f"Scatter of '{x}' against '{y}'.", "ok"

    if chart_type == "Line chart":
        if not y:
            return False, "A line chart needs a Y column (the values to follow).", "error"
        if type_y != "numeric":
            return False, f"'{y}' is not numeric, so it cannot be drawn as a line of values.", "error"
        if type_x == "text" and frame[x].nunique() > 100:
            return True, (f"'{x}' is free text with many values; the line will follow row order, "
                          "which may not be meaningful. A datetime or numeric X axis is better."), "warning"
        return True, f"Line of '{y}' over '{x}'.", "ok"

    return False, f"Unknown chart type '{chart_type}'.", "error"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _top_categories(series: pd.Series, top_n: int = config.MAX_CATEGORIES) -> pd.Series:
    counts = series.astype("string").fillna("<missing>").value_counts()
    if len(counts) <= top_n:
        return counts
    head = counts.head(top_n - 1).copy()
    head.loc["Other"] = counts.iloc[top_n - 1:].sum()
    return head


def _rotate_labels(axis, labels) -> None:
    longest = max((len(str(label)) for label in labels), default=0)
    if longest > 8:
        axis.set_xticklabels(labels, rotation=35, ha="right")


def figure_to_png(figure, dpi: int = 110) -> bytes:
    """Render a figure to PNG bytes (used for display and for download)."""
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    buffer.seek(0)
    return buffer.read()


def empty_figure(message: str):
    """A placeholder figure carrying an explanation instead of a chart."""
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    axis.axis("off")
    axis.text(0.5, 0.5, message, ha="center", va="center", wrap=True,
              fontsize=11, color="#666666")
    return figure


# --------------------------------------------------------------------------- #
# The seven chart builders
# --------------------------------------------------------------------------- #


def histogram(frame: pd.DataFrame, column: str, bins: int = 30, log_scale: bool = False):
    data = to_numeric(frame[column]).dropna()
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    if data.empty:
        plt.close(figure)
        return empty_figure(f"'{column}' has no numeric values to plot.")
    axis.hist(data, bins=bins, color=config.PALETTE[0], edgecolor="white")
    axis.set_title(f"Distribution of {column}")
    axis.set_xlabel(column)
    axis.set_ylabel("Frequency")
    if log_scale and (data > 0).all():
        axis.set_yscale("log")
        axis.set_ylabel("Frequency (log scale)")
    axis.axvline(data.mean(), color=config.PALETTE[3], linestyle="--", linewidth=1.4,
                 label=f"mean {data.mean():,.2f}")
    axis.axvline(data.median(), color=config.PALETTE[2], linestyle=":", linewidth=1.4,
                 label=f"median {data.median():,.2f}")
    axis.legend(frameon=False)
    return figure


def bar_chart(frame: pd.DataFrame, column: str, value: str | None = None,
              aggregation: str = "count", top_n: int = 20, horizontal: bool = False):
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    if value and aggregation != "count":
        working = pd.DataFrame({
            column: frame[column].astype("string").fillna("<missing>"),
            "__value": to_numeric(frame[value]),
        }).dropna(subset=["__value"])
        if working.empty:
            plt.close(figure)
            return empty_figure(f"'{value}' has no numeric values to aggregate.")
        grouped = working.groupby(column)["__value"].agg(aggregation)
        grouped = grouped.sort_values(ascending=False).head(top_n)
        label = f"{aggregation} of {value} by {column}"
    else:
        grouped = _top_categories(frame[column], top_n)
        label = f"Number of rows by {column}"

    if horizontal:
        grouped.sort_values().plot(kind="barh", ax=axis, color=config.PALETTE[0])
        axis.set_xlabel(label)
        axis.set_ylabel(column)
    else:
        grouped.plot(kind="bar", ax=axis, color=config.PALETTE[0])
        axis.set_ylabel(label)
        axis.set_xlabel(column)
        _rotate_labels(axis, grouped.index)
    axis.set_title(label)
    return figure


def pie_chart(frame: pd.DataFrame, column: str, top_n: int = 10):
    counts = _top_categories(frame[column], top_n)
    figure, axis = plt.subplots(figsize=(7.5, 5.2))
    if counts.empty:
        plt.close(figure)
        return empty_figure(f"'{column}' has no values to plot.")
    axis.pie(counts.values, labels=[str(i)[:22] for i in counts.index],
             autopct=lambda pct: f"{pct:.1f}%" if pct >= 3 else "",
             colors=config.PALETTE[:len(counts)], startangle=90,
             wedgeprops={"edgecolor": "white"})
    axis.set_title(f"Share of rows by {column}")
    return figure


def box_plot(frame: pd.DataFrame, numeric_column: str, group_column: str | None = None,
             top_n: int = 12):
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    data = to_numeric(frame[numeric_column])
    if data.notna().sum() == 0:
        plt.close(figure)
        return empty_figure(f"'{numeric_column}' has no numeric values to plot.")
    if group_column and group_column in frame.columns:
        working = pd.DataFrame({
            "group": frame[group_column].astype("string").fillna("<missing>"),
            "value": data,
        }).dropna()
        top_groups = working["group"].value_counts().head(top_n).index
        working = working[working["group"].isin(top_groups)]
        order = working.groupby("group")["value"].median().sort_values().index
        sns.boxplot(data=working, x="group", y="value", order=order, ax=axis,
                    color=config.PALETTE[0], fliersize=3)
        axis.set_xlabel(group_column)
        _rotate_labels(axis, [str(o) for o in order])
        axis.set_title(f"{numeric_column} by {group_column}")
    else:
        sns.boxplot(y=data.dropna(), ax=axis, color=config.PALETTE[0], fliersize=3)
        axis.set_ylabel(numeric_column)
        axis.set_title(f"Box plot of {numeric_column}")
    return figure


def scatter_plot(frame: pd.DataFrame, x: str, y: str, color: str | None = None,
                 sample: int = config.SCATTER_SAMPLE):
    working = pd.DataFrame({"x": to_numeric(frame[x]), "y": to_numeric(frame[y])})
    if color and color in frame.columns:
        working["color"] = frame[color].astype("string").fillna("<missing>")
    working = working.dropna(subset=["x", "y"])
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    if working.empty:
        plt.close(figure)
        return empty_figure(f"'{x}' and '{y}' have no rows where both are numeric.")
    if len(working) > sample:
        working = working.sample(sample, random_state=0)
    if color and "color" in working.columns and working["color"].nunique() <= 8:
        sns.scatterplot(data=working, x="x", y="y", hue="color", ax=axis, s=18, alpha=0.7)
        axis.legend(title=color, frameon=False, fontsize=7)
    else:
        axis.scatter(working["x"], working["y"], s=14, alpha=0.6, color=config.PALETTE[0])
    if len(working) > 2 and working["x"].nunique() > 1:
        try:
            slope, intercept = np.polyfit(working["x"], working["y"], 1)
            xs = np.linspace(working["x"].min(), working["x"].max(), 50)
            axis.plot(xs, slope * xs + intercept, color=config.PALETTE[3], linewidth=1.4,
                      label=f"trend (r={working['x'].corr(working['y']):.2f})")
            axis.legend(frameon=False, fontsize=8)
        except (np.linalg.LinAlgError, ValueError):
            pass
    axis.set_xlabel(x)
    axis.set_ylabel(y)
    axis.set_title(f"{y} against {x}")
    return figure


def line_chart(frame: pd.DataFrame, x: str, y: str, top_n: int = 2000):
    working = pd.DataFrame({"x": frame[x], "y": to_numeric(frame[y])}).dropna()
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    if working.empty:
        plt.close(figure)
        return empty_figure(f"'{x}' and '{y}' have no complete rows to plot.")
    if len(working) > top_n:
        working = working.sort_values("x").iloc[:top_n] if pd.api.types.is_numeric_dtype(working["x"]) else working.head(top_n)
    if pd.api.types.is_numeric_dtype(working["x"]) or pd.api.types.is_datetime64_any_dtype(working["x"]):
        working = working.sort_values("x")
        axis.plot(working["x"], working["y"], color=config.PALETTE[0], linewidth=1.4)
    else:
        grouped = working.groupby("x")["y"].mean()
        axis.plot(range(len(grouped)), grouped.values, marker="o", markersize=3,
                  color=config.PALETTE[0])
        step = max(1, len(grouped) // 12)
        axis.set_xticks(range(0, len(grouped), step))
        axis.set_xticklabels([str(v) for v in grouped.index[::step]], rotation=35, ha="right")
    axis.set_xlabel(x)
    axis.set_ylabel(y)
    axis.set_title(f"{y} over {x}")
    return figure


def correlation_heatmap(frame: pd.DataFrame, columns: list[str] | None = None,
                        method: str = "pearson"):
    matrix = correlation_matrix(frame, columns, method)
    if matrix.empty:
        return empty_figure("Not enough numeric columns with data for a correlation heatmap.")
    if matrix.shape[0] > config.MAX_HEATMAP_COLUMNS:
        keep = matrix.abs().mean().sort_values(ascending=False).head(config.MAX_HEATMAP_COLUMNS).index
        matrix = matrix.loc[keep, keep]
    height = max(4.0, 0.42 * len(matrix.columns) + 1.6)
    figure, axis = plt.subplots(figsize=(max(6.0, 0.55 * len(matrix.columns) + 2.5), height))
    sns.heatmap(matrix, annot=len(matrix) <= 14, fmt=".2f", cmap="coolwarm", center=0,
                vmin=-1, vmax=1, square=False, linewidths=0.4, linecolor="white",
                cbar_kws={"shrink": 0.75}, ax=axis, annot_kws={"size": 7})
    axis.set_title(f"{method.title()} correlation heatmap")
    _rotate_labels(axis, matrix.columns)
    return figure


def build_figure(chart_type: str, frame: pd.DataFrame, x: str | None = None,
                 y: str | None = None, **options):
    """Dispatch to the right builder. Returns (figure, message, level)."""
    allowed, message, level = validate_chart(chart_type, frame, x, y)
    if not allowed:
        return None, message, level
    if chart_type == "Correlation heatmap":
        return correlation_heatmap(frame, method=options.get("method", "pearson")), message, level
    if chart_type == "Histogram":
        return histogram(frame, x, bins=int(options.get("bins", 30)),
                         log_scale=bool(options.get("log_scale", False))), message, level
    if chart_type == "Bar chart":
        return bar_chart(frame, x, options.get("value"), options.get("aggregation", "count"),
                         int(options.get("top_n", 20)), bool(options.get("horizontal", False))), message, level
    if chart_type == "Pie chart":
        return pie_chart(frame, x, int(options.get("top_n", 10))), message, level
    if chart_type == "Box plot":
        return box_plot(frame, y or x, x if y else None,
                        int(options.get("top_n", 12))), message, level
    if chart_type == "Scatter plot":
        return scatter_plot(frame, x, y, options.get("color")), message, level
    if chart_type == "Line chart":
        return line_chart(frame, x, y), message, level
    return None, f"Chart type '{chart_type}' is not implemented.", "error"
