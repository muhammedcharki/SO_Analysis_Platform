"""
views/dashboard.py
==================
Page 1 of the sidebar: an overview of the uploaded dataset, the automatic data
quality report and a few headline charts.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules import config
from modules.data_analysis import correlation_matrix, top_correlations
from modules.data_loader import column_groups, dataset_overview, infer_semantic_type
from modules.quality import build_quality_report, quality_summary_text
from modules.ui import kpis, page_header, section, show_figure, show_table
from modules.visualization import bar_chart, correlation_heatmap, histogram, pie_chart


def render() -> None:
    frame: pd.DataFrame = st.session_state["df"]
    name = st.session_state.get("dataset_name", "dataset")
    overview = dataset_overview(frame)
    quality = build_quality_report(frame)

    page_header("Dashboard", f"Automatic overview of **{name}** - "
                             f"{overview['rows']:,} rows x {overview['columns']} columns.")

    kpis([
        ("Rows", f"{overview['rows']:,}", "Number of records in the dataset"),
        ("Columns", f"{overview['columns']}", "Number of columns"),
        ("Numeric", f"{overview['numeric_columns']}", "Columns detected as numeric"),
        ("Categorical", f"{overview['categorical_columns']}", "Categorical / boolean columns"),
        ("Missing cells", f"{overview['missing_pct']}%", f"{overview['missing_cells']:,} empty cells"),
        ("Quality score", f"{quality['score']:.0f}/100", quality["grade"]),
    ])

    st.divider()
    left, right = st.columns([1.1, 1])
    with left:
        section("Automatic data quality report",
                "Generated without any input from the user - the bonus feature from the spec.")
        st.progress(min(int(quality["score"]), 100) / 100,
                    text=f"Quality score {quality['score']:.0f}/100 - {quality['grade']}")
        st.write(quality_summary_text(quality))
        show_table(quality["checks"], max_rows=20, height=390)
    with right:
        section("What the dataset contains")
        groups = column_groups(frame)
        summary = pd.DataFrame({
            "Detected type": ["numeric", "categorical", "datetime", "boolean", "text", "identifier"],
            "Columns": [len(groups.get(t, [])) for t in
                        ("numeric", "categorical", "datetime", "boolean", "text", "identifier")],
        })
        show_table(summary, height=250)
        missing = quality["missing_table"]
        missing = missing[missing["Missing"] > 0].head(8)
        if not missing.empty:
            st.caption("Columns with the most missing values")
            show_table(missing[["Column", "Missing", "Missing %"]], height=220)
        else:
            st.success("No column contains missing values.")

    st.divider()
    section("Headline charts", "Chosen automatically from the detected column types.")
    columns = st.columns(2)

    with columns[0]:
        numeric = [c for c in groups.get("numeric", [])
                   if "id" not in c.lower() and frame[c].nunique() <= 1000]
        if numeric:
            busiest = max(numeric, key=lambda c: frame[c].nunique())
            if frame[busiest].nunique() > 20:
                # a continuous column is shown as a distribution, not as bars
                figure = histogram(frame, busiest, 30)
                caption = f"Distribution of {busiest}"
            else:
                figure = bar_chart(frame, busiest, None, "count", top_n=15)
                caption = f"Rows by {busiest}"
            show_figure(figure, f"dashboard_{busiest}", caption)

    with columns[1]:
        categorical = groups.get("categorical", []) + groups.get("boolean", [])
        if categorical:
            first = min(categorical, key=lambda c: frame[c].nunique())
            if 1 < frame[first].nunique() <= 12:
                show_figure(pie_chart(frame, first), f"dashboard_pie_{first}",
                            f"Composition of {first}")
            else:
                show_figure(bar_chart(frame, first, None, "count", top_n=10),
                            f"dashboard_bar_{first}", f"Top values of {first}")

    if len(groups.get("numeric", [])) >= 2:
        section("Correlation overview")
        matrix = correlation_matrix(frame)
        if not matrix.empty:
            show_figure(correlation_heatmap(frame), "dashboard_heatmap",
                        "Correlation between numeric columns")
            pairs = top_correlations(matrix, 5)
            if not pairs.empty:
                show_table(pairs, caption="Strongest relationships in the data")

    issues = quality["column_issues"]
    if not issues.empty:
        with st.expander(f"Columns with detected problems ({len(issues)})", expanded=False):
            show_table(issues, max_rows=60)

    st.divider()
    st.markdown("#### Suggested next steps")
    st.markdown(
        "- **Data Explorer** - inspect every column, its type and its values.\n"
        "- **Data Cleaning** - fix the missing values, duplicates and outliers listed above.\n"
        "- **EDA** - statistics, frequency tables, group-by and correlations.\n"
        "- **Visualization** - build the seven chart types from your own column selection.\n"
        "- **Data Preprocessing** - encoding and scaling for modelling.\n"
        "- **Export & Download** - cleaned data, Excel workbook, PDF report and chart images."
    )
