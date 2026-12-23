"""
views/eda.py
============
Page 4: Exploratory Data Analysis. Descriptive statistics, frequency
distributions, group-by aggregation, correlation analysis and two-column
relationship analysis.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules import config
from modules.data_analysis import (
    binned_counts,
    correlation_matrix,
    descriptive_table,
    frequency_table,
    groupby_aggregate,
    multi_column_profile,
    relationship_analysis,
    top_correlations,
)
from modules.data_loader import column_groups, infer_semantic_type, to_numeric
from modules.ui import download_button, frame_to_csv, page_header, section, show_figure, show_table
from modules.visualization import bar_chart, correlation_heatmap, histogram, scatter_plot


def render() -> None:
    frame: pd.DataFrame = st.session_state.get("filtered_df", st.session_state["df"])
    groups = column_groups(frame)
    page_header("Exploratory Data Analysis",
                "Statistics and relationships computed on the current dataset "
                f"({len(frame):,} rows). The sidebar filters apply here.")

    tabs = st.tabs(["Descriptive statistics", "Frequency distribution", "Group by",
                    "Correlation", "Relationships"])

    # ------------------------------------------------------------------ #
    with tabs[0]:
        section("Descriptive statistics",
                "Mean, median, mode, standard deviation, minimum and maximum for numeric columns.")
        numeric = groups.get("numeric", [])
        if not numeric:
            st.info("This dataset has no numeric columns.")
        else:
            selected = st.multiselect("Columns", numeric, default=numeric[:10], key="eda_desc_cols")
            table = descriptive_table(frame, selected or numeric)
            show_table(table, max_rows=80, height=340)
            if not table.empty:
                download_button("Download statistics (CSV)", frame_to_csv(table),
                                "eda_descriptive.csv", "text/csv", "dl_eda_desc")
            column = st.selectbox("Distribution of one column", selected or numeric,
                                  key="eda_desc_hist")
            show_figure(histogram(frame, column, 30), f"eda_hist_{column}",
                        f"Distribution of {column}")
            if infer_semantic_type(frame[column], column) == "numeric":
                bins = binned_counts(frame, column, 8)
                show_table(bins, caption=f"Value ranges of {column}", height=280)

        st.divider()
        section("Categorical overview", "Unique values and the most common answer per column.")
        profile = multi_column_profile(
            frame, groups.get("categorical", [])[:15] + groups.get("boolean", [])[:5])
        show_table(profile, max_rows=40, height=320)

    # ------------------------------------------------------------------ #
    with tabs[1]:
        section("Frequency distribution", "How often each value of a column appears.")
        all_columns = list(frame.columns)
        column = st.selectbox("Column", all_columns, key="eda_freq_col")
        top_n = st.slider("Values to show", 5, 50, 15, key="eda_freq_top")
        table = frequency_table(frame, column, top_n=top_n)
        show_table(table, height=320)
        if not table.empty:
            download_button("Download frequency table (CSV)", frame_to_csv(table),
                            f"frequency_{column}.csv".replace(" ", "_"), "text/csv", "dl_freq")
            show_figure(bar_chart(frame, column, None, "count", top_n=top_n),
                        f"eda_freq_{column}", f"Frequency of {column}")
            numeric = to_numeric(frame[column])
            if infer_semantic_type(frame[column], column) == "numeric" and numeric.notna().sum():
                stats = pd.DataFrame({
                    "Measure": ["Count", "Mean", "Median", "Mode", "Std", "Min", "Max"],
                    "Value": [f"{numeric.count():,}", f"{numeric.mean():,.3f}",
                              f"{numeric.median():,.3f}",
                              f"{numeric.mode().iloc[0]:,.3f}" if not numeric.mode().empty else "-",
                              f"{numeric.std():,.3f}", f"{numeric.min():,.3f}",
                              f"{numeric.max():,.3f}"],
                })
                show_table(stats, caption="Numeric summary of this column", height=280)

    # ------------------------------------------------------------------ #
    with tabs[2]:
        section("Group by and aggregate", "Compare a numeric measure across the categories of another column.")
        columns = st.columns([2, 2, 2])
        by = columns[0].selectbox("Group by", list(frame.columns), key="eda_group_by")
        value_options = ["(count rows)"] + groups.get("numeric", [])
        value = columns[1].selectbox("Measure", value_options, key="eda_group_value")
        aggregation = columns[2].selectbox(
            "Aggregation", ["count", "mean", "median", "sum", "min", "max", "std"],
            index=0 if value == "(count rows)" else 1, key="eda_group_agg")
        top_n = st.slider("Groups to show", 5, 40, 15, key="eda_group_top")
        if value == "(count rows)":
            aggregation = "count"
            value_column = None
        else:
            value_column = value
        try:
            table = groupby_aggregate(frame, by, value_column, aggregation, top_n)
        except (KeyError, ValueError) as exc:
            st.error(str(exc))
        else:
            show_table(table, height=320)
            if not table.empty:
                download_button("Download grouped table (CSV)", frame_to_csv(table),
                                f"groupby_{by}.csv".replace(" ", "_"), "text/csv", "dl_group")
                if value_column:
                    show_figure(bar_chart(frame, by, value_column, aggregation, top_n),
                                f"eda_group_{by}_{aggregation}",
                                f"{aggregation} of {value_column} by {by}")

    # ------------------------------------------------------------------ #
    with tabs[3]:
        section("Correlation analysis",
                "Pearson measures linear relationships; Spearman measures monotonic ones "
                "and is safer with outliers.")
        numeric = groups.get("numeric", [])
        if len(numeric) < 2:
            st.info("At least two numeric columns are needed for a correlation analysis.")
        else:
            columns = st.columns([3, 1])
            selected = columns[0].multiselect("Numeric columns", numeric,
                                              default=numeric[:12], key="eda_corr_cols")
            method = columns[1].selectbox("Method", ["pearson", "spearman", "kendall"],
                                          key="eda_corr_method")
            matrix = correlation_matrix(frame, selected or numeric, method)
            if matrix.empty:
                st.warning("The selected columns do not hold enough numeric data.")
            else:
                show_table(matrix.reset_index().rename(columns={"index": ""}),
                           caption=f"{method.title()} correlation matrix", height=340)
                show_figure(correlation_heatmap(frame, selected or numeric, method),
                            f"eda_corr_{method}", f"{method.title()} correlation heatmap")
                pairs = top_correlations(matrix, 12)
                show_table(pairs, caption="Strongest pairs", height=300)
                download_button("Download correlation matrix (CSV)", frame_to_csv(matrix),
                                f"correlation_{method}.csv", "text/csv", "dl_corr")

    # ------------------------------------------------------------------ #
    with tabs[4]:
        section("Relationship between two columns",
                "The app adapts the analysis to the types of the two columns you choose.")
        columns = st.columns(2)
        first = columns[0].selectbox("First column", list(frame.columns), key="eda_rel_a")
        second = columns[1].selectbox("Second column", list(frame.columns),
                                      index=min(1, len(frame.columns) - 1), key="eda_rel_b")
        try:
            result = relationship_analysis(frame, first, second)
        except (KeyError, ValueError) as exc:
            st.error(str(exc))
        else:
            st.info(result["summary"])
            for caption, table in result["tables"].items():
                show_table(table, caption=caption, height=320)
            if result["kind"] == "numeric":
                show_figure(scatter_plot(frame, first, second), f"eda_scatter_{first}_{second}",
                            f"{second} against {first}")
            elif result["kind"] == "mixed":
                numeric_column = (first if infer_semantic_type(frame[first], first) == "numeric"
                                  else second)
                categorical_column = second if numeric_column == first else first
                show_figure(bar_chart(frame, categorical_column, numeric_column, "mean", 12),
                            f"eda_rel_{categorical_column}",
                            f"Mean {numeric_column} by {categorical_column}")
