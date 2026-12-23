"""
views/explorer.py
=================
Page 2: the Data Explorer. Everything the first functional requirement asks
for: dimensions, column names, data types, head, tail, numeric vs categorical
columns and descriptive statistics.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules import config
from modules.data_analysis import frequency_table
from modules.data_loader import (
    categorical_columns,
    column_groups,
    dataset_overview,
    descriptive_statistics,
    infer_semantic_type,
    numeric_columns,
    profile_table,
    to_numeric,
)
from modules.ui import download_button, frame_to_csv, page_header, section, show_table


def render() -> None:
    frame: pd.DataFrame = st.session_state["df"]
    filtered = st.session_state.get("filtered_df", frame)
    overview = dataset_overview(frame)
    groups = column_groups(frame)

    page_header("Data Explorer",
                "Browse the structure of the dataset. Column names and types are detected "
                "from the file itself, so nothing here depends on a specific dataset.")

    kpis = st.columns(5)
    kpis[0].metric("Rows", f"{overview['rows']:,}")
    kpis[1].metric("Columns", f"{overview['columns']}")
    kpis[2].metric("Numeric columns", len(groups.get("numeric", [])))
    kpis[3].metric("Categorical columns",
                   len(groups.get("categorical", [])) + len(groups.get("boolean", [])))
    kpis[4].metric("Filtered rows", f"{len(filtered):,}",
                   help="Rows left after the sidebar filters")

    tabs = st.tabs(["Structure", "Preview", "Column detail", "Statistics"])

    # ------------------------------------------------------------------ #
    with tabs[0]:
        section("Columns, data types and completeness",
                "Detected type is the app's own classification (numeric, categorical, "
                "datetime, text, identifier); the pandas dtype is what the file actually holds.")
        profile = profile_table(frame)
        show_table(profile, max_rows=200, height=430)
        columns = st.columns(3)
        with columns[0]:
            st.markdown("**Numeric columns**")
            st.write(", ".join(groups.get("numeric", [])) or "none")
        with columns[1]:
            st.markdown("**Categorical columns**")
            st.write(", ".join(groups.get("categorical", []) + groups.get("boolean", [])) or "none")
        with columns[2]:
            st.markdown("**Other columns**")
            st.write(", ".join(groups.get("datetime", []) + groups.get("text", []) +
                               groups.get("identifier", [])) or "none")
        download_button("Download column profile (CSV)", frame_to_csv(profile),
                        "column_profile.csv", "text/csv", "dl_profile")

    # ------------------------------------------------------------------ #
    with tabs[1]:
        section("First and last rows")
        columns = st.columns([1, 1, 2])
        rows = columns[0].number_input("Rows to show", 5, 200, 10, step=5, key="preview_rows")
        which = columns[1].radio("Which end", ["Head", "Tail"], horizontal=True, key="preview_end")
        with columns[2]:
            st.caption("Filters from the sidebar are applied to the preview."
                       if len(filtered) != len(frame) else
                       "No filters active - the preview shows the whole dataset.")
        preview = filtered.tail(int(rows)) if which == "Tail" else filtered.head(int(rows))
        st.dataframe(preview, width="stretch", height=340)
        st.caption(f"Showing {len(preview):,} of {len(filtered):,} rows, {frame.shape[1]} columns.")
        download_button("Download this preview (CSV)", frame_to_csv(preview),
                        "preview.csv", "text/csv", "dl_preview")

    # ------------------------------------------------------------------ #
    with tabs[2]:
        section("Inspect one column")
        column = st.selectbox("Column", list(frame.columns), key="explorer_column")
        series = frame[column]
        semantic = infer_semantic_type(series, column)
        numeric = to_numeric(series)
        metrics = st.columns(5)
        metrics[0].metric("Pandas dtype", str(series.dtype))
        metrics[1].metric("Detected type", semantic)
        metrics[2].metric("Unique values", f"{series.nunique(dropna=True):,}")
        metrics[3].metric("Missing", f"{int(series.isna().sum()):,}")
        metrics[4].metric("Mean (if numeric)",
                          f"{numeric.mean():,.2f}" if numeric.notna().sum() else "-")
        left, right = st.columns([1, 1])
        with left:
            st.markdown("**Most frequent values**")
            show_table(frequency_table(frame, column, top_n=15), height=320)
        with right:
            st.markdown("**Sample rows**")
            sample = frame[[column]].dropna().head(15)
            st.dataframe(sample, width="stretch", height=320)

    # ------------------------------------------------------------------ #
    with tabs[3]:
        section("Descriptive statistics",
                "Mean, median, mode, standard deviation, minimum, maximum and quartiles "
                "for every numeric column.")
        numeric_cols = st.multiselect("Numeric columns", groups.get("numeric", []),
                                      default=groups.get("numeric", [])[:12],
                                      key="explorer_numeric")
        stats = descriptive_statistics(frame, numeric_cols or groups.get("numeric", []))
        show_table(stats, max_rows=60, height=420)
        if not stats.empty:
            download_button("Download descriptive statistics (CSV)", frame_to_csv(stats),
                            "descriptive_statistics.csv", "text/csv", "dl_stats")

        st.markdown("**Categorical columns at a glance**")
        cat_rows = []
        for column in groups.get("categorical", []) + groups.get("boolean", []):
            counts = frame[column].astype("string").value_counts().head(3)
            cat_rows.append({
                "Column": column,
                "Unique": int(frame[column].nunique(dropna=True)),
                "Top values": "; ".join(f"{idx} ({val:,})" for idx, val in counts.items()),
            })
        show_table(pd.DataFrame(cat_rows), max_rows=60, height=300)
