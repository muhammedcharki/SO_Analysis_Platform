"""
views/viz.py
============
Page 5: Visualization. Seven chart types, every one driven by columns the user
picks, with a validation step that refuses or warns when the choice does not
suit the chart.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules import config, ui
from modules.data_loader import column_groups, infer_semantic_type
from modules.ui import download_button, page_header, section, show_figure
from modules.visualization import build_figure, validate_chart


def render() -> None:
    frame: pd.DataFrame = st.session_state.get("filtered_df", st.session_state["df"])
    groups = column_groups(frame)
    numeric = groups.get("numeric", [])
    categorical = groups.get("categorical", []) + groups.get("boolean", [])
    page_header("Visualization",
                f"Build a chart from your own column selection ({len(frame):,} rows). "
                "The app checks the choice first and explains any mismatch.")

    left, right = st.columns([1, 1])
    chart_type = left.selectbox("Chart type", config.CHART_TYPES, key="viz_type")

    options: dict = {}
    x = y = None

    if chart_type == "Histogram":
        x = right.selectbox("Numeric column", numeric or list(frame.columns), key="viz_hist_x")
        options["bins"] = st.slider("Bins", 5, 100, 30, key="viz_bins")
        options["log_scale"] = st.checkbox("Log scale on the frequency axis", value=False,
                                           key="viz_log")

    elif chart_type == "Bar chart":
        x = right.selectbox("Category column", list(frame.columns), key="viz_bar_x")
        measure = st.selectbox("Measure", ["(count rows)"] + numeric, key="viz_bar_measure")
        if measure != "(count rows)":
            options["value"] = measure
            options["aggregation"] = st.selectbox(
                "Aggregation", ["mean", "median", "sum", "min", "max", "count"],
                key="viz_bar_agg")
        options["top_n"] = st.slider("Bars", 5, 40, 20, key="viz_bar_top")
        options["horizontal"] = st.checkbox("Horizontal bars", value=False, key="viz_bar_h")

    elif chart_type == "Pie chart":
        x = right.selectbox("Category column", list(frame.columns), key="viz_pie_x")
        options["top_n"] = st.slider("Slices", 3, 20, 10, key="viz_pie_top")

    elif chart_type == "Box plot":
        y = right.selectbox("Numeric column", numeric or list(frame.columns), key="viz_box_y")
        x = st.selectbox("Group by (optional)", ["(no grouping)"] + list(frame.columns),
                         key="viz_box_x")
        x = None if x == "(no grouping)" else x
        options["top_n"] = st.slider("Groups", 3, 25, 12, key="viz_box_top")

    elif chart_type == "Scatter plot":
        x = right.selectbox("X axis (numeric)", numeric or list(frame.columns), key="viz_sc_x")
        y = st.selectbox("Y axis (numeric)",
                         [c for c in (numeric or list(frame.columns)) if c != x] or list(frame.columns),
                         key="viz_sc_y")
        colour = st.selectbox("Colour by (optional)", ["(none)"] + list(frame.columns),
                              key="viz_sc_color")
        options["color"] = None if colour == "(none)" else colour

    elif chart_type == "Line chart":
        x = right.selectbox("X axis", list(frame.columns), key="viz_line_x")
        y = st.selectbox("Y axis (numeric)",
                         [c for c in (numeric or list(frame.columns)) if c != x] or list(frame.columns),
                         key="viz_line_y")

    elif chart_type == "Correlation heatmap":
        options["method"] = st.selectbox("Correlation method", ["pearson", "spearman"],
                                         key="viz_heat_method")

    allowed, message, level = validate_chart(chart_type, frame, x, y)
    if level == "error":
        st.error(message)
    elif level == "warning":
        st.warning(message)
    else:
        st.caption(message)

    if allowed:
        figure, message, level = build_figure(chart_type, frame, x, y, **options)
        if figure is None:
            st.error(message)
        else:
            caption = message
            name = f"{chart_type.replace(' ', '_')}_{x or ''}_{y or ''}".strip("_")
            png = show_figure(figure, name, caption)
            columns = st.columns([1, 1, 2])
            with columns[0]:
                download_button("Download this chart (PNG)", png, f"{name}.png",
                                "image/png", "dl_current_chart")
            with columns[1]:
                st.caption(f"Saved in the session gallery as '{name}'.")
            with columns[2]:
                if st.button("Clear the chart gallery", key="btn_clear_charts"):
                    ui.clear_charts()
                    st.rerun()

    st.divider()
    section("Gallery", "Every chart you have built in this session is kept for the "
                       "Export & Download page.")
    ui.chart_gallery()
    charts = st.session_state.get("charts", {})
    if charts:
        import io
        import zipfile

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, payload in charts.items():
                archive.writestr(f"{name}.png", payload["png"])
        download_button(f"Download all {len(charts)} chart(s) as a ZIP", buffer.getvalue(),
                        "charts.zip", "application/zip", "dl_charts_zip")
