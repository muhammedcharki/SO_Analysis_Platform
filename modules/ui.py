"""
ui.py
=====
Small helpers shared by every page: session state, chart registry, download
buttons, tables and the advanced multi-column filter panel.

Keeping these here means each page file only contains the logic of its own
section (modular architecture bonus).
"""

from __future__ import annotations

import io
import traceback
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from . import config
from .data_loader import column_groups, infer_semantic_type, to_numeric
from .visualization import figure_to_png

STATE_DEFAULTS: dict = {
    "df_raw": None,
    "df": None,
    "dataset_name": "",
    "file_bytes": None,
    "sheet_name": None,
    "cleaning_log": [],
    "preprocessing_log": [],
    "df_preprocessed": None,
    "charts": {},
    "so_results": None,
    "filters": {},
    "show_tracebacks": False,
}


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #


def init_state() -> None:
    for key, value in STATE_DEFAULTS.items():
        st.session_state.setdefault(key, value)


def has_data() -> bool:
    return st.session_state.get("df") is not None


def get_df() -> pd.DataFrame | None:
    return st.session_state.get("df")


def get_raw() -> pd.DataFrame | None:
    return st.session_state.get("df_raw")


def set_dataset(frame: pd.DataFrame, name: str, raw_bytes: bytes | None = None) -> None:
    st.session_state["df_raw"] = frame.copy()
    st.session_state["df"] = frame.copy()
    st.session_state["dataset_name"] = name
    st.session_state["file_bytes"] = raw_bytes
    st.session_state["cleaning_log"] = []
    st.session_state["preprocessing_log"] = []
    st.session_state["df_preprocessed"] = None
    st.session_state["so_results"] = None
    st.session_state["charts"] = {}
    st.session_state["filters"] = {}


def reset_to_raw() -> None:
    raw = st.session_state.get("df_raw")
    if raw is not None:
        st.session_state["df"] = raw.copy()
        st.session_state["cleaning_log"] = []
        st.session_state["preprocessing_log"] = []
        st.session_state["df_preprocessed"] = None
        st.session_state["so_results"] = None


def log_action(action: str, detail: str, rows_before: int | None = None,
               rows_after: int | None = None) -> None:
    st.session_state.setdefault("cleaning_log", []).append({
        "Action": action,
        "Detail": detail,
        "Rows before": rows_before,
        "Rows after": rows_after,
    })


def log_preprocessing(step: str) -> None:
    st.session_state.setdefault("preprocessing_log", []).append(step)


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #


def register_chart(name: str, png: bytes, caption: str = "") -> None:
    st.session_state.setdefault("charts", {})[name] = {"png": png, "caption": caption or name}


def show_figure(figure, name: str, caption: str = "", register: bool = True) -> bytes:
    """Display a Matplotlib figure and remember its PNG for the exports."""
    png = figure_to_png(figure)
    st.image(png, caption=caption or name)
    if register:
        register_chart(name, png, caption or name)
    plt.close(figure)
    return png


def clear_charts() -> None:
    st.session_state["charts"] = {}


def chart_gallery(limit: int = 12) -> None:
    charts = st.session_state.get("charts", {})
    if not charts:
        return
    st.markdown("#### Charts created in this session")
    names = list(charts.keys())
    for start in range(0, min(len(names), limit), 2):
        columns = st.columns(2)
        for column, name in zip(columns, names[start:start + 2]):
            with column:
                st.image(charts[name]["png"], caption=charts[name]["caption"])


# --------------------------------------------------------------------------- #
# Layout helpers
# --------------------------------------------------------------------------- #


def page_header(title: str, subtitle: str = "") -> None:
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def section(title: str, description: str = "") -> None:
    st.subheader(title)
    if description:
        st.markdown(f"<div style='color:#555;font-size:0.9rem;margin-bottom:0.4rem'>{description}</div>",
                    unsafe_allow_html=True)


def kpis(items: list[tuple[str, object, str | None]]) -> None:
    """A row of metric cards: (label, value, help text)."""
    columns = st.columns(len(items))
    for column, (label, value, help_text) in zip(columns, items):
        column.metric(label, value, help=help_text)


def show_table(frame: pd.DataFrame, caption: str = "", max_rows: int = config.MAX_TABLE_ROWS,
               height: int | None = None) -> None:
    if frame is None or frame.empty:
        st.info("Nothing to show for this selection.")
        return
    if caption:
        st.caption(caption)
    display = frame.head(max_rows).copy()
    # Mixed columns (numbers and words in one column) break Arrow serialisation,
    # so they are shown as text instead.
    for column in display.columns:
        if display[column].dtype == object:
            kinds = {type(value).__name__ for value in display[column].dropna().head(50)}
            if len(kinds) > 1:
                display[column] = display[column].astype(str)
    st.dataframe(display, width="stretch",
                 height=height or min(420, 40 + 26 * min(len(display), 14)))
    if len(frame) > max_rows:
        st.caption(f"Showing the first {max_rows:,} of {len(frame):,} rows. "
                   "Use the download buttons to get the full table.")


def download_button(label: str, data: bytes | str, filename: str, mime: str, key: str) -> None:
    if isinstance(data, str):
        data = data.encode("utf-8")
    st.download_button(label, data=data, file_name=filename, mime=mime, key=key)


def frame_to_csv(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8-sig")


def frame_to_excel(sheets: dict[str, pd.DataFrame]) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
        for name, frame in sheets.items():
            safe_name = str(name)[:31] or "Sheet"
            frame.to_excel(writer, sheet_name=safe_name, index=False)
    return buffer.getvalue()


def zip_bytes(files: dict[str, bytes]) -> bytes:
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buffer.getvalue()


# --------------------------------------------------------------------------- #
# Advanced multi-column filtering (bonus feature)
# --------------------------------------------------------------------------- #


def render_filter_panel(frame: pd.DataFrame) -> pd.DataFrame:
    """Sidebar filters that combine several columns at once."""
    with st.sidebar.expander("Advanced filters", expanded=False):
        st.caption("Combine as many columns as you need. The filters apply to the "
                   "Data Explorer, EDA and Visualization pages; cleaning always works "
                   "on the full dataset.")
        candidates = list(frame.columns)
        chosen = st.multiselect("Filter columns", candidates, key="filter_columns",
                                help="Pick the columns you want to filter on.")
        specs: dict[str, object] = {}
        for column in chosen:
            series = frame[column]
            semantic = infer_semantic_type(series, column)
            if semantic == "numeric":
                numeric = to_numeric(series).dropna()
                if numeric.empty:
                    continue
                low, high = float(numeric.min()), float(numeric.max())
                if low == high:
                    continue
                specs[column] = st.slider(f"{column}", low, high, (low, high),
                                          key=f"filter_num_{column}")
            elif semantic == "datetime":
                parsed = pd.to_datetime(series, errors="coerce").dropna()
                if parsed.empty:
                    continue
                specs[column] = st.date_input(
                    f"{column}", value=(parsed.min().date(), parsed.max().date()),
                    key=f"filter_date_{column}")
            else:
                options = series.dropna().astype("string").value_counts().head(200).index.tolist()
                specs[column] = st.multiselect(f"{column}", options, key=f"filter_cat_{column}")

        columns = st.columns(2)
        if columns[0].button("Clear filters", width="stretch"):
            st.session_state["filters"] = {}
            for key in [k for k in st.session_state if k.startswith("filter_")]:
                del st.session_state[key]
            st.rerun()
        st.session_state["filters"] = specs

    return apply_filters(frame, st.session_state.get("filters") or {})


def apply_filters(frame: pd.DataFrame, specs: dict) -> pd.DataFrame:
    """Apply the stored filter specifications to a DataFrame."""
    result = frame
    for column, spec in (specs or {}).items():
        if column not in result.columns or spec in (None, [], ()):
            continue
        series = result[column]
        semantic = infer_semantic_type(series, column)
        try:
            if semantic == "numeric" and isinstance(spec, tuple) and len(spec) == 2:
                numeric = to_numeric(series)
                result = result[(numeric >= spec[0]) & (numeric <= spec[1])]
            elif semantic == "datetime" and isinstance(spec, tuple) and len(spec) == 2:
                parsed = pd.to_datetime(series, errors="coerce")
                start, end = pd.Timestamp(spec[0]), pd.Timestamp(spec[1]) + pd.Timedelta(days=1)
                result = result[(parsed >= start) & (parsed < end)]
            elif isinstance(spec, list) and spec:
                result = result[series.astype("string").isin(spec)]
        except Exception:  # noqa: BLE001 - a bad filter must not break the page
            continue
    return result


def filter_summary(frame_all: pd.DataFrame, frame_filtered: pd.DataFrame) -> None:
    if len(frame_filtered) != len(frame_all):
        st.info(f"Filters are active: showing {len(frame_filtered):,} of {len(frame_all):,} rows. "
                "Clear them in the sidebar to see everything.")


# --------------------------------------------------------------------------- #
# Error handling (bonus feature)
# --------------------------------------------------------------------------- #


def guarded(title: str, render) -> None:
    """Run a page and show a readable message instead of a traceback."""
    try:
        render()
    except Exception as exc:  # noqa: BLE001 - deliberate safety net
        if type(exc).__name__ in {"RerunException", "StopException"}:
            raise
        st.error(
            f"**{title} could not finish this action.** {type(exc).__name__}: {exc}\n\n"
            "The rest of the application is unaffected - you can change the selection and "
            "try again, or reload the original file from the sidebar."
        )
        if st.session_state.get("show_tracebacks"):
            with st.expander("Technical details (traceback)"):
                st.code(traceback.format_exc())
        else:
            st.caption("Tip: enable 'Show technical details' in the sidebar to see the traceback.")
