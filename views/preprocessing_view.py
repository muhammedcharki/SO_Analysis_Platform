"""
views/preprocessing_view.py
===========================
Page 6: Data Preprocessing. Imputation, Label Encoding, One-Hot Encoding,
StandardScaler and MinMaxScaler, all applied to columns the user selects.

The result is kept apart from the cleaned dataset, so the user can compare the
two and download whichever they need.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules import config, ui
from modules.data_loader import column_groups, infer_semantic_type
from modules.preprocessing import (
    encoding_plan,
    impute_missing,
    label_encode,
    numeric_only,
    numeric_targets,
    one_hot_encode,
    scale_columns,
)
from modules.ui import download_button, frame_to_csv, page_header, section, show_table


def _base_frame() -> pd.DataFrame:
    """The frame the page works on: the preprocessed copy once one exists."""
    frame = st.session_state.get("df_preprocessed")
    if frame is None:
        frame = st.session_state["df"]
    return frame


def _store(frame: pd.DataFrame, message: str) -> None:
    st.session_state["df_preprocessed"] = frame
    ui.log_preprocessing(message)
    st.rerun()


def render() -> None:
    cleaned: pd.DataFrame = st.session_state["df"]
    current = st.session_state.get("df_preprocessed")
    groups = column_groups(cleaned)

    page_header("Data Preprocessing",
                "Prepare the data for modelling. Everything here works on a copy: the "
                "cleaned dataset in the other pages is never overwritten.")

    metrics = st.columns(4)
    metrics[0].metric("Cleaned dataset", f"{cleaned.shape[0]:,} x {cleaned.shape[1]}")
    metrics[1].metric("Preprocessed copy",
                      f"{current.shape[0]:,} x {current.shape[1]}" if current is not None else "not created")
    metrics[2].metric("Numeric columns", len(groups.get("numeric", [])))
    metrics[3].metric("Steps applied", len(st.session_state.get("preprocessing_log") or []))

    tabs = st.tabs(["Missing data", "Encoding", "Scaling", "Result"])

    # ------------------------------------------------------------------ #
    with tabs[0]:
        section("Handle missing data",
                "SimpleImputer under the hood: mean or median for numbers, most frequent "
                "for categories, or a constant.")
        base = _base_frame()
        missing_columns = [c for c in base.columns if base[c].isna().any()]
        if not missing_columns:
            st.success("No missing values remain in this dataset.")
        else:
            st.caption(f"{len(missing_columns)} column(s) still contain missing values: "
                       + ", ".join(missing_columns[:10]))
            columns = st.multiselect("Columns to impute", missing_columns,
                                     default=missing_columns[:5], key="pp_impute_cols")
            strategy = st.selectbox("Strategy", ["mean", "median", "most frequent", "constant"],
                                    index=2, key="pp_impute_strategy")
            if st.button("Apply imputation", type="primary", key="btn_impute"):
                frame, report, message = impute_missing(base, columns, strategy)
                if report.empty:
                    st.error(message)
                else:
                    st.session_state["df_preprocessed"] = frame
                    ui.log_preprocessing(message)
                    st.session_state["_impute_report"] = report
                    st.rerun()
        report = st.session_state.get("_impute_report")
        if isinstance(report, pd.DataFrame) and not report.empty:
            show_table(report, caption="Imputation report", height=280)

    # ------------------------------------------------------------------ #
    with tabs[1]:
        section("Categorical encoding",
                "Label Encoding turns categories into integers; One-Hot Encoding creates one "
                "0/1 column per category.")
        base = _base_frame()
        categorical = groups.get("categorical", []) + groups.get("boolean", []) + groups.get("text", [])
        categorical = [c for c in categorical if c in base.columns]
        if not categorical:
            st.info("This dataset has no categorical columns left to encode.")
        else:
            columns = st.columns(2)
            label_columns = columns[0].multiselect("Label Encoding columns", categorical,
                                                   default=categorical[:2], key="pp_label_cols")
            if columns[0].button("Apply Label Encoding", key="btn_label"):
                frame, mapping, message = label_encode(base, label_columns)
                st.session_state["df_preprocessed"] = frame
                st.session_state["_label_map"] = mapping
                ui.log_preprocessing(message)
                st.rerun()

            onehot_columns = columns[1].multiselect("One-Hot Encoding columns", categorical,
                                                    default=categorical[:1], key="pp_onehot_cols")
            drop_first = columns[1].checkbox("Drop the first category of each column",
                                             value=False, key="pp_drop_first")
            if columns[1].button("Apply One-Hot Encoding", key="btn_onehot"):
                frame, report, message = one_hot_encode(base, onehot_columns, drop_first)
                st.session_state["df_preprocessed"] = frame
                st.session_state["_onehot_report"] = report
                ui.log_preprocessing(message)
                st.rerun()

        mapping = st.session_state.get("_label_map")
        if isinstance(mapping, pd.DataFrame) and not mapping.empty:
            with st.expander("Label Encoding map", expanded=False):
                show_table(mapping, height=300)
        report = st.session_state.get("_onehot_report")
        if isinstance(report, pd.DataFrame) and not report.empty:
            show_table(report, caption="Columns created by One-Hot Encoding", height=200)

        with st.expander("Suggested encoding per column", expanded=False):
            show_table(encoding_plan(cleaned), max_rows=60, height=320)

    # ------------------------------------------------------------------ #
    with tabs[2]:
        section("Feature scaling",
                "Only numeric columns can be scaled; the app lists the columns it refused.")
        base = _base_frame()
        numeric = [c for c in groups.get("numeric", []) if c in base.columns]
        if not numeric:
            st.info("This dataset has no numeric columns to scale.")
        else:
            columns = st.columns([2, 1, 1])
            selected = columns[0].multiselect("Numeric columns", numeric, default=numeric[:8],
                                              key="pp_scale_cols")
            method = columns[1].selectbox("Scaler", ["standard", "minmax"], key="pp_scale_method",
                                          help="standard = StandardScaler (mean 0, std 1); "
                                               "minmax = MinMaxScaler (0 to 1).")
            columns[2].write("")
            columns[2].write("")
            if columns[2].button("Apply scaling", type="primary", key="btn_scale"):
                frame, comparison, message = scale_columns(base, selected or numeric, method)
                st.session_state["df_preprocessed"] = frame
                st.session_state["_scale_report"] = comparison
                ui.log_preprocessing(message)
                st.rerun()
            comparison = st.session_state.get("_scale_report")
            if isinstance(comparison, pd.DataFrame) and not comparison.empty:
                show_table(comparison, caption="Before and after scaling", height=300)

    # ------------------------------------------------------------------ #
    with tabs[3]:
        section("Preprocessed dataset")
        current = st.session_state.get("df_preprocessed")
        if current is None:
            st.info("No preprocessing has been applied yet. Use the tabs above; the result "
                    "appears here and on the Export page.")
        else:
            show_table(current.head(50), caption=f"Shape: {current.shape[0]:,} x {current.shape[1]}",
                       height=360)
            columns = st.columns(3)
            with columns[0]:
                download_button("Download as CSV", frame_to_csv(current),
                                "preprocessed_dataset.csv", "text/csv", "dl_pp_csv")
            with columns[1]:
                download_button("Download numeric-only matrix (CSV)",
                                frame_to_csv(numeric_only(current)),
                                "preprocessed_numeric.csv", "text/csv", "dl_pp_num")
            with columns[2]:
                if st.button("Reset the preprocessed copy", key="btn_pp_reset"):
                    st.session_state["df_preprocessed"] = None
                    st.session_state["preprocessing_log"] = []
                    st.rerun()
            log = st.session_state.get("preprocessing_log") or []
            if log:
                st.markdown("**Steps applied**")
                for index, step in enumerate(log, start=1):
                    st.write(f"{index}. {step}")
