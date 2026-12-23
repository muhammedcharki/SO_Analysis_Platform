"""
views/cleaning.py
=================
Page 3: Data Cleaning. Missing values, duplicates, data types, IQR outliers,
text inconsistencies and placeholder values.

Every change needs an explicit click from the user: nothing is cleaned
automatically, which is exactly what the specification requires.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from modules import config, ui
from modules.data_cleaning import (
    convert_column_type,
    detect_inconsistent_text,
    exact_duplicates,
    fuzzy_duplicates,
    impute_column,
    iqr_bounds,
    missing_summary,
    near_duplicates,
    normalize_text,
    outlier_mask,
    outlier_summary,
    remove_exact_duplicates,
    remove_near_duplicates,
    sentinel_value_counts,
    treat_outliers,
    unknown_marker_counts,
)
from modules.data_loader import coerce_numeric_like_columns, infer_semantic_type, to_numeric
from modules.ui import download_button, frame_to_csv, page_header, section, show_table

CONVERSION_TARGETS = ["numeric (float)", "integer", "datetime", "category", "text"]


def _apply(new_frame: pd.DataFrame, action: str, detail: str) -> None:
    """Store a cleaned frame, log the action and refresh the page."""
    before = len(st.session_state["df"])
    st.session_state["df"] = new_frame
    ui.log_action(action, detail, before, len(new_frame))
    st.session_state["filtered_df"] = new_frame
    st.rerun()


def render() -> None:
    frame: pd.DataFrame = st.session_state["df"]
    raw = st.session_state.get("df_raw")
    page_header("Data Cleaning",
                "Detect and fix the problems in the data. Each operation is applied only "
                "when you click its button, so nothing is changed behind your back.")

    if raw is not None:
        columns = st.columns(4)
        columns[0].metric("Rows now", f"{len(frame):,}",
                          delta=f"{len(frame) - len(raw):,}" if len(frame) != len(raw) else None)
        columns[1].metric("Columns now", f"{frame.shape[1]}",
                          delta=f"{frame.shape[1] - raw.shape[1]}" if frame.shape[1] != raw.shape[1] else None)
        columns[2].metric("Missing cells", f"{int(frame.isna().sum().sum()):,}")
        columns[3].metric("Duplicate rows", f"{int(frame.duplicated().sum()):,}")

    tabs = st.tabs(["Missing values", "Duplicates", "Data types", "Outliers",
                    "Text consistency", "Cleaning log"])

    # ------------------------------------------------------------------ #
    with tabs[0]:
        _missing_tab(frame)
    with tabs[1]:
        _duplicates_tab(frame)
    with tabs[2]:
        _types_tab(frame)
    with tabs[3]:
        _outliers_tab(frame)
    with tabs[4]:
        _text_tab(frame)
    with tabs[5]:
        _log_tab()


def _missing_tab(frame: pd.DataFrame) -> None:
    section("Missing value report", "Counts and percentages per column, detected automatically.")
    summary = missing_summary(frame)
    show_table(summary, max_rows=60, height=300)
    total = int(frame.isna().sum().sum())
    if total == 0:
        st.success("This dataset has no missing values.")
        return

    st.divider()
    section("Fill missing values",
            "Choose the columns and the strategy. Mean and median need numeric columns; "
            "mode works for categories; drop removes rows or the whole column.")
    with st.form("missing_form"):
        columns = st.multiselect(
            "Columns to fill",
            [c for c in frame.columns if frame[c].isna().any()],
            default=[c for c in frame.columns if frame[c].isna().any()][:3],
            help="Only columns that actually contain missing values are listed.")
        strategy = st.selectbox("Strategy", config.MISSING_STRATEGIES, index=2,
                                help="mean / median / mode / constant fill values; "
                                     "'drop rows' and 'drop column' remove data instead.")
        constant = st.text_input("Constant value (only used by the 'constant' strategy)", "0")
        confirmed = st.checkbox("I understand this changes the working dataset", value=True)
        submitted = st.form_submit_button("Apply to selected columns", type="primary")

    if submitted:
        if not columns:
            st.warning("Select at least one column.")
        elif not confirmed:
            st.warning("Tick the confirmation box to apply the change.")
        else:
            working = frame
            messages = []
            try:
                if strategy == "drop rows":
                    working = working.dropna(subset=columns)
                    messages.append(f"Dropped {len(frame) - len(working)} rows with missing "
                                    f"values in {len(columns)} column(s).")
                elif strategy == "drop column":
                    working = working.drop(columns=columns)
                    messages.append(f"Dropped {len(columns)} column(s).")
                else:
                    for column in columns:
                        working, message = impute_column(working, column, strategy, constant)
                        messages.append(message)
            except (ValueError, KeyError) as exc:
                st.error(str(exc))
                st.stop()
            _apply(working, f"Missing values - {strategy}", " ".join(messages))

    st.divider()
    section("Drop rows with missing values",
            "Useful when only a few rows are incomplete.")
    with st.form("drop_rows_form"):
        columns = st.multiselect("Check missing values in", list(frame.columns),
                                 default=list(frame.columns)[:5])
        how = st.radio("Drop a row when", ["any selected column is empty",
                                           "all selected columns are empty"],
                       horizontal=True)
        submitted = st.form_submit_button("Drop those rows")
    if submitted and columns:
        working = frame.dropna(subset=columns, how="any" if how.startswith("any") else "all")
        _apply(working, "Drop rows with missing values",
               f"Removed {len(frame) - len(working)} rows.")


def _duplicates_tab(frame: pd.DataFrame) -> None:
    section("Exact duplicates", "Rows that are identical in every column.")
    exact = exact_duplicates(frame)
    st.metric("Exact duplicate rows", f"{len(exact):,}")
    if not exact.empty:
        show_table(exact.head(10), caption="Examples of exact duplicates", height=260)
        if st.button("Remove exact duplicates", type="primary", key="btn_exact"):
            working, message = remove_exact_duplicates(frame)
            _apply(working, "Remove exact duplicates", message)
    else:
        st.success("No exact duplicate rows were found.")

    st.divider()
    section("Partial (near) duplicates",
            "Rows that match on every column except the identifier - the same record "
            "entered twice with a different Response Id.")
    id_like = [c for c in frame.columns
               if frame[c].nunique(dropna=True) == len(frame) and frame[c].nunique() > 50]
    ignore = st.multiselect("Ignore these columns when comparing", list(frame.columns),
                            default=id_like[:2],
                            help="Usually the response identifier. Leave empty to compare every column.")
    involved, representatives = near_duplicates(frame, ignore)
    partial_count = max(len(involved) - len(representatives), 0)
    st.metric("Partial duplicates", f"{partial_count:,}")
    if partial_count:
        show_table(representatives.head(10), caption="One example row per duplicate group", height=260)
        if st.button("Remove partial duplicates", key="btn_near"):
            working, message = remove_near_duplicates(frame, ignore)
            _apply(working, "Remove partial duplicates", message)
    else:
        st.success("No partial duplicates were found with this comparison.")

    st.divider()
    with st.expander("Fuzzy search (typing differences, not exact repeats)"):
        st.caption("Compares the first 1,500 rows pairwise and lists pairs that are at least "
                   "as similar as the threshold. Useful for names and free text.")
        columns = st.multiselect("Columns to compare", list(frame.columns), key="fuzzy_cols",
                                 default=list(frame.columns)[:1])
        threshold = st.slider("Similarity threshold", 0.70, 0.99, 0.90, 0.01)
        if st.button("Search for similar rows", key="btn_fuzzy"):
            pairs = fuzzy_duplicates(frame, columns, threshold)
            st.session_state["fuzzy_results"] = pairs
        pairs = st.session_state.get("fuzzy_results")
        if isinstance(pairs, pd.DataFrame):
            if pairs.empty:
                st.info("No similar pairs above this threshold.")
            else:
                show_table(pairs, caption=f"{len(pairs)} candidate pairs", height=300)


def _types_tab(frame: pd.DataFrame) -> None:
    section("Convert column data types",
            "Numbers stored as text become real numbers, text dates become datetimes.")
    table = pd.DataFrame({
        "Column": frame.columns,
        "Pandas dtype": [str(frame[c].dtype) for c in frame.columns],
        "Detected type": [infer_semantic_type(frame[c], c) for c in frame.columns],
        "Example": [str(frame[c].dropna().iloc[0])[:40] if frame[c].notna().any() else ""
                    for c in frame.columns],
    })
    show_table(table, max_rows=80, height=320)

    columns = st.columns([2, 2, 1])
    column = columns[0].selectbox("Column", list(frame.columns), key="type_column")
    target = columns[1].selectbox("New type", CONVERSION_TARGETS, key="type_target")
    convert = columns[2].button("Convert", type="primary", key="btn_convert")
    if convert:
        try:
            working, message = convert_column_type(frame, column, target)
        except (KeyError, ValueError) as exc:
            st.error(str(exc))
        else:
            _apply(working, "Convert data type", message)

    st.divider()
    numeric_as_text = [c for c in frame.columns
                       if infer_semantic_type(frame[c], c) == "numeric"
                       and not pd.api.types.is_numeric_dtype(frame[c])]
    if numeric_as_text:
        st.warning(f"{len(numeric_as_text)} column(s) hold numbers as text: "
                   + ", ".join(numeric_as_text[:10]))
        if st.button("Convert all of them to numbers", key="btn_auto_numeric"):
            working, converted = coerce_numeric_like_columns(frame)
            _apply(working, "Auto-convert numeric text",
                   f"Converted {len(converted)} column(s): {', '.join(converted[:10])}")
    else:
        st.success("Every numeric-looking column already has a numeric dtype.")


def _outliers_tab(frame: pd.DataFrame) -> None:
    section("Outlier detection with the IQR rule",
            "Lower fence = Q1 - 1.5 x IQR, upper fence = Q3 + 1.5 x IQR. "
            "Values outside the fences are outliers.")
    multiplier = st.slider("IQR multiplier", 1.0, 3.0, 1.5, 0.1,
                           help="1.5 is the standard Tukey rule; 3.0 keeps only extreme values.")
    numeric_columns = [c for c in frame.columns if infer_semantic_type(frame[c], c) == "numeric"]
    if not numeric_columns:
        st.info("This dataset has no numeric columns, so the IQR rule cannot be applied.")
        return
    table = outlier_summary(frame, numeric_columns, multiplier)
    show_table(table, max_rows=60, height=300,
               caption=f"Outlier counts with a {multiplier} x IQR fence")
    if table.empty:
        return

    column = st.selectbox("Column to inspect", table["Column"].tolist(), key="outlier_column")
    stats = iqr_bounds(frame[column], multiplier)
    metrics = st.columns(4)
    metrics[0].metric("Q1", f"{stats['q1']:,.2f}")
    metrics[1].metric("Q3", f"{stats['q3']:,.2f}")
    metrics[2].metric("Lower fence", f"{stats['lower']:,.2f}")
    metrics[3].metric("Upper fence", f"{stats['upper']:,.2f}")

    mask = outlier_mask(frame, column, multiplier)
    if mask.any():
        show_table(frame.loc[mask, [column]].head(15), caption="Example outlier rows", height=220)

    action = st.radio("What should happen to these outliers?",
                      ["keep", "remove", "cap", "mark missing"], horizontal=True,
                      key="outlier_action")
    if st.button("Apply to the dataset", type="primary", key="btn_outlier"):
        try:
            working, message = treat_outliers(frame, column, action, multiplier)
        except ValueError as exc:
            st.error(str(exc))
        else:
            _apply(working, f"Outliers - {action}", message)


def _text_tab(frame: pd.DataFrame) -> None:
    section("Text formatting inconsistencies",
            "Values such as 'egypt', 'Egypt ' and 'EGYPT' are the same category written "
            "three ways; they distort every frequency count.")
    table = detect_inconsistent_text(frame)
    if table.empty:
        st.success("No inconsistent casing or spacing was detected.")
    else:
        show_table(table, max_rows=40, height=280)
        column = st.selectbox("Column to normalise", table["Column"].tolist(), key="text_column")
        mode = st.radio("Normalisation", ["trim", "lower", "upper", "title"], horizontal=True,
                        key="text_mode",
                        help="trim removes extra spaces; title gives 'Egypt' style capitalisation.")
        if st.button("Normalise this column", type="primary", key="btn_text"):
            working, message = normalize_text(frame, column, mode)
            _apply(working, "Normalise text", message)

    st.divider()
    section("Placeholder answers", "Unknown, N/A and 'Not Specified' are not real values.")
    placeholders = unknown_marker_counts(frame)
    sentinels = sentinel_value_counts(frame)
    if placeholders.empty and sentinels.empty:
        st.success("No placeholder values were found.")
        return
    if not placeholders.empty:
        show_table(placeholders, caption="Text placeholders", height=240)
    if not sentinels.empty:
        show_table(sentinels, caption="Sentinel numbers (999, -1, ...)", height=200)

    columns = st.multiselect("Columns to treat", list(frame.columns), key="placeholder_cols",
                             default=placeholders["Column"].tolist()[:3] if not placeholders.empty else [])
    if st.button("Replace placeholders with missing values", key="btn_placeholders") and columns:
        working = frame.copy()
        changed = 0
        for column in columns:
            text = working[column].astype("string").str.strip().str.lower()
            mask = text.isin(config.UNKNOWN_MARKERS)
            changed += int(mask.sum())
            working.loc[mask, column] = np.nan
        _apply(working, "Replace placeholders", f"Replaced {changed} placeholder values with NaN.")


def _log_tab() -> None:
    section("Cleaning history", "Every action applied in this session, in order.")
    log = st.session_state.get("cleaning_log") or []
    if not log:
        st.info("No cleaning action has been applied yet.")
    else:
        show_table(pd.DataFrame(log), max_rows=100, height=340)
        download_button("Download cleaning log (CSV)", frame_to_csv(pd.DataFrame(log)),
                        "cleaning_log.csv", "text/csv", "dl_clean_log")
    st.divider()
    columns = st.columns([1, 1, 2])
    if columns[0].button("Reset the dataset to the original upload", type="secondary",
                         key="btn_reset"):
        ui.reset_to_raw()
        st.rerun()
    raw = st.session_state.get("df_raw")
    if raw is not None:
        columns[2].caption(f"Original upload: {len(raw):,} rows x {raw.shape[1]} columns. "
                           f"Working copy: {len(st.session_state['df']):,} rows x "
                           f"{st.session_state['df'].shape[1]} columns.")
