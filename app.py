"""
Automated Data Analysis & Visualization Platform
================================================
Streamlit entry point for the Software Quality course project.

The application loads any CSV or Excel file, describes it, cleans it, explores
it, visualises it, preprocesses it and exports the results - without knowing a
single column name in advance.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from modules import config, ui
from modules.data_loader import DataLoadError, dataset_overview, excel_sheet_names, load_dataframe
from views import cleaning, dashboard, eda, explorer, export, preprocessing_view, so_view, viz

st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGE_RENDERERS = {
    "dashboard": ("Dashboard", dashboard.render),
    "explorer": ("Data Explorer", explorer.render),
    "cleaning": ("Data Cleaning", cleaning.render),
    "eda": ("Exploratory Data Analysis", eda.render),
    "visualization": ("Visualization", viz.render),
    "preprocessing": ("Data Preprocessing", preprocessing_view.render),
    "export": ("Export & Download", export.render),
    "so_analysis": ("Survey questions Q1-Q22", so_view.render),
}

BUNDLED_DATASET = Path(__file__).parent / "data" / "so_survey.xlsx"


def inject_style() -> None:
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1500px;}
        section[data-testid="stSidebar"] {background: #f5f7fb;}
        section[data-testid="stSidebar"] .block-container {padding-top: 1rem;}
        h1 {letter-spacing: -0.02em;}
        div[data-testid="stMetric"] {
            background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px;
            padding: 10px 14px;
        }
        div[data-testid="stMetricLabel"] {font-size: 0.78rem; color: #55637a;}
        .app-badge {
            display:inline-block; padding:2px 8px; border-radius:999px; font-size:0.72rem;
            background:#e8eef8; color:#1F3A5F; margin-right:6px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def sidebar_upload() -> None:
    """The upload box, the sheet selector and the dataset summary."""
    st.sidebar.markdown("### 📊 Data Analysis Platform")
    st.sidebar.caption("Upload a file, then move through the seven sections.")

    uploaded = st.sidebar.file_uploader(
        "Dataset (CSV or Excel)",
        type=["csv", "txt", "tsv", "xlsx", "xls", "xlsm"],
        help="Any dataset works: the app reads the column names and types from the file.",
    )

    bundled = st.sidebar.button("Load the bundled Stack Overflow workbook", key="btn_bundled",
                                disabled=not BUNDLED_DATASET.exists())
    if bundled:
        st.session_state["_prefer_bundled"] = True

    # An uploaded file that is still in the uploader used to be re-applied on every
    # run, so pressing the bundled button looked like it did nothing. A new upload
    # clears the preference again.
    if uploaded is not None:
        digest = hashlib.md5(uploaded.getvalue()).hexdigest()
        if st.session_state.get("_upload_digest") != digest:
            st.session_state["_upload_digest"] = digest
            st.session_state["_prefer_bundled"] = False

    if bundled:
        data = BUNDLED_DATASET.read_bytes()
        names = excel_sheet_names(data)
        sheet = "Student Dataset" if "Student Dataset" in names else names[0]
        _load(data, BUNDLED_DATASET.name, sheet)
        if uploaded is not None:
            st.sidebar.caption("Using the bundled workbook. Remove the uploaded file, or "
                               "upload another one, to switch back.")

    elif uploaded is not None and not st.session_state.get("_prefer_bundled"):
        data = uploaded.getvalue()
        is_excel = uploaded.name.lower().endswith((".xlsx", ".xls", ".xlsm"))
        sheet = None
        if is_excel:
            try:
                names = excel_sheet_names(data)
            except DataLoadError as exc:
                st.sidebar.error(str(exc))
                return
            default = names.index("Student Dataset") if "Student Dataset" in names else 0
            sheet = st.sidebar.selectbox("Excel sheet", names, index=default, key="sheet_choice")
        _load(data, uploaded.name, sheet)

    if ui.has_data():
        frame = st.session_state["df"]
        overview = dataset_overview(frame)
        st.sidebar.divider()
        st.sidebar.markdown(f"**{st.session_state.get('dataset_name', 'dataset')}**")
        st.sidebar.caption(f"{overview['rows']:,} rows x {overview['columns']} columns | "
                           f"{overview['numeric_columns']} numeric | "
                           f"{overview['categorical_columns']} categorical")
        if st.sidebar.button("Reload the original file", key="btn_reload"):
            ui.reset_to_raw()
            st.rerun()


def _load(data: bytes, name: str, sheet: str | None) -> None:
    """Load bytes into session state, only when the file or sheet changed."""
    key = hashlib.md5(data).hexdigest() + "|" + str(sheet)
    if st.session_state.get("_loaded_key") == key:
        return
    try:
        with st.spinner("Reading the file..."):
            frame = load_dataframe(data, name, sheet)
    except DataLoadError as exc:
        st.sidebar.error(str(exc))
        return
    except Exception as exc:  # noqa: BLE001 - never show a traceback to the user
        st.sidebar.error(f"This file could not be read: {exc}")
        return
    if frame.empty:
        st.sidebar.error("The file was read but contains no rows.")
        return
    label = name if not sheet else f"{name} - {sheet}"
    ui.set_dataset(frame, label, data)
    st.session_state["_loaded_key"] = key
    st.session_state["_loaded_sheet"] = sheet
    st.rerun()


def sidebar_navigation() -> str:
    st.sidebar.divider()
    st.sidebar.markdown("### Sections")
    keys = [key for key, _, _ in config.PAGES]
    labels = [label for _, label, _ in config.PAGES]
    default_index = 0
    choice = st.sidebar.radio("Navigation", labels, index=default_index,
                              label_visibility="collapsed", key="nav_choice")
    page = keys[labels.index(choice)]

    st.sidebar.divider()
    st.sidebar.caption("Generic sections work on any dataset. The last section answers the "
                       "22 questions of the Stack Overflow workbook.")
    st.sidebar.toggle("Show technical details on errors", key="show_tracebacks")
    st.sidebar.caption(f"Version {config.APP_VERSION}")
    return page


def landing_page() -> None:
    st.title("Automated Data Analysis & Visualization Platform")
    st.markdown(
        "A Streamlit application that reads **any** CSV or Excel dataset and takes it through "
        "cleaning, exploration, visualisation, preprocessing and export - with no code changes "
        "and no hard-coded column names."
    )
    columns = st.columns(3)
    with columns[0]:
        st.markdown("#### 1-2. Upload and clean")
        st.markdown("- CSV and Excel, every sheet\n- Dimensions, dtypes, head/tail\n"
                    "- Missing values, duplicates\n- Type conversion, IQR outliers")
    with columns[1]:
        st.markdown("#### 3-5. Analyse and visualise")
        st.markdown("- Mean, median, mode, std, min, max\n- Frequency and group-by\n"
                    "- Correlations and relationships\n- Seven chart types")
    with columns[2]:
        st.markdown("#### 6-7. Preprocess and export")
        st.markdown("- Label / One-Hot encoding\n- StandardScaler, MinMaxScaler\n"
                    "- Cleaned CSV and Excel\n- PDF report and chart images")

    st.info("**Start here:** upload a file in the sidebar, or press "
            "**Load the bundled Stack Overflow workbook** to see the app on the project dataset.")
    if not BUNDLED_DATASET.exists():
        st.caption("The bundled workbook is not present in this copy; upload your own file instead.")

    st.divider()
    st.markdown("#### Requirements covered")
    st.markdown(
        "| # | Requirement | Where it lives |\n"
        "| --- | --- | --- |\n"
        "| 1 | Dataset upload | Data Explorer |\n"
        "| 2 | Data cleaning | Data Cleaning |\n"
        "| 3 | EDA | Exploratory Data Analysis |\n"
        "| 4 | Visualization | Visualization |\n"
        "| 5 | Preprocessing | Data Preprocessing |\n"
        "| 6 | Dynamic application | the sidebar of every page |\n"
        "| 7 | Export | Export & Download |"
    )


def main() -> None:
    inject_style()
    ui.init_state()
    sidebar_upload()
    page = sidebar_navigation()

    if not ui.has_data():
        landing_page()
        return

    # Advanced filters apply to the read-only analysis pages.
    filtered = ui.render_filter_panel(st.session_state["df"])
    st.session_state["filtered_df"] = filtered

    title, renderer = PAGE_RENDERERS[page]
    if page not in {"dashboard", "explorer", "cleaning", "preprocessing", "export", "so_analysis"}:
        ui.filter_summary(st.session_state["df"], filtered)
    ui.guarded(title, renderer)


if __name__ == "__main__":
    main()
