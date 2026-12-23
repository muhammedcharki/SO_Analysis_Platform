"""
views/export.py
===============
Page 7: Export & Download. Cleaned data as CSV and Excel, the analysis report
as PDF and Markdown, and every generated chart as an image.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from modules import ui
from modules.data_analysis import correlation_matrix, frequency_table, top_correlations
from modules.data_loader import dataset_overview, descriptive_statistics, profile_table
from modules.quality import build_quality_report, quality_summary_text
from modules.reports import build_markdown_report, build_pdf_report, overview_csv
from modules.so_analysis import results_to_dataframe
from modules.ui import (
    download_button,
    frame_to_csv,
    frame_to_excel,
    page_header,
    section,
    show_table,
    zip_bytes,
)


def _frequency_choice(frame: pd.DataFrame) -> tuple[str, pd.DataFrame] | None:
    """Pick a sensible column for the frequency section of the report."""
    for column in frame.columns:
        if frame[column].dtype == object or str(frame[column].dtype) in {"string", "category"}:
            unique = frame[column].nunique(dropna=True)
            if 1 < unique <= 30:
                return column, frequency_table(frame, column, top_n=15)
    return None


def build_report_context(frame: pd.DataFrame, dataset_name: str) -> dict:
    """Everything the PDF/Markdown report needs, collected in one place."""
    overview = dataset_overview(frame)
    quality = build_quality_report(frame)
    quality_payload = dict(quality)
    quality_payload["summary"] = quality_summary_text(quality)
    correlations = correlation_matrix(frame)
    charts = st.session_state.get("charts", {})
    figures = [{"name": name, "caption": payload.get("caption", name), "png": payload["png"]}
               for name, payload in charts.items()]
    frequency = _frequency_choice(frame)
    return {
        "dataset_name": dataset_name,
        "generated_at": datetime.now().strftime("%d %B %Y, %H:%M"),
        "overview": overview,
        "quality": quality_payload,
        "cleaning_log": st.session_state.get("cleaning_log") or [],
        "descriptive": descriptive_statistics(frame),
        "correlations": top_correlations(correlations, 10),
        "frequency": frequency,
        "preprocessing": st.session_state.get("preprocessing_log") or [],
        "figures": figures,
        "notes": [
            f"Working dataset: {frame.shape[0]:,} rows x {frame.shape[1]} columns.",
            "Charts included: " + (", ".join(charts.keys()) if charts else "none created yet"),
        ],
    }


def render() -> None:
    frame: pd.DataFrame = st.session_state["df"]
    dataset_name = st.session_state.get("dataset_name", "dataset")
    cleaned = st.session_state.get("df_preprocessed")
    charts = st.session_state.get("charts", {})
    page_header("Export & Download",
                "Take the results away: cleaned data, reports and chart images.")

    metrics = st.columns(4)
    metrics[0].metric("Dataset", f"{frame.shape[0]:,} x {frame.shape[1]}")
    metrics[1].metric("Cleaning actions", len(st.session_state.get("cleaning_log") or []))
    metrics[2].metric("Charts in gallery", len(charts))
    metrics[3].metric("Preprocessed copy",
                      "yes" if cleaned is not None else "no")

    # ------------------------------------------------------------------ #
    section("1. Cleaned dataset")
    columns = st.columns(2)
    with columns[0]:
        download_button("Download cleaned data as CSV", frame_to_csv(frame),
                        "cleaned_dataset.csv", "text/csv", "dl_clean_csv")
        st.caption(f"{frame.shape[0]:,} rows x {frame.shape[1]} columns, UTF-8 with BOM "
                   "(opens correctly in Excel).")
    with columns[1]:
        sheets = {
            "Cleaned Data": frame,
            "Column Profile": profile_table(frame),
            "Descriptive Stats": descriptive_statistics(frame),
            "Missing Values": build_quality_report(frame)["missing_table"],
            "Quality Checks": build_quality_report(frame)["checks"],
        }
        log = st.session_state.get("cleaning_log") or []
        if log:
            sheets["Cleaning Log"] = pd.DataFrame(log)
        if cleaned is not None:
            sheets["Preprocessed"] = cleaned
        results = st.session_state.get("so_results")
        if results:
            sheets["SO Questions"] = results_to_dataframe(results)
        try:
            excel_bytes = frame_to_excel(sheets)
        except Exception as exc:  # noqa: BLE001 - Excel writing can fail on odd data
            st.error(f"The Excel workbook could not be built: {exc}")
        else:
            download_button("Download Excel workbook (all sheets)", excel_bytes,
                            "analysis_workbook.xlsx",
                            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            "dl_clean_xlsx")
            st.caption(f"Workbook sheets: {', '.join(sheets.keys())}.")

    # ------------------------------------------------------------------ #
    section("2. Analysis report")
    context = build_report_context(frame, dataset_name)
    columns = st.columns(3)
    with columns[0]:
        try:
            pdf = build_pdf_report(context, context["figures"])
        except Exception as exc:  # noqa: BLE001
            st.error(f"The PDF report could not be built: {exc}")
        else:
            download_button("Download analysis report (PDF)", pdf,
                            "analysis_report.pdf", "application/pdf", "dl_report_pdf")
            st.caption(f"{len(pdf) / 1024:.0f} KB, includes the charts in the gallery.")
    with columns[1]:
        markdown = build_markdown_report(context)
        download_button("Download report (Markdown)", markdown,
                        "analysis_report.md", "text/markdown", "dl_report_md")
        st.caption("Plain-text version of the same report.")
    with columns[2]:
        download_button("Download report tables (CSV)", overview_csv(context),
                        "report_tables.csv", "text/csv", "dl_report_csv")
        st.caption("Overview, quality checks and cleaning log in one CSV.")

    with st.expander("Preview of the report content", expanded=False):
        st.markdown(build_markdown_report(context)[:6000])

    # ------------------------------------------------------------------ #
    section("3. Visualizations")
    if not charts:
        st.info("No chart has been created yet. Build one in the Visualization page "
                "(or run the survey page) and it will appear here.")
    else:
        gallery = list(charts.items())
        for start in range(0, len(gallery), 2):
            columns = st.columns(2)
            for column, (name, payload) in zip(columns, gallery[start:start + 2]):
                with column:
                    st.image(payload["png"], caption=payload.get("caption", name))
                    st.download_button("Download PNG", data=payload["png"],
                                       file_name=f"{name}.png", mime="image/png",
                                       key=f"dl_chart_{name}")
        download_button(f"Download all {len(charts)} charts (ZIP)",
                        zip_bytes({f"{name}.png": payload["png"] for name, payload in gallery}),
                        "charts.zip", "application/zip", "dl_all_charts")

    # ------------------------------------------------------------------ #
    section("4. Preprocessed dataset")
    if cleaned is None:
        st.info("No preprocessing has been applied. Create it in the Data Preprocessing page.")
    else:
        columns = st.columns(2)
        with columns[0]:
            download_button("Download preprocessed data (CSV)", frame_to_csv(cleaned),
                            "preprocessed_dataset.csv", "text/csv", "dl_export_pp_csv")
        with columns[1]:
            download_button("Download preprocessed data (Excel)",
                            frame_to_excel({"Preprocessed": cleaned}),
                            "preprocessed_dataset.xlsx",
                            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            "dl_export_pp_xlsx")

    # ------------------------------------------------------------------ #
    section("5. Survey questions Q1-Q22")
    results = st.session_state.get("so_results")
    if not results:
        st.info("Run the dataset-specific page to generate the Q1-Q22 answers, then export them here.")
    else:
        summary = results_to_dataframe(results)
        show_table(summary, max_rows=25, height=300)
        download_button("Download the 22 answers (CSV)", frame_to_csv(summary),
                        "so_answers.csv", "text/csv", "dl_so_csv")

    # ------------------------------------------------------------------ #
    st.divider()
    section("Download everything at once")
    bundle: dict[str, bytes] = {
        "cleaned_dataset.csv": frame_to_csv(frame),
        "analysis_report.md": build_markdown_report(context).encode("utf-8"),
        "report_tables.csv": overview_csv(context),
    }
    try:
        bundle["analysis_workbook.xlsx"] = frame_to_excel(sheets)
        bundle["analysis_report.pdf"] = build_pdf_report(context, context["figures"])
    except Exception:  # noqa: BLE001 - the CSV/Markdown parts are still useful
        pass
    for name, payload in charts.items():
        bundle[f"charts/{name}.png"] = payload["png"]
    if cleaned is not None:
        bundle["preprocessed_dataset.csv"] = frame_to_csv(cleaned)
    download_button("Download the complete bundle (ZIP)", zip_bytes(bundle),
                    "analysis_output.zip", "application/zip", "dl_bundle")
    st.caption(f"The bundle contains {len(bundle)} files.")
