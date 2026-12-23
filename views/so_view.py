"""
views/so_view.py
================
The dataset-specific page: answers to Q1-Q22 of the Stack Overflow Developer
Survey 2026 workbook.

It is deliberately separate from the seven generic sections. On any other
dataset it still opens, states which questions cannot be answered, and leaves
the rest of the application untouched.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules import ui
from modules.so_analysis import evaluate, resolved_table, results_to_dataframe
from modules.ui import download_button, frame_to_csv, page_header, section, show_figure, show_table


def render() -> None:
    frame: pd.DataFrame = st.session_state["df"]
    page_header("Stack Overflow Survey - Analysis Questions Q1-Q22",
                "Dataset-specific page. The seven generic sections work on any file; this one "
                "answers the 22 questions of the project workbook.")

    st.info(
        "**How this page stays safe for other datasets:** every question looks for the column it "
        "needs by name. If the column is missing, that question reports 'not applicable' instead of "
        "failing, and the generic sections keep working. Nothing outside this page refers to a "
        "specific column name."
    )

    with st.expander("Which columns will be used?", expanded=False):
        show_table(resolved_table(frame), max_rows=30, height=430)

    results = st.session_state.get("so_results")
    columns = st.columns([1, 1, 2])
    if columns[0].button("Run the 22 questions", type="primary", key="btn_run_so"):
        with st.spinner("Computing the 22 answers on the current dataset..."):
            st.session_state["so_results"] = evaluate(frame)
        st.rerun()
    if results:
        answered = sum(1 for result in results if result.applicable)
        columns[1].metric("Answered", f"{answered} / {len(results)}")
        columns[2].caption("Answers use the current working dataset, so cleaning done in the "
                           "Data Cleaning page is reflected here. Re-run after cleaning.")

    results = st.session_state.get("so_results")
    if not results:
        st.warning("Press **Run the 22 questions** to compute the answers on the uploaded data.")
        return

    summary = results_to_dataframe(results)
    download_button("Download all answers (CSV)", frame_to_csv(summary),
                    "so_answers.csv", "text/csv", "dl_so_page_csv")

    for result in results:
        status = "answered" if result.applicable else "not applicable"
        title = f"{result.qid} - {result.title} ({status})"
        with st.expander(title, expanded=result.qid in {"Q1", "Q2"}):
            st.markdown(f"**Question.** {result.question}")
            if not result.applicable:
                st.warning(result.note or "This question does not apply to the current dataset.")
                continue
            if result.answer:
                st.success(result.answer)
            for caption, table in result.tables.items():
                st.markdown(f"**{caption}**")
                show_table(table, height=280)
            for index, (caption, figure) in enumerate(result.figures):
                if figure is None:
                    continue
                show_figure(figure, f"{result.qid}_{index}_{caption[:30]}".replace(" ", "_"),
                            f"{result.qid}: {caption}")
            if result.insight:
                st.caption(result.insight)

    st.divider()
    section("All answers in one table")
    show_table(summary, max_rows=30, height=520)
    st.caption("Charts created on this page are added to the gallery, so they are included in "
               "the PDF report and in the chart downloads on the Export page.")
