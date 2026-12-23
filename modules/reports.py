"""
reports.py
==========
Report generation: the PDF analysis report (a bonus feature) plus the
Markdown/CSV versions of the same content.

The PDF is built with ReportLab so it works on any machine that can run the
app - no browser, LaTeX or Word needed.
"""

from __future__ import annotations

import io
from datetime import datetime

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ACCENT = colors.HexColor("#1F3A5F")
LIGHT = colors.HexColor("#EEF2F7")


def _styles() -> dict:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("title", parent=base["Title"], fontSize=22,
                                textColor=ACCENT, spaceAfter=6),
        "subtitle": ParagraphStyle("subtitle", parent=base["Normal"], fontSize=11,
                                   textColor=colors.HexColor("#555555"), alignment=TA_LEFT,
                                   spaceAfter=18),
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontSize=15,
                             textColor=ACCENT, spaceBefore=14, spaceAfter=8),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontSize=12,
                             textColor=ACCENT, spaceBefore=10, spaceAfter=6),
        "body": ParagraphStyle("body", parent=base["BodyText"], fontSize=9.5,
                               leading=13.5, spaceAfter=6),
        "small": ParagraphStyle("small", parent=base["BodyText"], fontSize=8,
                                textColor=colors.HexColor("#666666")),
        "cell": ParagraphStyle("cell", parent=base["BodyText"], fontSize=7.4, leading=9),
        "cellhead": ParagraphStyle("cellhead", parent=base["BodyText"], fontSize=7.6,
                                   leading=9.5, textColor=colors.white),
    }


def _table(data: pd.DataFrame, styles: dict, max_rows: int = 25, max_columns: int = 9,
           column_widths: list[float] | None = None) -> Table:
    """Render a DataFrame as a compact ReportLab table."""
    frame = data.head(max_rows).copy()
    if frame.shape[1] > max_columns:
        frame = frame.iloc[:, :max_columns]
    header = [Paragraph(str(c), styles["cellhead"]) for c in frame.columns]
    rows = [[Paragraph(str(value)[:70], styles["cell"]) for value in record]
            for record in frame.astype(object).where(frame.notna(), "").values.tolist()]
    table = Table([header] + rows, colWidths=column_widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#C9D2DD")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    return table


def _footer(canvas, document) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#777777"))
    canvas.drawString(2 * cm, 1.1 * cm,
                      "Automated Data Analysis & Visualization Platform")
    canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {document.page}")
    canvas.restoreState()


def build_pdf_report(context: dict, figures: list[dict] | None = None) -> bytes:
    """Build the analysis report PDF.

    `context` is produced by the app and may contain:
        dataset_name, generated_at, overview (dict), quality (dict),
        cleaning_log (list of dict), descriptive (DataFrame),
        correlations (DataFrame), frequency (tuple(caption, DataFrame)),
        preprocessing (list of str), notes (list of str)
    `figures` is a list of {"name": str, "png": bytes, "caption": str}.
    """
    styles = _styles()
    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer, pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
        title="Data Analysis Report", author="Automated Data Analysis Platform",
    )
    story: list = []

    dataset_name = context.get("dataset_name", "Uploaded dataset")
    generated = context.get("generated_at") or datetime.now().strftime("%d %B %Y, %H:%M")

    story.append(Paragraph("Data Analysis Report", styles["title"]))
    story.append(Paragraph(
        f"Dataset: <b>{dataset_name}</b><br/>Generated: {generated}<br/>"
        "Produced by the Automated Data Analysis &amp; Visualization Platform", styles["subtitle"]))

    overview = context.get("overview") or {}
    if overview:
        story.append(Paragraph("1. Dataset overview", styles["h1"]))
        rows = [
            ("Rows", f"{overview.get('rows', 0):,}"),
            ("Columns", f"{overview.get('columns', 0):,}"),
            ("Numeric columns", overview.get("numeric_columns", 0)),
            ("Categorical columns", overview.get("categorical_columns", 0)),
            ("Datetime columns", overview.get("datetime_columns", 0)),
            ("Missing cells", f"{overview.get('missing_cells', 0):,} "
                              f"({overview.get('missing_pct', 0)}%)"),
            ("Duplicate rows", f"{overview.get('duplicate_rows', 0):,}"),
            ("Memory", f"{overview.get('memory_mb', 0)} MB"),
        ]
        story.append(_table(pd.DataFrame(rows, columns=["Property", "Value"]), styles,
                            max_rows=20, column_widths=[6 * cm, 6 * cm]))

    quality = context.get("quality") or {}
    if quality:
        story.append(Paragraph("2. Data quality", styles["h1"]))
        story.append(Paragraph(
            f"Automatic quality score: <b>{quality.get('score', 0):.0f}/100</b> "
            f"({quality.get('grade', '')}). {quality.get('summary', '')}", styles["body"]))
        checks = quality.get("checks")
        if isinstance(checks, pd.DataFrame) and not checks.empty:
            story.append(_table(checks, styles, max_rows=15,
                                column_widths=[4.6 * cm, 1.8 * cm, 9.6 * cm]))
        issues = quality.get("column_issues")
        if isinstance(issues, pd.DataFrame) and not issues.empty:
            story.append(Spacer(1, 6))
            story.append(Paragraph("Columns with detected problems", styles["h2"]))
            story.append(_table(issues, styles, max_rows=25))

    cleaning_log = context.get("cleaning_log") or []
    if cleaning_log:
        story.append(Paragraph("3. Cleaning actions applied", styles["h1"]))
        log_frame = pd.DataFrame(cleaning_log)
        story.append(_table(log_frame, styles, max_rows=30))

    descriptive = context.get("descriptive")
    if isinstance(descriptive, pd.DataFrame) and not descriptive.empty:
        story.append(Paragraph("4. Descriptive statistics", styles["h1"]))
        story.append(_table(descriptive, styles, max_rows=25))

    correlations = context.get("correlations")
    if isinstance(correlations, pd.DataFrame) and not correlations.empty:
        story.append(Paragraph("5. Strongest correlations", styles["h1"]))
        story.append(_table(correlations, styles, max_rows=12))

    frequency = context.get("frequency")
    if frequency:
        caption, table = frequency
        story.append(Paragraph(f"6. Frequency distribution - {caption}", styles["h1"]))
        story.append(_table(table, styles, max_rows=15))

    preprocessing = context.get("preprocessing") or []
    if preprocessing:
        story.append(Paragraph("7. Preprocessing steps", styles["h1"]))
        for line in preprocessing:
            story.append(Paragraph(f"&bull; {line}", styles["body"]))

    if figures:
        story.append(PageBreak())
        story.append(Paragraph("8. Generated charts", styles["h1"]))
        for item in figures:
            png = item.get("png")
            if not png:
                continue
            try:
                image = Image(io.BytesIO(png))
                ratio = image.imageHeight / image.imageWidth
                width = 16 * cm
                image.drawWidth = width
                image.drawHeight = min(width * ratio, 11 * cm)
            except Exception:  # pragma: no cover - corrupt image
                continue
            story.append(KeepTogether([
                Paragraph(item.get("caption") or item.get("name", "Chart"), styles["h2"]),
                image,
                Spacer(1, 8),
            ]))

    notes = context.get("notes") or []
    if notes:
        story.append(Paragraph("Notes", styles["h1"]))
        for note in notes:
            story.append(Paragraph(f"&bull; {note}", styles["body"]))

    story.append(Spacer(1, 12))
    story.append(Paragraph(
        "This report was generated automatically from the dataset that was uploaded to the "
        "application. Statistics describe that file only; they are not a substitute for "
        "checking the data's origin and meaning.", styles["small"]))

    document.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buffer.getvalue()


def build_markdown_report(context: dict) -> str:
    """The same report as Markdown, for readers who prefer plain text."""
    overview = context.get("overview") or {}
    quality = context.get("quality") or {}
    lines = [
        "# Data Analysis Report",
        "",
        f"**Dataset:** {context.get('dataset_name', 'Uploaded dataset')}  ",
        f"**Generated:** {context.get('generated_at') or datetime.now().strftime('%d %B %Y, %H:%M')}",
        "",
        "## 1. Dataset overview",
        "",
        "| Property | Value |",
        "| --- | --- |",
    ]
    for label, key in [("Rows", "rows"), ("Columns", "columns"),
                       ("Numeric columns", "numeric_columns"),
                       ("Categorical columns", "categorical_columns"),
                       ("Missing cells", "missing_cells"), ("Duplicate rows", "duplicate_rows")]:
        lines.append(f"| {label} | {overview.get(key, '')} |")

    if quality:
        lines += ["", "## 2. Data quality", "",
                  f"Quality score: **{quality.get('score', 0):.0f}/100** ({quality.get('grade', '')})",
                  "", quality.get("summary", ""), ""]
        checks = quality.get("checks")
        if isinstance(checks, pd.DataFrame) and not checks.empty:
            lines.append(checks.to_markdown(index=False))

    cleaning_log = context.get("cleaning_log") or []
    if cleaning_log:
        lines += ["", "## 3. Cleaning actions", ""]
        for entry in cleaning_log:
            lines.append(f"- {entry.get('Action', '')} - {entry.get('Detail', '')}")

    descriptive = context.get("descriptive")
    if isinstance(descriptive, pd.DataFrame) and not descriptive.empty:
        lines += ["", "## 4. Descriptive statistics", "",
                  descriptive.head(30).to_markdown(index=False)]

    correlations = context.get("correlations")
    if isinstance(correlations, pd.DataFrame) and not correlations.empty:
        lines += ["", "## 5. Strongest correlations", "",
                  correlations.to_markdown(index=False)]

    preprocessing = context.get("preprocessing") or []
    if preprocessing:
        lines += ["", "## 6. Preprocessing steps", ""]
        lines += [f"- {step}" for step in preprocessing]

    figures = context.get("figures") or []
    if figures:
        lines += ["", "## 7. Charts", ""]
        lines += [f"- {item.get('name', 'Chart')}" for item in figures]

    return "\n".join(lines)


def overview_csv(context: dict) -> bytes:
    """The overview and quality tables as one CSV."""
    parts = []
    overview = context.get("overview") or {}
    if overview:
        parts.append(pd.DataFrame(overview.items(), columns=["Property", "Value"]))
    quality = context.get("quality") or {}
    checks = quality.get("checks")
    if isinstance(checks, pd.DataFrame) and not checks.empty:
        parts.append(checks)
    cleaning_log = context.get("cleaning_log") or []
    if cleaning_log:
        parts.append(pd.DataFrame(cleaning_log))
    if not parts:
        parts.append(pd.DataFrame({"Info": ["No content available"]}))
    buffer = io.StringIO()
    for index, part in enumerate(parts):
        if index:
            buffer.write("\n")
        part.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")
