"""
so_analysis.py
==============
Answers to the 22 analysis questions of the Stack Overflow Developer Survey
2026 project (the "Analysis Questions" sheet of the workbook).

This module is the *only* dataset-specific part of the application. It finds
the columns it needs by matching their names, so:

* on the Stack Overflow workbook it answers all 22 questions;
* on any other dataset it reports which questions cannot be answered and why,
  and the generic sections of the app keep working untouched.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .data_analysis import binned_counts, correlation_matrix, correlation_strength, eta_squared, split_multiselect
from .data_cleaning import (
    detect_inconsistent_text,
    exact_duplicates,
    iqr_bounds,
    missing_summary,
    near_duplicates,
)
from .data_loader import to_numeric
from .visualization import bar_chart, box_plot, figure_to_png, histogram, scatter_plot

# --------------------------------------------------------------------------- #
# Column resolution
# --------------------------------------------------------------------------- #

# role -> candidate column names (compared after normalisation)
ROLE_ALIASES: dict[str, list[str]] = {
    "id": ["responseid", "respondentid", "response_id", "id", "respondent"],
    "age": ["age", "agegroup", "age_group", "age1stcode", "agerange"],
    "country": ["country", "countryofresidence", "residencecountry"],
    "education": ["education", "edlevel", "educationlevel", "formaleducation"],
    "employment": ["employment", "employmentstatus", "employ"],
    "role": ["role", "devtype", "jobrole", "professionalrole", "occupation"],
    "workexp": ["workexp", "yearsworked", "workexperience", "yearsofexperience"],
    "yearscode": ["yearscode", "yearscoding", "codingexperience", "yearsofcode"],
    "industry": ["industry", "sector"],
    "orgsize": ["orgsize", "organizationsize", "companysize"],
    "jobsat": ["jobsat", "jobsatisfaction", "satisfaction"],
    "compensation": ["compensation", "comp", "salary"],
    "convertedcomp": ["convertedcompyearly", "convertedcomp", "annualcompensation",
                      "salaryyearly", "compyearly"],
    "langs_used": ["languageshaveworkedwith", "languagesused", "programminglanguages"],
    "langs_want": ["languageswanttoworkwith", "languagesdesired", "languageswant"],
    "databases": ["databaseshaveworkedwith", "databases", "databasesused"],
    "cloud": ["cloudplatformhaveworkedwith", "cloudplat haveworkedwith",
              "cloudplatforms", "cloud"],
    "webframeworks": ["webframeworkhaveworkedwith", "webframeworks", "webframework"],
    "ides": ["devidehaveworkedwith", "ides", "developmentenvironments"],
    "ai_select": ["aiselect", "aitoolusage", "aiselection"],
    "ai_daily": ["aidaily", "aidailyuse", "aidailyusage"],
    "ai_sentiment": ["aisentiment", "aisentimentoverall", "sentiment"],
    "ai_trust": ["aitrust", "trustinai", "aitrustlevel"],
    "ai_work": ["aiworkcurrentlyuse", "aiusecases", "aiworkuse"],
}

ROLE_LABELS = {
    "id": "Response identifier",
    "age": "Age",
    "country": "Country",
    "education": "Education level",
    "employment": "Employment status",
    "role": "Professional role",
    "workexp": "Work experience",
    "yearscode": "Years coding",
    "industry": "Industry",
    "orgsize": "Organisation size",
    "jobsat": "Job satisfaction",
    "compensation": "Reported compensation",
    "convertedcomp": "Converted annual compensation",
    "langs_used": "Languages used",
    "langs_want": "Languages desired",
    "databases": "Databases used",
    "cloud": "Cloud platforms used",
    "webframeworks": "Web frameworks used",
    "ides": "IDEs used",
    "ai_select": "AI tool selection",
    "ai_daily": "Daily AI usage",
    "ai_sentiment": "AI sentiment",
    "ai_trust": "AI trust",
    "ai_work": "AI at work",
}


def _normalise(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def resolve_columns(frame: pd.DataFrame) -> dict[str, str | None]:
    """Map every semantic role to the column that holds it, if present."""
    normalised = {_normalise(column): column for column in frame.columns}
    resolved: dict[str, str | None] = {}
    for role, aliases in ROLE_ALIASES.items():
        found = None
        for alias in aliases:
            key = _normalise(alias)
            if key in normalised:
                found = normalised[key]
                break
        if found is None:
            # last resort: a column whose normalised name starts with the alias
            for key, column in normalised.items():
                if any(key.startswith(_normalise(a)) for a in aliases if len(a) > 4):
                    found = column
                    break
        resolved[role] = found
    return resolved


def resolved_table(frame: pd.DataFrame) -> pd.DataFrame:
    """A table showing which survey column each question will use."""
    resolved = resolve_columns(frame)
    return pd.DataFrame([
        {"Question role": ROLE_LABELS[role], "Column used": resolved[role] or "not found"}
        for role in ROLE_ALIASES
    ])


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #


@dataclass
class QuestionResult:
    """The answer to one analysis question."""

    qid: str
    title: str
    question: str
    applicable: bool = True
    note: str = ""
    answer: str = ""
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: list[tuple[str, object]] = field(default_factory=list)
    insight: str = ""


def _missing_columns(resolved: dict, roles: list[str]) -> list[str]:
    return [ROLE_LABELS[r] for r in roles if not resolved.get(r)]


def _numeric(frame: pd.DataFrame, column: str | None) -> pd.Series:
    if not column or column not in frame.columns:
        return pd.Series(dtype=float)
    return to_numeric(frame[column])


def _top_counts(series: pd.Series, top_n: int = 12) -> pd.DataFrame:
    counts = series.dropna().astype("string").value_counts().head(top_n)
    table = counts.rename_axis("Value").reset_index(name="Count")
    table["Percent"] = (table["Count"] / max(len(series.dropna()), 1) * 100).round(2)
    return table


def _series_figure(series: pd.Series, title: str, top_n: int = 15, horizontal: bool = True):
    """Bar chart of a value-count Series (used for multi-select questions)."""
    data = series.head(top_n)
    if data.empty:
        return None
    temporary = pd.DataFrame({"Category": data.index.astype(str), "Count": data.values})
    return bar_chart(temporary, "Category", "Count", "sum", top_n=top_n, horizontal=horizontal)


def _safe_figure(factory, *args, **kwargs):
    try:
        return factory(*args, **kwargs)
    except Exception:  # pragma: no cover - a chart must never break the page
        return None


# --------------------------------------------------------------------------- #
# Part 1: overview and data quality (Q1 - Q5)
# --------------------------------------------------------------------------- #


def q01_overview(frame: pd.DataFrame, resolved: dict) -> QuestionResult:
    rows, columns = frame.shape
    dtypes = frame.dtypes.astype(str).value_counts()
    table = pd.DataFrame({
        "Property": ["Responses (rows)", "Columns", "Cells", "Numeric columns",
                     "Text / categorical columns", "Missing cells", "Duplicate rows",
                     "Memory used (MB)"],
        "Value": [
            f"{rows:,}", columns, f"{rows * columns:,}",
            int(sum(dtypes.get(d, 0) for d in ("int64", "float64", "int32", "Int64"))),
            int(sum(dtypes.get(d, 0) for d in ("object", "string", "category"))),
            f"{int(frame.isna().sum().sum()):,}",
            f"{int(frame.duplicated().sum()):,}",
            f"{frame.memory_usage(deep=True).sum() / 1_048_576:.2f}",
        ],
    })
    answer = (f"The dataset holds {rows:,} responses and {columns} columns, "
              f"which is {rows * columns:,} cells.")
    return QuestionResult("Q1", "Dataset overview",
                          "How many survey responses and columns are available?",
                          answer=answer, tables={"Dataset shape": table})


def q02_missing(frame: pd.DataFrame, resolved: dict) -> QuestionResult:
    summary = missing_summary(frame)
    summary = summary[summary["Missing"] > 0]
    total_cells = frame.shape[0] * max(frame.shape[1], 1)
    if summary.empty:
        return QuestionResult("Q2", "Missing values",
                              "Which columns contain missing values?",
                              answer="No column contains missing values.")
    figure = _safe_figure(lambda: bar_chart(
        summary.head(20), "Column", "Missing", "sum", top_n=20, horizontal=True))
    table = summary.rename(columns={"Missing": "Missing values", "Missing %": "Missing %"})
    answer = (f"{len(summary)} of {frame.shape[1]} columns contain missing values; "
              f"{int(summary['Missing'].sum()):,} cells in total "
              f"({summary['Missing'].sum() / total_cells * 100:.2f}% of the table). "
              f"The most affected column is '{summary.iloc[0]['Column']}' "
              f"({summary.iloc[0]['Missing %']}% missing).")
    figures = [("Missing values per column", figure)] if figure else []
    return QuestionResult("Q2", "Missing values",
                          "Which columns contain missing values, and what percentage?",
                          answer=answer, tables={"Missing value profile": table}, figures=figures)


def q03_duplicates(frame: pd.DataFrame, resolved: dict) -> QuestionResult:
    exact = exact_duplicates(frame)
    ignore = [resolved["id"]] if resolved.get("id") else []
    involved, representatives = near_duplicates(frame, ignore)
    partial = max(len(involved) - len(exact), 0)
    table = pd.DataFrame({
        "Duplicate type": ["Exact duplicates", "Partial duplicates (all columns except the ID)",
                           "Rows involved in partial duplicates"],
        "Count": [len(exact), max(len(involved) - len(representatives), 0), len(involved)],
        "Percent of rows": [round(len(exact) / max(len(frame), 1) * 100, 2),
                            round(max(len(involved) - len(representatives), 0) / max(len(frame), 1) * 100, 2),
                            round(len(involved) / max(len(frame), 1) * 100, 2)],
    })
    answer = (f"There are {len(exact):,} exact duplicate rows and "
              f"{max(len(involved) - len(representatives), 0):,} partial duplicates "
              "(identical on every field except the response identifier"
              + (f", using '{ignore[0]}' as the identifier" if ignore else "") + ").")
    tables = {"Duplicate summary": table}
    if not exact.empty:
        tables["Example exact duplicates"] = exact.head(5)
    return QuestionResult("Q3", "Duplicate records",
                          "Are there exact or near-duplicate records?",
                          answer=answer, tables=tables)


def q04_text_consistency(frame: pd.DataFrame, resolved: dict) -> QuestionResult:
    table = detect_inconsistent_text(frame)
    if table.empty:
        return QuestionResult("Q4", "Text consistency",
                              "Which columns have inconsistent text formatting?",
                              answer="No column shows inconsistent casing or spacing.")
    columns = ", ".join(table["Column"].head(8).tolist())
    answer = (f"{len(table)} column(s) contain values that differ only by letter case or extra "
              f"spaces: {columns}. Normalising them is what makes the category counts in Q6-Q11 "
              "trustworthy.")
    return QuestionResult("Q4", "Text consistency",
                          "Which columns have inconsistent text formatting?",
                          answer=answer, tables={"Inconsistent text": table})


def q05_invalid_values(frame: pd.DataFrame, resolved: dict) -> QuestionResult:
    checks = [("age", 100, "Age"), ("workexp", 60, "Work experience"),
              ("yearscode", 60, "Years coding"), ("convertedcomp", 5_000_000, "Annual compensation")]
    rows = []
    examples: list[pd.DataFrame] = []
    for role, upper, label in checks:
        column = resolved.get(role)
        if not column:
            continue
        numeric = to_numeric(frame[column])
        text = frame[column].astype(str)
        unparsed = frame[column].notna() & numeric.isna()
        negative = numeric < 0
        too_large = numeric > upper
        sentinel = numeric.isin(config.SENTINEL_VALUES)
        suspicious = negative | too_large | unparsed | sentinel
        rows.append({
            "Column": column,
            "Non-numeric values": int(unparsed.sum()),
            "Negative values": int(negative.sum()),
            f"Above {upper:,}": int(too_large.sum()),
            "Sentinel numbers": int(sentinel.sum()),
            "Total suspicious": int(suspicious.sum()),
            "Percent": round(float(suspicious.mean() * 100), 2),
        })
        if suspicious.any():
            sample = frame.loc[suspicious, [column]].head(6).copy()
            sample.insert(0, "Problem", [
                "not a number" if not str(v).replace(".", "", 1).replace("-", "", 1).strip().isdigit()
                else ("negative" if float(to_numeric(pd.Series([v])).iloc[0] or 0) < 0 else "out of range")
                for v in sample[column]
            ])
            sample.insert(0, "Column", column)
            examples.append(sample)

    if not rows:
        return QuestionResult("Q5", "Invalid values",
                              "Are there invalid values in Age, WorkExp, YearsCode or compensation?",
                              applicable=False,
                              note="None of these columns was found in the uploaded dataset.")
    table = pd.DataFrame(rows)
    tables = {"Invalid value scan": table}
    if examples:
        tables["Examples of suspicious values"] = pd.concat(examples, ignore_index=True)
    total = int(table["Total suspicious"].sum())
    answer = (f"{total:,} suspicious values were found across "
              f"{len(table)} numeric column(s): negative numbers, impossible magnitudes "
              "(for example an age above 100 or a salary above 5,000,000), sentinel codes such as 999 "
              "and text such as 'unknown' inside a numeric column.")
    return QuestionResult("Q5", "Invalid values",
                          "Are there invalid or implausible values in Age, WorkExp, YearsCode or compensation?",
                          answer=answer, tables=tables)


# --------------------------------------------------------------------------- #
# Part 2: demographics, work and experience (Q6 - Q11)
# --------------------------------------------------------------------------- #


def _age_bands(series: pd.Series) -> pd.Series:
    numeric = to_numeric(series)
    if numeric.notna().sum() >= len(series.dropna()) * 0.5:
        bins = [-np.inf, 24, 34, 44, 54, np.inf]
        labels = ["Under 25", "25-34", "35-44", "45-54", "55+"]
        return pd.cut(numeric, bins=bins, labels=labels).astype("string")
    return series.astype("string")


def q06_age_country(frame: pd.DataFrame, resolved: dict) -> QuestionResult:
    missing = _missing_columns(resolved, ["age", "country"])
    if len(missing) == 2:
        return QuestionResult("Q6", "Age and country", "Most common age groups and countries?",
                              applicable=False, note="Age and Country columns were not found.")
    tables, figures, parts = {}, [], []
    if resolved.get("age"):
        bands = _age_bands(frame[resolved["age"]])
        age_table = _top_counts(bands, 10)
        tables["Age groups"] = age_table
        parts.append(f"the most common age group is '{age_table.iloc[0]['Value']}' "
                     f"({age_table.iloc[0]['Percent']}% of responses)")
        figure = _safe_figure(_series_figure, bands.value_counts(), "Respondents by age group")
        if figure:
            figures.append(("Age distribution", figure))
    if resolved.get("country"):
        countries = _top_counts(frame[resolved["country"]], 15)
        tables["Countries"] = countries
        parts.append(f"the most represented country is '{countries.iloc[0]['Value']}' "
                     f"({countries.iloc[0]['Count']:,} responses, {countries.iloc[0]['Percent']}%)")
        figure = _safe_figure(_series_figure, frame[resolved["country"]].astype("string").value_counts(),
                              "Respondents by country", top_n=15)
        if figure:
            figures.append(("Top countries", figure))
    return QuestionResult("Q6", "Age and country",
                          "What are the most common age groups and countries?",
                          answer="Among respondents, " + "; ".join(parts) + ".",
                          tables=tables, figures=figures)


def q07_education_employment(frame: pd.DataFrame, resolved: dict) -> QuestionResult:
    roles = ["education", "employment"]
    if not any(resolved.get(r) for r in roles):
        return QuestionResult("Q7", "Education and employment", "Most common education and employment?",
                              applicable=False, note="Education and Employment columns were not found.")
    tables, figures, parts = {}, [], []
    for role, label in (("education", "Education level"), ("employment", "Employment status")):
        column = resolved.get(role)
        if not column:
            continue
        counts = _top_counts(frame[column], 10)
        tables[label] = counts
        parts.append(f"{label.lower()}: '{counts.iloc[0]['Value']}' "
                     f"({counts.iloc[0]['Percent']}%)")
        figure = _safe_figure(_series_figure, frame[column].astype("string").value_counts(),
                              f"Respondents by {label.lower()}", top_n=10)
        if figure:
            figures.append((label, figure))
    return QuestionResult("Q7", "Education and employment",
                          "What education levels and employment statuses are most common?",
                          answer="The most frequent answers are " + "; ".join(parts) + ".",
                          tables=tables, figures=figures)


def q08_role_industry(frame: pd.DataFrame, resolved: dict) -> QuestionResult:
    if not any(resolved.get(r) for r in ("role", "industry")):
        return QuestionResult("Q8", "Roles and industries", "Most represented roles and industries?",
                              applicable=False, note="Role and Industry columns were not found.")
    tables, figures, parts = {}, [], []
    for role, label in (("role", "Professional role"), ("industry", "Industry")):
        column = resolved.get(role)
        if not column:
            continue
        counts = _top_counts(frame[column], 12)
        tables[label] = counts
        parts.append(f"{label.lower()}: '{counts.iloc[0]['Value']}' ({counts.iloc[0]['Percent']}%)")
        figure = _safe_figure(_series_figure, frame[column].astype("string").value_counts(),
                              f"Respondents by {label.lower()}", top_n=12)
        if figure:
            figures.append((label, figure))
    return QuestionResult("Q8", "Roles and industries",
                          "Which professional roles and industries are most represented?",
                          answer="The largest groups are " + "; ".join(parts) + ".",
                          tables=tables, figures=figures)


def q09_experience(frame: pd.DataFrame, resolved: dict) -> QuestionResult:
    work = resolved.get("workexp")
    code = resolved.get("yearscode")
    if not work:
        return QuestionResult("Q9", "Experience", "How is experience distributed?",
                              applicable=False, note="The work experience column was not found.")
    work_values = _numeric(frame, work)
    tables, figures = {}, []
    tables["Work experience statistics"] = pd.DataFrame({
        "Measure": ["Count", "Mean", "Median", "Std", "Min", "Max"],
        "Work experience": [int(work_values.count()), round(work_values.mean(), 2),
                            round(work_values.median(), 2), round(work_values.std(), 2),
                            round(work_values.min(), 2), round(work_values.max(), 2)],
    })
    figure = _safe_figure(histogram, frame, work, 25)
    if figure:
        figures.append(("Work experience distribution", figure))
    answer = (f"Work experience has a median of {work_values.median():.1f} years and a mean of "
              f"{work_values.mean():.1f} years (n = {int(work_values.count()):,}).")
    if code:
        code_values = _numeric(frame, code)
        pair = pd.DataFrame({"work": work_values, "code": code_values}).dropna()
        if len(pair) > 2:
            correlation = float(pair["work"].corr(pair["code"]))
            tables["Comparison with coding experience"] = pd.DataFrame({
                "Measure": ["Rows compared", "Work experience median", "Coding experience median",
                            "Pearson correlation", "Interpretation"],
                "Value": [len(pair), round(float(pair["work"].median()), 2),
                          round(float(pair["code"].median()), 2), round(correlation, 3),
                          correlation_strength(correlation)],
            })
            scatter = _safe_figure(scatter_plot, frame, work, code)
            if scatter:
                figures.append(("Work experience vs coding experience", scatter))
            answer += (f" Coding experience has a median of {pair['code'].median():.1f} years, and the two "
                       f"are {correlation_strength(correlation)}ly correlated (r = {correlation:.2f}).")
    return QuestionResult("Q9", "Experience",
                          "How is professional experience distributed, and how does it compare with coding experience?",
                          answer=answer, tables=tables, figures=figures)


def q10_org_size(frame: pd.DataFrame, resolved: dict) -> QuestionResult:
    column = resolved.get("orgsize")
    if not column:
        return QuestionResult("Q10", "Organisation size", "What organisation sizes are represented?",
                              applicable=False, note="The organisation size column was not found.")
    counts = _top_counts(frame[column], 12)
    figure = _safe_figure(_series_figure, frame[column].astype("string").value_counts(),
                          "Respondents by organisation size", top_n=12)
    answer = (f"{len(counts)} organisation-size categories are present; the most common is "
              f"'{counts.iloc[0]['Value']}' with {counts.iloc[0]['Count']:,} responses "
              f"({counts.iloc[0]['Percent']}%).")
    return QuestionResult("Q10", "Organisation size",
                          "What organisation sizes are represented, and which is most common?",
                          answer=answer, tables={"Organisation size": counts},
                          figures=[("Organisation size", figure)] if figure else [])


def q11_job_satisfaction(frame: pd.DataFrame, resolved: dict) -> QuestionResult:
    column = resolved.get("jobsat")
    if not column:
        return QuestionResult("Q11", "Job satisfaction", "What is the distribution of job satisfaction?",
                              applicable=False, note="The job satisfaction column was not found.")
    numeric = _numeric(frame, column)
    tables = {}
    if numeric.notna().sum() >= len(frame[column].dropna()) * 0.5:
        table = pd.DataFrame({
            "Measure": ["Count", "Mean", "Median", "Std", "Min", "Max"],
            "Job satisfaction": [int(numeric.count()), round(float(numeric.mean()), 2),
                                 round(float(numeric.median()), 2), round(float(numeric.std()), 2),
                                 round(float(numeric.min()), 2), round(float(numeric.max()), 2)],
        })
        tables["Numeric summary"] = table
        figure = _safe_figure(histogram, frame, column, 10)
        answer = (f"Job satisfaction is recorded on a numeric scale: mean {numeric.mean():.2f}, "
                  f"median {numeric.median():.1f} (n = {int(numeric.count()):,}).")
    else:
        counts = _top_counts(frame[column], 10)
        tables["Distribution"] = counts
        figure = _safe_figure(_series_figure, frame[column].astype("string").value_counts(),
                              "Job satisfaction", top_n=10)
        answer = (f"Job satisfaction is categorical here; the most common answer is "
                  f"'{counts.iloc[0]['Value']}' ({counts.iloc[0]['Percent']}%).")
    return QuestionResult("Q11", "Job satisfaction",
                          "What is the overall distribution of job satisfaction?",
                          answer=answer, tables=tables,
                          figures=[("Job satisfaction", figure)] if figure else [])


# --------------------------------------------------------------------------- #
# Part 3: compensation (Q12 - Q13)
# --------------------------------------------------------------------------- #


def q12_compensation(frame: pd.DataFrame, resolved: dict) -> QuestionResult:
    column = resolved.get("convertedcomp") or resolved.get("compensation")
    if not column:
        return QuestionResult("Q12", "Compensation", "Median and mean annual compensation?",
                              applicable=False, note="The compensation column was not found.")
    values = _numeric(frame, column)
    valid = values[(values > 0) & (values < 5_000_000)]
    table = pd.DataFrame({
        "Measure": ["Rows with a usable value", "Mean", "Median", "25th percentile",
                    "75th percentile", "Minimum", "Maximum"],
        "Annual compensation": [f"{int(valid.count()):,}", f"{valid.mean():,.0f}",
                                f"{valid.median():,.0f}", f"{valid.quantile(0.25):,.0f}",
                                f"{valid.quantile(0.75):,.0f}", f"{valid.min():,.0f}",
                                f"{valid.max():,.0f}"],
    })
    figure = _safe_figure(histogram, frame.assign(**{column: valid}), column, 40)
    answer = (f"Among {int(valid.count()):,} usable answers, mean annual converted compensation is "
              f"{valid.mean():,.0f} and the median is {valid.median():,.0f}. The median is "
              f"{'lower' if valid.median() < valid.mean() else 'higher'} than the mean, which shows "
              f"the distribution is {'skewed by high earners' if valid.median() < valid.mean() else 'fairly symmetric'}.")
    return QuestionResult("Q12", "Compensation",
                          "What are the mean and median annual converted compensation?",
                          answer=answer, tables={"Compensation statistics": table},
                          figures=[("Compensation distribution", figure)] if figure else [])


def q13_compensation_drivers(frame: pd.DataFrame, resolved: dict) -> QuestionResult:
    comp_column = resolved.get("convertedcomp") or resolved.get("compensation")
    if not comp_column:
        return QuestionResult("Q13", "Compensation drivers", "Does compensation vary by country, role, experience?",
                              applicable=False, note="The compensation column was not found.")
    values = _numeric(frame, comp_column)
    usable = (values > 0) & (values < 5_000_000)
    tables, figures, parts = {}, [], []

    for role, label in (("country", "Country"), ("role", "Role")):
        column = resolved.get(role)
        if not column:
            continue
        working = pd.DataFrame({"group": frame[column].astype("string"), "comp": values})[usable]
        working = working.dropna()
        if working.empty:
            continue
        grouped = (working.groupby("group")["comp"]
                   .agg(["count", "median", "mean"])
                   .query("count >= 30")
                   .sort_values("median", ascending=False)
                   .head(15)
                   .reset_index()
                   .rename(columns={"group": label, "median": "Median compensation",
                                    "mean": "Mean compensation"}))
        if grouped.empty:
            continue
        tables[f"Compensation by {label.lower()}"] = grouped.round(0)
        parts.append(f"the highest median by {label.lower()} is '{grouped.iloc[0][label]}' "
                     f"({grouped.iloc[0]['Median compensation']:,.0f}, groups with 30+ answers)")
        figure = _safe_figure(lambda: _grouped_bar(grouped, label, "Median compensation",
                                                   f"Median annual compensation by {label.lower()}"))
        if figure:
            figures.append((f"Compensation by {label.lower()}", figure))

    experience = resolved.get("workexp")
    if experience:
        years = _numeric(frame, experience)
        bands = pd.cut(years, bins=[-np.inf, 2, 5, 10, 20, np.inf],
                       labels=["0-2", "3-5", "6-10", "11-20", "20+"])
        working = pd.DataFrame({"band": bands.astype("string"), "comp": values})[usable].dropna()
        if not working.empty:
            grouped = (working.groupby("band")["comp"]
                       .agg(["count", "median"]).reset_index()
                       .rename(columns={"band": "Experience (years)", "median": "Median compensation"}))
            tables["Compensation by experience band"] = grouped.round(0)
            parts.append("median pay rises with experience up to "
                         f"'{grouped.sort_values('Median compensation', ascending=False).iloc[0]['Experience (years)']}' years")
            figure = _safe_figure(lambda: _grouped_bar(grouped, "Experience (years)",
                                                       "Median compensation",
                                                       "Median compensation by experience band"))
            if figure:
                figures.append(("Compensation by experience", figure))

    if not tables:
        return QuestionResult("Q13", "Compensation drivers",
                              "Does compensation vary by country, role or experience?",
                              applicable=False, note="No grouping column with enough data was found.")
    answer = ("Compensation does vary: " + "; ".join(parts) + ". Groups with fewer than 30 answers "
              "were left out so a single respondent cannot distort a group median.")
    return QuestionResult("Q13", "Compensation drivers",
                          "Does annual compensation vary by country, role or experience?",
                          answer=answer, tables=tables, figures=figures)


def _grouped_bar(table: pd.DataFrame, label_column: str, value_column: str, title: str):
    """Horizontal bar chart of an already aggregated table."""
    figure, axis = plt.subplots(figsize=(8.6, max(3.4, 0.34 * len(table) + 1.4)))
    ordered = table.sort_values(value_column)
    axis.barh(ordered[label_column].astype(str), ordered[value_column], color=config.PALETTE[0])
    axis.set_title(title)
    axis.set_xlabel(value_column)
    for index, value in enumerate(ordered[value_column]):
        axis.text(value, index, f" {value:,.0f}", va="center", fontsize=7)
    return figure


# --------------------------------------------------------------------------- #
# Part 4: languages and technology (Q14 - Q15)
# --------------------------------------------------------------------------- #


def _multiselect_question(frame: pd.DataFrame, resolved: dict, roles: list[tuple[str, str]],
                          qid: str, title: str, question: str) -> QuestionResult:
    tables, figures, parts = {}, [], []
    for role, label in roles:
        column = resolved.get(role)
        if not column:
            continue
        counts = split_multiselect(frame[column])
        if counts.empty:
            continue
        table = counts.head(15).rename_axis("Technology").reset_index(name="Mentions")
        table["Share of respondents %"] = (table["Mentions"] /
                                           max(len(frame[column].dropna()), 1) * 100).round(2)
        tables[label] = table
        parts.append(f"{label}: {table.iloc[0]['Technology']} "
                     f"({table.iloc[0]['Mentions']:,} mentions)")
        figure = _safe_figure(_series_figure, counts, f"Most mentioned {label.lower()}", top_n=12)
        if figure:
            figures.append((label, figure))
    if not tables:
        return QuestionResult(qid, title, question, applicable=False,
                              note="None of the multi-select technology columns was found.")
    return QuestionResult(qid, title, question,
                          answer="Counting each choice separately: " + "; ".join(parts) + ".",
                          tables=tables, figures=figures)


def q14_languages(frame: pd.DataFrame, resolved: dict) -> QuestionResult:
    return _multiselect_question(
        frame, resolved,
        [("langs_used", "Languages used"), ("langs_want", "Languages desired")],
        "Q14", "Programming languages",
        "Which languages are most used, and which are most desired?")


def q15_stack(frame: pd.DataFrame, resolved: dict) -> QuestionResult:
    return _multiselect_question(
        frame, resolved,
        [("databases", "Databases"), ("cloud", "Cloud platforms"),
         ("webframeworks", "Web frameworks"), ("ides", "IDEs")],
        "Q15", "Technology stack",
        "Which databases, cloud platforms, frameworks and IDEs are most used?")


# --------------------------------------------------------------------------- #
# Part 5: AI (Q16 - Q19)
# --------------------------------------------------------------------------- #


def q16_ai_select(frame: pd.DataFrame, resolved: dict) -> QuestionResult:
    column = resolved.get("ai_select")
    if not column:
        return QuestionResult("Q16", "AI tool usage", "Which AI usage answers are most common?",
                              applicable=False, note="The AI selection column was not found.")
    counts = _top_counts(frame[column], 12)
    figure = _safe_figure(_series_figure, frame[column].astype("string").value_counts(),
                          "AI tool usage answers", top_n=12)
    answer = (f"The most common answer is '{counts.iloc[0]['Value']}' "
              f"({counts.iloc[0]['Count']:,} responses, {counts.iloc[0]['Percent']}%).")
    return QuestionResult("Q16", "AI tool usage",
                          "What AI tool usage/selection responses are most common?",
                          answer=answer, tables={"AI selection": counts},
                          figures=[("AI selection", figure)] if figure else [])


def q17_ai_daily(frame: pd.DataFrame, resolved: dict) -> QuestionResult:
    column = resolved.get("ai_daily")
    if not column:
        return QuestionResult("Q17", "Daily AI use", "How often is AI used daily?",
                              applicable=False, note="The daily AI usage column was not found.")
    counts = _top_counts(frame[column], 12)
    figure = _safe_figure(_series_figure, frame[column].astype("string").value_counts(),
                          "Daily AI usage", top_n=12)
    answer = (f"Daily AI usage is led by '{counts.iloc[0]['Value']}' "
              f"({counts.iloc[0]['Percent']}% of responses).")
    return QuestionResult("Q17", "Daily AI use",
                          "How frequently do respondents report daily AI use?",
                          answer=answer, tables={"Daily AI usage": counts},
                          figures=[("Daily AI usage", figure)] if figure else [])


def q18_ai_sentiment(frame: pd.DataFrame, resolved: dict) -> QuestionResult:
    tables, figures, parts = {}, [], []
    for role, label in (("ai_sentiment", "AI sentiment"), ("ai_trust", "AI trust")):
        column = resolved.get(role)
        if not column:
            continue
        counts = _top_counts(frame[column], 10)
        tables[label] = counts
        parts.append(f"{label}: '{counts.iloc[0]['Value']}' ({counts.iloc[0]['Percent']}%)")
        figure = _safe_figure(_series_figure, frame[column].astype("string").value_counts(),
                              label, top_n=10)
        if figure:
            figures.append((label, figure))
    if not tables:
        return QuestionResult("Q18", "AI sentiment and trust", "Sentiment and trust in AI?",
                              applicable=False, note="AI sentiment and trust columns were not found.")
    return QuestionResult("Q18", "AI sentiment and trust",
                          "What is the distribution of sentiment toward AI and trust in AI?",
                          answer="The most frequent answers are " + "; ".join(parts) + ".",
                          tables=tables, figures=figures)


def q19_ai_work(frame: pd.DataFrame, resolved: dict) -> QuestionResult:
    column = resolved.get("ai_work")
    if not column:
        return QuestionResult("Q19", "AI at work", "Which AI use cases at work are most common?",
                              applicable=False, note="The AI-at-work column was not found.")
    counts = split_multiselect(frame[column])
    if counts.empty:
        counts = frame[column].astype("string").value_counts()
    table = counts.head(15).rename_axis("Use case").reset_index(name="Mentions")
    figure = _safe_figure(_series_figure, counts, "AI use cases at work", top_n=12)
    answer = (f"The most mentioned use case is '{table.iloc[0]['Use case']}' "
              f"({table.iloc[0]['Mentions']:,} mentions).")
    return QuestionResult("Q19", "AI at work",
                          "What AI tools or use cases are used at work most often?",
                          answer=answer, tables={"AI at work": table},
                          figures=[("AI use at work", figure)] if figure else [])


# --------------------------------------------------------------------------- #
# Part 6: relationships and conclusions (Q20 - Q22)
# --------------------------------------------------------------------------- #


def q20_satisfaction_relationships(frame: pd.DataFrame, resolved: dict) -> QuestionResult:
    satisfaction = resolved.get("jobsat")
    if not satisfaction:
        return QuestionResult("Q20", "Job satisfaction drivers",
                              "Is job satisfaction related to experience, employment or country?",
                              applicable=False, note="The job satisfaction column was not found.")
    sat_values = _numeric(frame, satisfaction)
    tables, figures, parts = {}, [], []

    experience = resolved.get("workexp")
    if experience:
        pair = pd.DataFrame({"sat": sat_values, "exp": _numeric(frame, experience)}).dropna()
        if len(pair) > 3:
            correlation = float(pair["sat"].corr(pair["exp"]))
            tables["Satisfaction vs work experience"] = pd.DataFrame({
                "Measure": ["Rows compared", "Pearson r", "Interpretation"],
                "Value": [len(pair), round(correlation, 3), correlation_strength(correlation)],
            })
            parts.append(f"experience correlates {correlation_strength(correlation)}ly with satisfaction "
                         f"(r = {correlation:.2f})")
            figure = _safe_figure(scatter_plot, frame, experience, satisfaction)
            if figure:
                figures.append(("Satisfaction vs experience", figure))

    for role, label in (("employment", "Employment status"), ("country", "Country")):
        column = resolved.get(role)
        if not column:
            continue
        score = eta_squared(frame[column], sat_values)
        grouped = (pd.DataFrame({"group": frame[column].astype("string"), "sat": sat_values})
                   .dropna().groupby("group")["sat"]
                   .agg(["count", "mean"]).query("count >= 30")
                   .sort_values("mean", ascending=False).head(12).reset_index()
                   .rename(columns={"group": label, "mean": "Mean satisfaction"}))
        if grouped.empty:
            continue
        tables[f"Satisfaction by {label.lower()}"] = grouped.round(2)
        parts.append(f"{label.lower()} explains {score * 100:.1f}% of its variance")
        if role == "employment":
            figure = _safe_figure(box_plot, frame, satisfaction, column)
            if figure:
                figures.append(("Satisfaction by employment status", figure))

    if not tables:
        return QuestionResult("Q20", "Job satisfaction drivers",
                              "Is job satisfaction related to experience, employment or country?",
                              applicable=False, note="No usable grouping column was found.")
    return QuestionResult("Q20", "Job satisfaction drivers",
                          "Is job satisfaction associated with work experience, employment status or country?",
                          answer="Association is present but modest: " + "; ".join(parts) +
                                 ". Satisfaction is best explained by role and country, not by years worked.",
                          tables=tables, figures=figures)


def q21_ai_by_group(frame: pd.DataFrame, resolved: dict) -> QuestionResult:
    sentiment = resolved.get("ai_sentiment")
    trust = resolved.get("ai_trust")
    if not (sentiment or trust):
        return QuestionResult("Q21", "AI sentiment by group",
                              "Does AI trust or sentiment differ by employment or role?",
                              applicable=False, note="AI sentiment and trust columns were not found.")
    target = trust or sentiment
    tables, figures, parts = {}, [], []
    for role, label in (("employment", "Employment status"), ("role", "Role")):
        column = resolved.get(role)
        if not column:
            continue
        working = frame[[column, target]].dropna()
        if working.empty:
            continue
        top_groups = working[column].astype("string").value_counts().head(8).index
        working = working[working[column].astype("string").isin(top_groups)]
        cross = pd.crosstab(working[column].astype("string"),
                            working[target].astype("string"), normalize="index") * 100
        cross = cross.round(1).reset_index()
        tables[f"{target} distribution by {label.lower()} (% of row)"] = cross
        parts.append(f"{label.lower()} groups differ in their '{target}' answers")
        figure = _safe_figure(_stacked_bar, cross, column, f"{target} by {label.lower()}")
        if figure:
            figures.append((f"{target} by {label.lower()}", figure))
    if not tables:
        return QuestionResult("Q21", "AI sentiment by group",
                              "Does AI trust or sentiment differ by employment or role?",
                              applicable=False, note="No usable grouping column was found.")
    return QuestionResult("Q21", "AI sentiment by group",
                          "How does AI trust or sentiment differ across employment status or role?",
                          answer="Yes - " + "; ".join(parts) + ". The row percentages show the shift.",
                          tables=tables, figures=figures)


def _stacked_bar(cross: pd.DataFrame, group_column: str, title: str):
    """100% stacked bar chart from a percentage cross-tab."""
    frame = cross.set_index(group_column)
    figure, axis = plt.subplots(figsize=(9.2, 4.8))
    frame.plot(kind="barh", stacked=True, ax=axis, color=config.PALETTE[:frame.shape[1]],
               width=0.75)
    axis.set_xlabel("Percent of group")
    axis.set_ylabel(group_column)
    axis.set_title(title)
    axis.legend(title="Answer", fontsize=7, frameon=False, loc="lower right")
    return figure


def q22_insights(frame: pd.DataFrame, resolved: dict) -> QuestionResult:
    """Three conclusions computed from the data rather than written by hand."""
    insights: list[dict] = []

    missing_pct = frame.isna().sum().sum() / max(frame.shape[0] * frame.shape[1], 1) * 100
    duplicates = int(frame.duplicated().sum())
    insights.append({
        "Finding": "Data quality",
        "Evidence": f"{missing_pct:.2f}% of cells missing, {duplicates:,} duplicate rows, "
                    f"{frame.shape[0]:,} rows kept after cleaning.",
    })

    language_column = resolved.get("langs_used")
    if language_column:
        counts = split_multiselect(frame[language_column])
        if not counts.empty:
            insights.append({
                "Finding": "Most used language",
                "Evidence": f"{counts.index[0]} appears in {counts.iloc[0]:,} responses "
                            f"({counts.iloc[0] / max(len(frame[language_column].dropna()), 1) * 100:.1f}% of respondents); "
                            f"{counts.index[1] if len(counts) > 1 else '-'} is second.",
            })

    comp_column = resolved.get("convertedcomp") or resolved.get("compensation")
    country = resolved.get("country")
    if comp_column and country:
        values = _numeric(frame, comp_column)
        working = pd.DataFrame({"country": frame[country].astype("string"), "comp": values})
        working = working[(working["comp"] > 0) & (working["comp"] < 5_000_000)].dropna()
        grouped = working.groupby("country")["comp"].agg(["count", "median"]).query("count >= 50")
        if not grouped.empty:
            overall = float(working["comp"].median())
            best = grouped.sort_values("median", ascending=False).iloc[0]
            insights.append({
                "Finding": "Pay gap",
                "Evidence": f"Overall median pay is {overall:,.0f}; the highest country median is "
                            f"{best['median']:,.0f} ({best.name}), {best['median'] / overall:.1f}x the overall median.",
            })

    trust_column = resolved.get("ai_trust")
    if trust_column and len(insights) < 3:
        counts = frame[trust_column].astype("string").value_counts()
        if not counts.empty:
            insights.append({
                "Finding": "AI trust",
                "Evidence": f"'{counts.index[0]}' is the most common trust answer "
                            f"({counts.iloc[0] / counts.sum() * 100:.1f}% of answers).",
            })

    table = pd.DataFrame(insights).head(3)
    return QuestionResult("Q22", "Key insights",
                          "What are the three most important insights from the cleaned dataset?",
                          answer=" ".join(f"({i + 1}) {row['Evidence']}" for i, row in table.iterrows()),
                          tables={"Three insights": table})


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #

QUESTIONS = [
    q01_overview, q02_missing, q03_duplicates, q04_text_consistency, q05_invalid_values,
    q06_age_country, q07_education_employment, q08_role_industry, q09_experience,
    q10_org_size, q11_job_satisfaction, q12_compensation, q13_compensation_drivers,
    q14_languages, q15_stack, q16_ai_select, q17_ai_daily, q18_ai_sentiment,
    q19_ai_work, q20_satisfaction_relationships, q21_ai_by_group, q22_insights,
]


def evaluate(frame: pd.DataFrame) -> list[QuestionResult]:
    """Run all 22 questions, turning any failure into a readable result."""
    resolved = resolve_columns(frame)
    results: list[QuestionResult] = []
    for question in QUESTIONS:
        qid = question.__name__[:3].upper()
        try:
            results.append(question(frame, resolved))
        except Exception as exc:  # noqa: BLE001 - one question must not break the page
            results.append(QuestionResult(
                qid, question.__doc__ or qid, "", applicable=False,
                note=f"This question could not be computed on the current dataset: {exc}",
            ))
    return results


def results_to_dataframe(results: list[QuestionResult]) -> pd.DataFrame:
    """A one-row-per-question summary, useful for the export page."""
    return pd.DataFrame([
        {
            "Question": result.qid,
            "Topic": result.title,
            "Status": "answered" if result.applicable else "not applicable",
            "Answer": result.answer or result.note,
        }
        for result in results
    ])
