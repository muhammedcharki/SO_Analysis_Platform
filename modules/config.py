"""
config.py
=========
Shared constants for the Automated Data Analysis & Visualization Platform.

Everything that is a *setting* rather than a computation lives here, so the
rest of the code reads like the analysis it performs.
"""

from __future__ import annotations

APP_TITLE = "Automated Data Analysis & Visualization Platform"
APP_ICON = ":bar_chart:"
APP_VERSION = "1.0.0"

# Pages of the application (Functional Requirement 6).
# The last entry is dataset-specific and is kept apart from the generic sections.
PAGES: list[tuple[str, str, str]] = [
    ("dashboard", "Dashboard", ":material/dashboard:"),
    ("explorer", "Data Explorer", ":material/table_view:"),
    ("cleaning", "Data Cleaning", ":material/cleaning_services:"),
    ("eda", "Exploratory Data Analysis", ":material/query_stats:"),
    ("visualization", "Visualization", ":material/insights:"),
    ("preprocessing", "Data Preprocessing", ":material/tune:"),
    ("export", "Export & Download", ":material/download:"),
    ("so_analysis", "SO Survey Q1-Q22 (dataset-specific)", ":material/quiz:"),
]

GENERIC_PAGES = [p for p in PAGES if p[0] != "so_analysis"]
DATASET_SPECIFIC_PAGES = [p for p in PAGES if p[0] == "so_analysis"]

# Rendering limits: they keep the app responsive on large files (100k+ rows)
# without changing any result the user reads.
MAX_PREVIEW_ROWS = 200
MAX_TABLE_ROWS = 1000
MAX_CATEGORIES = 40          # categories shown in a bar / pie chart
MAX_HEATMAP_COLUMNS = 20
SCATTER_SAMPLE = 5000        # points drawn in a scatter plot
MAX_ONEHOT_CATEGORIES = 30   # per column, to stop a 10k-column explosion

# Thresholds used by the automatic type detection and quality checks.
NUMERIC_PARSE_THRESHOLD = 0.95
DATETIME_PARSE_THRESHOLD = 0.90
HIGH_MISSING_PCT = 40.0
HIGH_CARDINALITY_RATIO = 0.90
NEAR_DUPLICATE_RATIO = 0.90

UNKNOWN_MARKERS = {
    "unknown", "n/a", "na", "not specified", "none", "null", "nil", "?",
    "-", "--", "not applicable", "missing", "undefined", "nan",
}

SENTINEL_VALUES = {999, 9999, 99999, 999999, 9999999, 99999999, 999999999,
                   888888888, 9999999999, -1, -9, -99}

PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
           "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD"]

CHART_TYPES = [
    "Histogram",
    "Bar chart",
    "Pie chart",
    "Box plot",
    "Scatter plot",
    "Line chart",
    "Correlation heatmap",
]

AGGREGATIONS = ["count", "mean", "median", "sum", "min", "max", "std", "nunique"]

MISSING_STRATEGIES = ["mean", "median", "mode", "constant", "drop rows", "drop column"]
