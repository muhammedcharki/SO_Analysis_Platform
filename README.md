# SO Analysis Platform

A Streamlit platform for taking a tabular dataset through the whole analysis pipeline: load,
inspect, clean, explore, visualise, preprocess and export. One section of the app is built for
the Stack Overflow Developer Survey and answers 22 questions about it.

The generic sections are not tied to a particular dataset. Column names, types and categories
are read from the uploaded file at run time, so the same code works on any CSV or Excel file.
Inside the app the sidebar header reads *Automated Data Analysis & Visualization Platform*.

## Requirements

* Python 3.10 or newer
* The packages in `requirements.txt` (Streamlit, pandas, numpy, matplotlib, seaborn,
  scikit-learn, openpyxl, xlsxwriter, reportlab)

## Run it locally

```bash
git clone https://github.com/muhammedcharki/SO_Analysis_Platform.git
cd SO_Analysis_Platform

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Streamlit opens `http://localhost:8501` in the browser.

Then either upload a `.csv`, `.xlsx` or `.xls` file in the sidebar (for Excel files you can pick
the sheet), or press **Load the bundled Stack Overflow workbook** to work on the sample dataset
in `data/so_survey.xlsx`.

## What the app does

| Page | What it does |
| --- | --- |
| Dashboard | Dimensions, detected column types, missing values, duplicate rows, an automatic 0-100 quality score with ten named checks, and headline charts picked from the detected types. |
| Data Explorer | Column names, dtypes, detected types, non-null and unique counts, head/tail preview, numeric and categorical lists, per-column inspection, descriptive statistics. |
| Data Cleaning | Missing-value report and per-column filling (mean, median, mode, constant, drop rows, drop column), exact and partial duplicates, fuzzy similarity search, type conversion, IQR outlier detection with keep/remove/cap/mark, text normalisation and placeholder values. Every change is logged. |
| Exploratory Data Analysis | Mean, median, mode, standard deviation, min and max, frequency distributions, group-by with aggregation, correlation matrices (Pearson, Spearman, Kendall) and two-column relationship analysis that adapts to the column types. |
| Visualization | Histogram, bar, pie, box, scatter, line and correlation heatmap from user-selected columns, with validation that warns or refuses when the selection does not suit the chart. |
| Data Preprocessing | `SimpleImputer` imputation, label encoding, one-hot encoding with a category guard, `StandardScaler` and `MinMaxScaler` on numeric columns, applied to a separate copy of the data. |
| Export & Download | Cleaned CSV, multi-sheet Excel workbook, PDF analysis report, Markdown report, report tables as CSV, every chart as PNG, and a single ZIP with all of it. |
| SO Survey Q1-Q22 | The dataset-specific page. Answers the 22 questions of the project workbook, and reports which questions cannot be answered instead of failing when the dataset does not have the expected columns. |

## Screenshots

Landing page, with the upload box, the eight sections and the requirements the app covers:

![Landing page](screenshots/01_landing.png)

Dashboard on the bundled Stack Overflow workbook: shape, detected column types, missing values,
the automatic quality report and the headline charts:

![Dashboard](screenshots/02_dashboard.png)

The rest of the pages are in [`screenshots/`](screenshots): data explorer, data cleaning, EDA,
visualization, preprocessing and export.

## Code layout

```
SO_Analysis_Platform/
├── app.py                      # entry point: page config, sidebar, routing
├── requirements.txt
├── README.md
├── data/
│   └── so_survey.xlsx          # sample dataset used by the survey page
├── analysis/
│   ├── SO_Survey_Analysis.ipynb        # the 22-question analysis, run end to end
│   └── SO_Survey_Analysis_Report.pdf   # the written report of that analysis
├── Project_Documentation.pdf   # design and usage documentation
├── modules/                    # logic, no Streamlit layout code
│   ├── config.py               # constants, limits, page names
│   ├── data_loader.py          # file reading, semantic type detection, column profiling
│   ├── data_cleaning.py        # missing values, duplicates, type conversion, outliers, text
│   ├── data_analysis.py        # descriptive statistics, frequencies, group-by, correlation
│   ├── visualization.py        # chart builders and the checks that guard them
│   ├── preprocessing.py        # imputation, encoding, scaling
│   ├── quality.py              # automatic quality report and score
│   ├── reports.py              # PDF, Markdown and CSV reports
│   ├── so_analysis.py          # Q1-Q22, the only module that knows column names
│   └── ui.py                   # shared widgets, filter panel, error boundary
├── views/                      # one module per page, each exposing render()
│   ├── dashboard.py
│   ├── explorer.py
│   ├── cleaning.py
│   ├── eda.py
│   ├── viz.py
│   ├── preprocessing_view.py
│   ├── export.py
│   └── so_view.py
└── screenshots/                # screenshots of each page while the app was running
```

`modules/` holds the logic and `views/` holds the presentation: a page module builds its widgets
and calls into the module that does the work, so the analysis code can be read and tested
without Streamlit.

## The sample dataset

`data/so_survey.xlsx` is the workbook the survey page was built against. Its **Student Dataset**
sheet has 10,080 rows and 24 columns and carries deliberately injected problems (missing values,
duplicate rows, casing noise, invalid entries); a **Preprocessing Notes** sheet records what was
injected. `analysis/SO_Survey_Analysis.ipynb` walks through the 22 questions on that data, and
`analysis/SO_Survey_Analysis_Report.pdf` is the written version of the same analysis.

## Known limitations

* The fuzzy duplicate search compares the first 1,500 rows to stay responsive on large files.
* Charts are rendered to PNG from the current selection; they are not zoomable.
* The relationship analysis reports association (correlation, eta squared), not causation.
* Building the PDF report with many charts on a 100k-row dataset takes a few seconds.
