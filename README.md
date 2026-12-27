# TalentGuard AI — Employee Attrition & Workforce Retention Predictor

[![Live Website](https://img.shields.io/badge/Live%20Website-GitHub%20Pages-2563eb?style=for-the-badge&logo=github)](https://rdx011008.github.io/employee-attrition-retention-predictor/)
[![Open In Colab](https://img.shields.io/badge/Open%20In%20Colab-Gradio%20%2B%20Notebook-f9ab00?style=for-the-badge&logo=googlecolab)](https://colab.research.google.com/github/RDX011008/employee-attrition-retention-predictor/blob/main/notebooks/Employee_Attrition_Classification_Regression.ipynb)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Source%20Code-0f172a?style=for-the-badge&logo=github)](https://github.com/RDX011008/employee-attrition-retention-predictor)

**TalentGuard AI** is a full-stack machine learning application for predicting employee attrition, benchmarking **13 classification and regression models**, exploring interactive **EDA storytelling visuals**, ranking the **Top 10 highest-risk employees**, and simulating live retention improvements per individual. Built strictly around the **35-attribute IBM HR Analytics Employee Attrition & Performance schema**, it focuses on why IT teams lose talent within their first **1 to 2 years**:

1. **Workplace Policies, Environment & Commute Friction** — `DistanceFromHome`, `OverTime`, `EnvironmentSatisfaction`, `WorkLifeBalance`, `JobSatisfaction`, `BusinessTravel`
2. **Compensation Alignment vs. Skills, Education & Peers** — `MonthlyIncome`, `JobLevel`, `Education`, `PercentSalaryHike`, `StockOptionLevel`, `YearsAtCompany`

---

## Important Project Links

| Resource | Purpose | Direct Link |
|---|---|---|
| **Always-On Website (GitHub Pages)** | Instant client-side web app (zero setup, runs in browser up to 1M+ rows) | [https://rdx011008.github.io/employee-attrition-retention-predictor/](https://rdx011008.github.io/employee-attrition-retention-predictor/) |
| **Google Colab Notebook** | One-cell Gradio `share=True` launcher + synced Python workbench | [Open in Google Colab](https://colab.research.google.com/github/RDX011008/employee-attrition-retention-predictor/blob/main/notebooks/Employee_Attrition_Classification_Regression.ipynb) |
| **GitHub Repository** | Full codebase, pre-trained models, scripts, datasets & static bundle | [RDX011008/employee-attrition-retention-predictor](https://github.com/RDX011008/employee-attrition-retention-predictor) |
| **Gradio Web App (`gradio_app.py`)** | Native Gradio dashboard built for lag-free Colab (`share=True`) & local use | [gradio_app.py](https://github.com/RDX011008/employee-attrition-retention-predictor/blob/main/gradio_app.py) |
| **FastAPI Web App (`app.py`)** | Local Python API backend + static frontend server | [app.py](https://github.com/RDX011008/employee-attrition-retention-predictor/blob/main/app.py) |
| **Baseline Dataset (1,470 rows)** | Canonical IBM HR CSV (`1,470 × 35`) | [employee_attrition.csv](https://github.com/RDX011008/employee-attrition-retention-predictor/raw/main/data/employee_attrition.csv) |
| **Sample Labeled Excel (450 rows)** | Quick retraining test workbook (`100` Yes / `350` No) | [sample_employees.xlsx](https://github.com/RDX011008/employee-attrition-retention-predictor/raw/main/data/sample_employees.xlsx) |
| **Sample Unlabeled Excel (60 rows)** | Pure prediction mode workbook (no `Attrition` column) | [sample_employees_unlabeled.xlsx](https://github.com/RDX011008/employee-attrition-retention-predictor/raw/main/data/sample_employees_unlabeled.xlsx) |
| **Extended 5,000-Row Excel** | Realistic 5,000-employee synthetic Excel dataset | [extended_employees_5000.xlsx](https://github.com/RDX011008/employee-attrition-retention-predictor/raw/main/data/extended_employees_5000.xlsx) |

---

## System Architecture: Four Ways to Run

TalentGuard runs identically across four synced frontends backed by the same 35-attribute schema, ordinal mappings, EDA aggregations, and explainable reason engine:

### 1. Always-On Static Website (GitHub Pages — `docs/`)
- Hosted cleanly from [docs/](https://github.com/RDX011008/employee-attrition-retention-predictor/tree/main/docs) with zero server activation required.
- Built via `scripts/build_github_pages.py`, which serializes baseline pipelines (`best_model.joblib`, `calibrated_lr.joblib`), benchmarks, and baseline rows into `docs/static_data/baseline.json` and copies frontend assets.
- Uses a background **Web Worker** (`static/ml_worker.js` via `static/client_engine.js`) with `65,536`-row columnar `TypedArray` chunks, streaming `file.stream()` CSV parsing, stratified holdout training, and a **Top-100 min-heap** so datasets up to **1,000,000+ rows** run smoothly right inside the browser without UI freezes.

### 2. Full-Stack FastAPI Web Application (`app.py` + `static/`)
- Serves the responsive landing page (**Navbar**, **Hero**, **Features**, **How It Works**, **Footer**) + two-tab interactive workspace over HTTP at `http://127.0.0.1:8000/`.
- **API Endpoints**:
  - `GET /` — Serves `static/index.html` with relative proxy-safe asset/API paths.
  - `GET /api/overview` — Returns active dataset metadata, Schema Health/Data Info, EDA aggregations, 13-model metrics, benchmarks, and ordinal label maps.
  - `POST /api/upload-excel` — Accepts `.xlsx`, `.xls`, or `.csv` uploads, dynamically retrains all 13 models when `Attrition` (`Yes`/`No`) is present (or scores unlabeled rows using predicted `>=50%` risk), recomputes EDA/Data Info/Benchmarks, and returns Top 100 highest-risk profiles in `50,000`-row chunks.
  - `POST /api/analyze-sample-excel` & `POST /api/reset-baseline` — One-click test on `data/sample_employees.xlsx` or restore the 1,470-row baseline.
  - `GET /api/dataframe` — Vectorized search (`search`) and attrition filtering (`All`/`Yes`/`No`) paginated across any dataset size.
  - `POST /api/predict` — Real-time prediction (`0.55 * Winning Model + 0.45 * Balanced Logistic Regression`) + peer median gaps + plain-English drivers for Tab 2.
  - `GET /api/sample-excel` & `GET /api/extended-5000-excel` — Direct Excel downloads.

### 3. Smooth Gradio Web Dashboard (`gradio_app.py`)
- Built with native Gradio (`gr.Blocks`) and forced high-contrast **Light Theme CSS** + DOM dark-class stripping so dark browser/Colab environments never hide table text or card labels.
- Features all landing info, 4 KPI cards, **Top 3 Priority Podium + Top 10 Risk Meter table** with `"Analyze Selected Employee in Tab 2 ->"` tab switching, **Schema Health + Searchable Paginated `gr.Dataframe`**, **3 Interactive Plotly EDA Tabs + Storytelling**, **13-Model Champion Arena + Category Filter (`All 13` / `Classification` / `Regression`) + Scorecard**, and an instant `<35ms` **Tab 2 Simulator** rendered with an inline **SVG semicircular gauge** inside `gr.HTML` (`gr.on(..., trigger_mode="always_last")`).
- Maintains `_LAST_ACTIVE_STATE` + `get_latest_active_state()` so uploaded spreadsheets propagate across browser tabs and downstream Colab notebook cells.

### 4. Google Colab Notebook (`notebooks/Employee_Attrition_Classification_Regression.ipynb`)
- **Cell 1 (Non-Blocking Gradio Launcher with `share=True`)**: Installs dependencies, clones/pulls the latest repository into `/content/employee-attrition-retention-predictor`, and launches `gradio_app.py` with `prevent_thread_lock=True` and `share=True` (giving both an inline UI and a public `*.gradio.live` link without blocking downstream cells).
- **Sections 2–6 (Gradio-Synced Python Workbench)**: Default `DATASET_MODE = "auto"` reads directly from `get_latest_active_state()` so whatever file you upload inside Cell 1's Gradio UI automatically drives every notebook cell below it (`Schema Health`, **interactive cursor-hover Plotly EDA + Takeaways**, **13-Model Champion Arena & ROC Charts**, **Top 3 Podium + Top 10 Table**, and a lag-free `ipywidgets` **Tab 2 Simulator** using `widgets.HTML()` + inline SVG gauge).

#### One-Cell Quick Launch in Any Blank Google Colab Tab
```python
!pip install -q "gradio>=5.0.0" "plotly>=5.24.0" "xgboost>=2.1.0" "openpyxl>=3.1.2" "pandas>=2.2.0" "numpy>=1.26.0" "scikit-learn>=1.5.0" "joblib>=1.4.0" "ipywidgets>=8.1.0"

import inspect, os, subprocess, sys
from pathlib import Path

REPO_URL = "https://github.com/RDX011008/employee-attrition-retention-predictor.git"
COLAB_DIR = Path("/content/employee-attrition-retention-predictor")

cwd = Path.cwd().resolve()
if (cwd / "gradio_app.py").exists() and (cwd / "src" / "train_models.py").exists():
    PROJECT_ROOT = cwd
else:
    if not COLAB_DIR.exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(COLAB_DIR)], check=True)
    else:
        subprocess.run(["git", "-C", str(COLAB_DIR), "pull", "--ff-only"], check=False)
    PROJECT_ROOT = COLAB_DIR

os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gradio_app import build_gradio_app

demo, launch_kwargs = build_gradio_app()
if "prevent_thread_lock" in inspect.signature(demo.launch).parameters:
    launch_kwargs["prevent_thread_lock"] = True
demo.queue().launch(share=True, debug=False, **launch_kwargs)
```

---

## Dashboard Features & Dataset Schema

### Tab 1: Upload, Top 10 High-Risk Employees, Data & EDA
- **Dynamic Retraining & Dual Scoring Modes**:
  - **Labeled Sheet (`Attrition` Yes/No present)**: Retrains all 13 models on an 80/20 stratified holdout (using a `3,500`-row stratified benchmark slice when `rows > 3,500` so `RBF-SVC` and `KNN` stay fast even at 1M+ rows), updates all KPIs, Data Info, EDA charts, benchmarks, and Top 10 predictions strictly from your file.
  - **Unlabeled Sheet (`Attrition` missing)**: Automatically fills missing schema columns cleanly, predicts attrition probability across every row in bounded chunks, updates EDA using predicted `>=50%` risk cohorts, and ranks the Top 10 highest-risk individuals.
- **Top 3 Priority Podium & Top 10 Leave Risk Meter**: Displays Rank `#1`–`#10` with pay/commute stats, overtime/tenure badges, visual risk progress tracks, Retention %, plain-English risk driver chips, and one-click **`Analyze`** buttons that pre-load the selected employee into Tab 2.
- **Schema Health & DataFrame Explorer**: Live Completeness %, Unique Rows %, Numeric/Text column mix, constant column alerts (`EmployeeCount`, `Over18`, `StandardHours`), per-column `dtype`/non-null/mean-mode metadata, and search + attrition-filtered paginated row inspection.
- **Exploratory Data Analysis (Database Visuals + 8 Essential Attributes)**:
  - **Database Visual Representation**: Attrition split donut, stacked department headcount breakdown, job role retention vs. attrition exposure, and top numerical feature correlations.
  - **8 Essential Attributes** (with interactive Plotly cursor-hover inferences & live data-driven storytelling):
    1. Average `DistanceFromHome` by `JobRole` & `Attrition`
    2. Average `MonthlyIncome` by `Education` (`1 Below College` → `5 Doctor`) & `Attrition`
    3. `OverTime` vs. Attrition Rate & risk multiplier
    4. `JobSatisfaction` (`1 Low` → `4 Very High`) vs. Attrition Rate
    5. `EnvironmentSatisfaction` (`1 Low` → `4 Very High`) vs. Attrition Rate
    6. `WorkLifeBalance` (`1 Bad` → `4 Best`) vs. Attrition Rate
    7. `YearsAtCompany` tenure cohorts (`0–1 yr`, `2 yrs`, `3–5 yrs`, `6–10 yrs`, `10+ yrs`) highlighting the critical 1–2 year IT window
    8. `Age` brackets (`18–25`, `26–32`, `33–40`, `41–48`, `49–60+`) vs. Attrition Rate
- **13-Model Champion Arena & Unified Scorecard**: Top ROC-AUC Champion, Best F1 Balance, and Best Regression Fit cards above a filterable 13-model scoreboard + ROC Curves (Top 6) & grouped metric bars.

### Tab 2: Real-Time Employee Profile Simulator & Reason Engine
- **Quick-Load Top Risk Employees & 4 Preset Archetypes** (`Balanced Star`, `Overworked Commuter`, `Underpaid Rookie`, `Stalled Mid-Tenure`, plus `Reset Defaults`).
- **All 30 Predictive Features Grouped Cleanly**:
  1. Role, Tenure & Commute (`Department`, `JobRole`, `JobLevel`, `OverTime`, `BusinessTravel`, `DistanceFromHome`, `YearsAtCompany`, `YearsInCurrentRole`, `YearsSinceLastPromotion`, `YearsWithCurrManager`, `TotalWorkingYears`)
  2. Pay, Skills & Career Growth (`MonthlyIncome`, `PercentSalaryHike`, `StockOptionLevel`, `Education`, `EducationField`, `PerformanceRating`, `DailyRate`, `HourlyRate`, `MonthlyRate`)
  3. Workplace & Work-Life Ratings (`EnvironmentSatisfaction`, `JobSatisfaction`, `WorkLifeBalance`, `JobInvolvement`, `RelationshipSatisfaction` — interactive segmented 1–4 pills)
  4. Background Details (`Age`, `Gender`, `MaritalStatus`, `NumCompaniesWorked`, `TrainingTimesLastYear`)
- **Live Side Panel Forecast**: Clean semicircular retention gauge (no overlapped SVG numbers behind the arc), Retention Odds % vs. Leave Risk %, **Salary vs. Company Peer Median** comparison (matched to `JobRole` & `JobLevel`), **Possible Reasons (Risk Drivers)**, **Protective Factors**, and **Suggested HR Actions**.

### Ordinal Attribute Mappings (`src/constants.py`)
| Feature | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| `Education` | Below College | College | Bachelor | Master | Doctor |
| `EnvironmentSatisfaction` | Low | Medium | High | Very High | — |
| `JobInvolvement` | Low | Medium | High | Very High | — |
| `JobSatisfaction` | Low | Medium | High | Very High | — |
| `PerformanceRating` | Low | Good | Excellent | Outstanding | — |
| `RelationshipSatisfaction` | Low | Medium | High | Very High | — |
| `WorkLifeBalance` | Bad | Good | Better | Best | — |

---

## Baseline 13-Model Benchmark (`1,470` Rows: `1,176` Train / `294` Test)

All 13 models are evaluated on the exact same stratified 80/20 split (`models/all_models_metrics.json`):

| Rank | Model Name | Family | Accuracy | Precision | Recall | Specificity | F1 Score | ROC-AUC | R² Score | MAE | RMSE |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Extra Trees Classifier** | Classification | 0.8571 | 0.6667 | 0.2128 | 0.9798 | 0.3226 | **0.8147** | 0.2228 | 0.2132 | 0.3231 |
| 2 | XGBoost Classifier | Classification | 0.8571 | 0.6667 | 0.2128 | 0.9798 | 0.3226 | 0.8126 | 0.2107 | 0.1919 | 0.3256 |
| 3 | Ridge Regression | Regression | 0.8707 | 0.9091 | 0.2128 | 0.9960 | 0.3448 | 0.8086 | 0.2147 | 0.2231 | 0.3248 |
| 4 | Logistic Regression | Classification | 0.7517 | 0.3488 | 0.6383 | 0.7733 | 0.4511 | 0.8032 | -0.1622 | 0.3047 | 0.3951 |
| 5 | Linear Regression | Regression | 0.8639 | 0.7692 | 0.2128 | 0.9879 | 0.3333 | 0.8019 | 0.2057 | 0.2227 | 0.3266 |
| 6 | Support Vector Classifier (SVC) | Classification | 0.8401 | 0.5000 | 0.5745 | 0.8907 | **0.5347** | 0.7973 | **0.2390** | 0.2078 | 0.3197 |
| 7 | AdaBoost Classifier | Classification | 0.8537 | 0.6250 | 0.2128 | 0.9757 | 0.3175 | 0.7971 | -0.2166 | 0.3920 | 0.4042 |
| 8 | Gradient Boosting Classifier | Classification | 0.8537 | 0.6250 | 0.2128 | 0.9757 | 0.3175 | 0.7942 | 0.1604 | 0.2087 | 0.3358 |
| 9 | Random Forest Classifier | Classification | 0.8435 | 0.5556 | 0.1064 | 0.9838 | 0.1786 | 0.7865 | 0.1581 | 0.2270 | 0.3363 |
| 10 | Random Forest Regressor | Regression | 0.8333 | 0.4375 | 0.1489 | 0.9636 | 0.2222 | 0.7580 | 0.1513 | 0.2270 | 0.3376 |
| 11 | Gaussian Naive Bayes | Classification | 0.6463 | 0.2605 | **0.6596** | 0.6437 | 0.3735 | 0.7032 | -1.0902 | 0.3396 | 0.5298 |
| 12 | Decision Tree Classifier | Classification | 0.7619 | 0.3467 | 0.5532 | 0.8016 | 0.4262 | 0.6498 | -0.4234 | 0.3056 | 0.4372 |
| 13 | K-Nearest Neighbors (KNN) | Classification | 0.8401 | 0.5000 | 0.1064 | 0.9798 | 0.1754 | 0.6144 | -0.0213 | 0.2206 | 0.3704 |

---

## Key Engineering Milestones & Improvements Built

- **Dynamic File Retraining & Dual-Mode Inference**: Rebuilt backend and client pipelines so every KPI, Schema Health card, EDA chart, 13-model metric row, Top 10 ranking, and Tab 2 forecast recomputes dynamically from uploaded `.xlsx`/`.xls`/`.csv` files (supporting both labeled retraining and unlabeled predicted-risk analysis).
- **1,000,000+ Row Scale Architecture**: Engineered `65K`-row chunked columnar `TypedArray` storage + `file.stream()` streaming CSV parsing inside `static/ml_worker.js`, paired with `50K`-row chunked Python inference, strided benchmarks, and stratified holdout capping in `src/train_models.py` / `app.py` / `gradio_app.py`.
- **Full Landing Page + Zero-Setup GitHub Pages Bundle**: Added responsive navbar, Hero, Features, How It Works, and Footer plus automated `docs/` static bundling (`scripts/build_github_pages.py`) with an in-browser ML engine so users never need local setup or activation.
- **Interactive Storytelling EDA & Redesigned UI**: Added animated multi-stage pipeline loader, cursor-hover per-bar/per-slice EDA inferences, Top 3 Podium cards, Leave Risk progress meters (`Analyze` action button), 13-Model Champion Arena, 4-Tile Schema Health bar, responsive segmented rating pills in Tab 2, clean `mode: "gauge"` dial without overlapped numbers, and balanced readable typography across desktop and mobile viewports.
- **Colab + Gradio Integration & Sync**: Rebuilt the interactive dashboard in `gradio_app.py` with forced Light Theme CSS + instant SVG semicircular gauge, configured non-blocking Colab launch (`share=True`, `prevent_thread_lock=True`), and wired Cell 1 Gradio uploads directly to Sections 2–6 (`DATASET_MODE = "auto"`) with fast `widgets.HTML` updates.

---

## Complete Repository Structure

```text
├── app.py                               # FastAPI server: dynamic retrain/scoring, chunked DataFrame & predict API
├── gradio_app.py                        # Smooth Gradio dashboard (Light Theme, Plotly EDA, SVG gauge, Colab sync)
├── requirements.txt                     # Python dependencies (FastAPI, Gradio, scikit-learn, XGBoost, Plotly, etc.)
├── README.md                            # Complete project documentation & links
├── data/
│   ├── employee_attrition.csv           # Canonical IBM HR dataset (1,470 rows × 35 cols)
│   ├── sample_employees.xlsx            # Labeled 450-row test sheet for retraining checks
│   ├── sample_employees_unlabeled.xlsx    # Unlabeled 60-row scoring test sheet
│   └── extended_employees_5000.xlsx     # Realistic 5,000-row synthetic HR workbook
├── docs/                                # Self-contained GitHub Pages static bundle (zero server setup)
│   ├── index.html, styles.css, app.js
│   ├── client_engine.js, ml_worker.js
│   ├── data/sample_employees.xlsx
│   └── static_data/baseline.json
├── models/                              # Pre-trained baseline joblib pipelines & cached JSON metrics/EDA
│   ├── best_model.joblib
│   ├── calibrated_lr.joblib
│   ├── all_models_metrics.json
│   ├── benchmarks.json
│   └── eda_summary.json
├── notebooks/
│   └── Employee_Attrition_Classification_Regression.ipynb  # Colab Gradio launcher + synced Python workbench
├── scripts/
│   ├── build_github_pages.py            # Rebuilds docs/ bundle & exports sklearn/LR baseline JSON
│   ├── generate_colab_notebook.py       # Generates notebooks/Employee_Attrition_Classification_Regression.ipynb
│   └── generate_extended_5000.py        # Synthesizes data/extended_employees_5000.xlsx
├── src/
│   ├── __init__.py
│   ├── constants.py                     # 35-column schema, 30 model features & ordinal label dictionaries
│   ├── eda_utils.py                     # Schema health, Data Info & Database + Essential 8 EDA aggregations
│   ├── reason_engine.py                 # Peer salary comparisons, risk drivers, protective factors & HR actions
│   └── train_models.py                  # Unified 13-model training, evaluation & artifact generator
└── static/                              # Source web dashboard HTML, CSS, JS controller & streaming ML Web Worker
    ├── index.html
    ├── styles.css
    ├── app.js
    ├── client_engine.js
    └── ml_worker.js
```

---

## Run Locally & Build Commands

### 1. Setup Environment
```bash
git clone https://github.com/RDX011008/employee-attrition-retention-predictor.git
cd employee-attrition-retention-predictor

python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # macOS / Linux

pip install -r requirements.txt
```

### 2. Run Any Interface Locally
- **Launch FastAPI Web Dashboard (`http://127.0.0.1:8000`):**
  ```bash
  uvicorn app:app --reload --port 8000
  ```
- **Launch Gradio Dashboard (`http://127.0.0.1:7860`):**
  ```bash
  python gradio_app.py
  ```

### 3. Rebuild Artifacts (Optional After Code/Data Changes)
```bash
# Retrain baseline 13 models & regenerate baseline JSON + sample Excel files
python -m src.train_models

# Regenerate extended 5,000-row realistic Excel dataset
python scripts/generate_extended_5000.py

# Regenerate GitHub Pages static bundle in docs/
python scripts/build_github_pages.py

# Regenerate Google Colab notebook (.ipynb)
python scripts/generate_colab_notebook.py
```
