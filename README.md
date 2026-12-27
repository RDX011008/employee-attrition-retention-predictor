# TalentGuard AI — Employee Attrition & Workforce Retention Predictor

End-to-end workforce retention intelligence built on the 35-attribute HR dataset (`1,470` employee records; IBM fictional HR benchmark). Designed to tackle the two core drivers of early **1–2 year attrition**:
1. **Workforce Policy, Environment & Commute Friction** (`DistanceFromHome`, `OverTime`, `EnvironmentSatisfaction`, `WorkLifeBalance`, `JobSatisfaction`, `YearsAtCompany`, `Age`).
2. **Skills-vs-Pay Alignment** (`MonthlyIncome` evaluated against peer cohorts and a continuous salary regression model using `JobLevel`, `Education`, `JobRole`, and experience).

---

## Live Access & Runtimes

| Interface | Runtime Engine | Direct Link / Launch | Notes |
| --- | --- | --- | --- |
| **GitHub Pages Web App** | **Client-Side JS Engine (Browser Approximation)** | **[https://rdx011008.github.io/employee-attrition-retention-predictor/](https://rdx011008.github.io/employee-attrition-retention-predictor/)** | Zero-install static web worker (`ml_worker.js`) for quick browser testing; clearly badged in UI as JS approximation. |
| **Google Colab + Gradio `6.34.0`** | **Authoritative Python Scikit-Learn Engine** | **[Open in Google Colab](https://colab.research.google.com/github/RDX011008/employee-attrition-retention-predictor/blob/main/notebooks/Employee_Attrition_Classification_Regression.ipynb)** | One-cell launcher starts the modular Gradio dashboard with `share=True`. Temporary `gradio.live` share links remain active **up to 1 week** (or until the Colab runtime disconnects). |
| **Local FastAPI Dashboard** | **Authoritative Python Scikit-Learn Engine** | `uvicorn app:app --reload` | Serves REST API + interactive web UI with strict CORS allowlist (`ALLOWED_ORIGINS`). |
| **Local Gradio App** | **Authoritative Python Scikit-Learn Engine** | `python gradio_app.py` | Per-session `gr.State` isolated dashboard on `http://127.0.0.1:7860`. |
| **GitHub Repository** | Full Source & Tests | **[RDX011008/employee-attrition-retention-predictor](https://github.com/RDX011008/employee-attrition-retention-predictor)** | Includes `src/`, `tests/`, `ui_gradio/`, `static/`, `docs/`, and Colab notebook. |

> **Important Benchmark Disclosure:** The bundled `data/extended_employees_5000.xlsx` dataset and synthetic high-AUC stress tests (e.g., `0.907` ROC-AUC observed during synthetic scaling checks) are evaluated on synthetic distributions rather than real-world enterprise HR records. In addition, the browser GitHub Pages site runs a fast TypeScript/JS Web Worker approximation, whereas FastAPI and Gradio run the single authoritative Python `scikit-learn` pipeline (`src/service.py`).

---

## Key Engineering & ML Integrity Guarantees

- **Single Calibrated Probability Model:** Fits `CalibratedClassifierCV(method="sigmoid")` on the top classifier — **no uncalibrated probability blending** — so predicted retention and risk percentages reflect calibrated attrition probabilities.
- **Proper Classification vs. Regression Task Separation:**
  - **10 Binary Classifiers** predict `Attrition` (`Yes` / `No`), with probability thresholds tuned strictly via out-of-fold cross-validation on `X_train` to maximize F1 on the imbalanced (`16.1%`) churn class.
  - **3 Continuous Regressors** (`Linear Regression`, `Ridge Regression`, `Random Forest Regressor`) predict **fair `MonthlyIncome` ($)** rather than being thresholded on binary attrition, directly powering the Tab 2 compensation valuation check.
- **Out-of-Fold Active Employee Ranking (No In-Sample Leakage):** On labeled uploads, risk scores are computed via **Stratified K-Fold out-of-fold calibrated CV** so no employee is scored by a model trained on their own row. Rows with `Attrition = Yes` (already departed) are **strictly excluded** from the Top 10 retention intervention list.
- **Sensitive Attribute Removal:** `Gender` and `MaritalStatus` are excluded from model training features (`src/constants.py`), rule-based drivers (`src/reason_engine.py`), Gradio controls (`gradio_app.py`), and Tab 2 UI inputs (`static/app.js`).
- **Strict Pandera Schema Validation:** `src/validation.py` rejects empty spreadsheets, uploads with fewer than `10` rows, missing required HR columns, text inside numeric fields (`Age`, `MonthlyIncome`), non-positive (`<= 0`) salaries, and single-class target uploads (`HTTP 400` in FastAPI / clear alert in Gradio and Web Worker).
- **Per-Session Gradio Isolation & Restricted CORS:** `gradio_app.py` allocates an independent `gr.State` session ID per connection (zero global shared state across public `share=True` links), and `app.py` restricts `CORSMiddleware` to explicit `ALLOWED_ORIGINS` (`localhost`, `127.0.0.1`, and `https://rdx011008.github.io`).

---

## Baseline Benchmarks (`employee_attrition.csv` — 1,176 Train / 294 Test, 80/20 Stratified Split)

### Task 1: Attrition Classification Scoreboard (10 Classifiers, CV-Tuned Thresholds)

| Rank | Classifier | Calibration | ROC-AUC | PR-AUC | Brier Score | F1 Score | Threshold | Precision@10 | Accuracy | Precision | Recall | Specificity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| #1 | **Gradient Boosting Classifier** | Calibrated (Platt) | **0.8015** | 0.4830 | 0.1092 | 0.4946 | 0.29 | 0.70 | 84.01% | 50.00% | 48.94% | 90.69% |
| #2 | AdaBoost Classifier | Raw | 0.7994 | 0.5002 | 0.1652 | **0.5208** | 0.45 | 0.60 | 84.35% | 51.02% | 53.19% | 90.28% |
| #3 | Support Vector Classifier (SVC) | Raw | 0.7955 | 0.5626 | **0.1011** | 0.5149 | 0.26 | 0.90 | 83.33% | 48.15% | 55.32% | 88.66% |
| #4 | Random Forest Classifier | Raw | 0.7917 | 0.4596 | 0.1111 | 0.5102 | 0.28 | 0.60 | 83.67% | 49.02% | 53.19% | 89.47% |
| #5 | Logistic Regression | Raw | 0.7890 | **0.5694** | 0.1021 | 0.4691 | 0.38 | **1.00** | **85.37%** | **55.88%** | 40.43% | **93.93%** |
| #6 | XGBoost Classifier | Raw | 0.7886 | 0.4969 | 0.1103 | 0.4554 | 0.22 | 0.80 | 81.29% | 42.59% | 48.94% | 87.45% |
| #7 | Extra Trees Classifier | Raw | 0.7881 | 0.5138 | 0.1070 | 0.5000 | 0.28 | 0.80 | 83.67% | 48.98% | 51.06% | 89.88% |
| #8 | Decision Tree Classifier | Raw | 0.6976 | 0.3082 | 0.1450 | 0.3958 | 0.38 | 0.40 | 80.27% | 38.78% | 40.43% | 87.85% |
| #9 | Gaussian Naive Bayes | Raw | 0.6908 | 0.3149 | 0.2922 | 0.3916 | 0.75 | 0.40 | 70.41% | 29.17% | **59.57%** | 72.47% |
| #10 | K-Nearest Neighbors (KNN) | Raw | 0.6480 | 0.3739 | 0.1278 | 0.3495 | 0.26 | 0.70 | 77.21% | 32.14% | 38.30% | 84.62% |

### Task 2: Continuous Salary Valuation Scoreboard (3 Regressors Predicting `MonthlyIncome`)

| Rank | Regression Model | Target Task | R² Score | MAE ($/mo) | RMSE ($/mo) | MAPE (%) |
| --- | --- | --- | --- | --- | --- | --- |
| #1 | **Random Forest Regressor** | MonthlyIncome ($) | **0.9617** | **$725.34** | **$961.83** | **17.20%** |
| #2 | Linear Regression | MonthlyIncome ($) | 0.9542 | $820.94 | $1,051.76 | 18.79% |
| #3 | Ridge Regression | MonthlyIncome ($) | 0.9527 | $830.53 | $1,068.73 | 19.07% |

---

## Repository Structure

```text
├── app.py                     # FastAPI REST & static server (strict CORS, delegates to src/service.py)
├── gradio_app.py              # Session-isolated Gradio 6.34.0 entrypoint
├── ui_gradio/                 # Modular Gradio theme, Plotly EDA builders, and HTML renderers
├── src/
│   ├── constants.py           # Feature lists (Gender & MaritalStatus excluded), ordinal maps, paths
│   ├── validation.py          # Strict Pandera dataframe schema & integrity validation
│   ├── train_models.py        # 10 calibrated classifiers + threshold tuning + 3 MonthlyIncome regressors + OOF CV
│   ├── service.py             # Shared service layer powering FastAPI, Gradio, and headless Colab runs
│   ├── eda_utils.py           # Database overview & 8 essential attrition attributes EDA engine
│   └── reason_engine.py       # Explainable risk drivers, expected-pay check, and retention actions
├── tests/                     # Pytest suite (schema validation, ML calibration, API/CORS, session isolation)
├── static/                    # Web UI HTML/CSS/JS + streaming Web Worker approximation engine
├── docs/                      # Compiled static GitHub Pages bundle (built via scripts/build_github_pages.py)
├── notebooks/                 # Streamlined Colab notebook launching pinned Gradio 6.34.0 UI
├── models/                    # Saved calibrated baseline pipeline (`best_model.joblib`) & metrics JSONs
├── scripts/                   # Build scripts for GitHub Pages (`docs/`) and Colab `.ipynb`
└── requirements.txt           # Pinned Python dependencies (includes gradio==6.34.0, pandera, pytest)
```

---

## Local Setup & Verification Commands

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Retrain baseline calibrated classifiers, salary regressors & JSON artifacts
python -m src.train_models

# 2. Rebuild GitHub Pages static bundle in docs/
python scripts/build_github_pages.py

# 3. Regenerate streamlined Google Colab notebook
python scripts/generate_colab_notebook.py

# 4. Run automated validation, ML correctness, API/CORS, and Gradio session-isolation tests
pytest -v

# 5. Launch FastAPI web app or Gradio interface locally
uvicorn app:app --reload
python gradio_app.py
```

---

## Limitations, Scale & Ethics

- **Fictional Baseline Dataset:** The bundled baseline dataset ([employee_attrition.csv](data/employee_attrition.csv), `1,470` rows) is IBM data scientists' **fictional synthetic HR dataset**, not real empirical company turnover logs.
- **Domain Shift Warning:** Models trained on this fictional baseline (or on another organization's spreadsheet) will experience **domain shift** when applied to a company with different salary structures, job titles, remote/commute patterns, or industry turnover baselines. Whenever analyzing a different organization, upload that company's own labeled spreadsheet (`Attrition = Yes/No`) so all classifiers, thresholds, salary regressors, and calibration curves retrain and recalibrate on the target distribution.
- **Subsampling at 1M-Row Scale:** For interactive speed across large sheets (`100k–1M+` rows), both runtimes benchmark models and fit production ensembles on stratified subsamples rather than training every ensemble across all 1,000,000 rows simultaneously:
  - **Python backend (`src/train_models.py`):** Compares all 10 classifiers and 3 salary regressors on a stratified `3,500`-row benchmark slice (`MAX_BENCHMARK_ROWS = 3500`), runs full 5-fold out-of-fold calibration when `rows <= 25,000`, and above `25,000` rows (`MAX_OOF_FULL_ROWS`) fits the production calibrated model on an `8,000`-row stratified slice (`MAX_PRODUCTION_TRAIN_ROWS = 8000`) before scoring remaining rows in memory-bounded batches.
  - **Browser JS worker (`static/ml_worker.js`):** Benchmarks on up to `3,200` stratified rows (`MAX_BENCH_ROWS`) and streams large CSVs (`1M+` rows) in 64K-row TypedArray chunks. *(Note: On very large 1M-row labeled CSVs, Python/JS training & scoring can still take 1–2+ minutes depending on CPU hardware.)*
- **Ethical & Responsible Use (Retention Support Only):** Predicted attrition risk percentages are intended exclusively for **proactive retention support** — such as identifying underpaid peer anomalies, excessive overtime workload, or dissatisfaction friction — and **must never** be used as an automated basis for hiring exclusion, punitive action, or employee termination/firing decisions.

---

## Contributing (Branching & Pull Request Workflow)

All changes to this repository follow a standard feature-branch and Pull Request workflow enforced by GitHub Actions CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)):

```bash
git checkout -b feat/your-change
# Make changes, rebuild docs/ or notebook if applicable, and verify locally:
pytest -v
git push -u origin feat/your-change
# Open a Pull Request targeting `main` and wait for CI checks before merging.
```

