# TalentGuard AI — Employee Attrition & Workforce Retention Predictor

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RDX011008/employee-attrition-retention-predictor/blob/main/notebooks/Employee_Attrition_Classification_Regression.ipynb)

An end-to-end machine learning web application and Google Colab notebook built strictly on the **IBM HR Analytics Employee Attrition & Performance Dataset** (1,470 records, 35 attributes) to help IT organizations prevent early (1–2 year) employee turnover caused by:
1. **Company policy, workplace environment, overtime, and commute struggles**
2. **Salary alignment relative to employee skills, education, and peer levels**

---

## Live Website & Google Colab Notebook
- **Live Always-On Website (GitHub Pages — no local setup required):** [https://rdx011008.github.io/employee-attrition-retention-predictor/](https://rdx011008.github.io/employee-attrition-retention-predictor/)
- **Open directly in Google Colab (Launches Live Web App + Interactive Plotly & `ipywidgets` Workbench):** [Employee_Attrition_Classification_Regression.ipynb](https://colab.research.google.com/github/RDX011008/employee-attrition-retention-predictor/blob/main/notebooks/Employee_Attrition_Classification_Regression.ipynb)

### What Runs Inside Google Colab
1. **Smooth Gradio Web App (`gradio_app.py` with `share=True`)**: Launches the complete two-tab TalentGuard website using native Gradio components (`gr.Tabs`, `gr.File`, `gr.Plot`, `gr.Dataframe`, `gr.Slider`, `gr.Radio`, `gr.HTML`) and generates a fast public `*.gradio.live` link — including dynamic Excel uploads, Top 10 Podium & Risk Meter table, interactive Plotly EDA + stories, all 13 models, and live Tab 2 retention simulation.
2. **Optional Python Workbench Cells**: Also includes standalone interactive Plotly EDA, Schema Health cards, 13-Model Champion Arena, Top 10 tables, and `ipywidgets` simulator cells below the Gradio launcher.

---

## Key Features (Two-Tab Web Dashboard)

### Tab 1: Dynamic Excel Upload, Top 10 High-Risk Employees, Data Info & EDA
- **Dynamic Excel Risk Scanner**: Upload any `.xlsx`, `.xls`, or `.csv` HR sheet with these attributes (or run the bundled `data/sample_employees.xlsx`).
  - If the uploaded sheet includes `Attrition` (`Yes`/`No`), the app **dynamically retrains all 13 models**, updates the **13-model benchmark table**, recomputes all **EDA charts**, refreshes **Data Info & DataFrame**, and scores the **Top 10 highest-risk employees** from your uploaded data.
  - If the uploaded sheet is unlabeled (no `Attrition` column), it scores all rows, updates **Data Info & DataFrame**, updates **EDA using predicted risk groups**, and ranks the **Top 10 highest-risk employees**.
- **Data Frame & Data Info Explorer**: Inspect dataset dimensions, column dtypes, non-null counts, means/modes, constant columns (`EmployeeCount`, `Over18`, `StandardHours`), and search/filter records.
- **Exploratory Data Analysis (EDA)**:
  - **Visual Representation of the Database**: Attrition split donut, department headcount breakdown, and top numerical correlations with attrition.
  - **8 Essential Attributes**:
    1. Average `DistanceFromHome` by `JobRole` & `Attrition`
    2. Average `MonthlyIncome` by `Education` (`Below College` → `Doctor`) & `Attrition`
    3. `OverTime` vs Attrition Rate
    4. `JobSatisfaction` (`Low` → `Very High`) vs Attrition Rate
    5. `EnvironmentSatisfaction` (`Low` → `Very High`) vs Attrition Rate
    6. `WorkLifeBalance` (`Bad` → `Best`) vs Attrition Rate
    7. `YearsAtCompany` tenure windows (highlighting the critical 0–2 year IT window)
    8. `Age` group distribution vs Attrition Rate
- **13 Classification & Regression Models Table**: Evaluates all 13 models on a unified table with **Accuracy, Precision, Recall, Specificity, F1 Score, ROC-AUC, R², MAE, and RMSE**, plus ROC curve & benchmark charts.

### Tab 2: Individual Retention Predictor & Possible Reasons
- **Structured Attribute Input Form**: Enter employee details manually or pre-fill directly from any row in the uploaded Excel sheet / Top 10 table.
- **Live Side Panel Forecast**: Displays **Workforce Retention %** gauge, **Attrition Risk %**, **Salary vs. Peer Median** benchmark, **Possible Reasons** (risk drivers & protective factors), and **Recommended HR Actions**.

---

## 13 Models Included
| # | Model Name | Category |
|---|---|---|
| 1 | Logistic Regression | Classification |
| 2 | Random Forest Classifier | Classification |
| 3 | Gradient Boosting Classifier | Classification |
| 4 | XGBoost Classifier | Classification |
| 5 | Extra Trees Classifier | Classification |
| 6 | AdaBoost Classifier | Classification |
| 7 | Decision Tree Classifier | Classification |
| 8 | Support Vector Classifier (SVC) | Classification |
| 9 | K-Nearest Neighbors (KNN) | Classification |
| 10 | Gaussian Naive Bayes | Classification |
| 11 | Linear Regression | Regression |
| 12 | Ridge Regression | Regression |
| 13 | Random Forest Regressor | Regression |

---

## Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/RDX011008/employee-attrition-retention-predictor.git
cd employee-attrition-retention-predictor

# 2. Create virtual environment & install dependencies
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # macOS/Linux
pip install -r requirements.txt

# 3. Train all 13 models & generate EDA / sample Excel artifacts
python -m src.train_models

# 4. Launch the web dashboard
uvicorn app:app --reload --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

---

## Project Structure
```text
├── app.py                     # FastAPI backend API & static UI server
├── requirements.txt           # Python dependencies
├── data/
│   ├── employee_attrition.csv # IBM HR dataset (1,470 rows x 35 cols)
│   └── sample_employees.xlsx  # Sample Excel sheet for instant testing
├── models/                    # Saved pipelines, 13-model metrics JSON & EDA cache
├── notebooks/
│   └── Employee_Attrition_Classification_Regression.ipynb
├── scripts/
│   └── generate_colab_notebook.py
├── src/
│   ├── constants.py           # Dataset schema & exact 1-4 / 1-5 ordinal labels
│   ├── eda_utils.py           # Data info & 8 essential attributes EDA aggregations
│   ├── reason_engine.py       # Retention % & explainable attrition reason engine
│   └── train_models.py        # 13-model training, evaluation & artifact generator
└── static/
    ├── index.html             # Two-tab dashboard UI
    ├── styles.css             # Responsive modern styling
    └── app.js                 # Plotly charts, Excel scanner & live Tab 2 predictor
```
