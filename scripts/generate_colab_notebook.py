"""Generate the Google Colab notebook for the Employee Attrition & Workforce Retention project."""

from pathlib import Path
import nbformat as nbf


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["colab"] = {"provenance": []}

    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# Employee Attrition & Workforce Retention Prediction (13 Models + EDA)

**Problem Statement:** In the IT sector, employees frequently leave within 1–2 years, creating replacement hiring costs and incomplete projects. This notebook models employee attrition strictly on the company's IBM HR Analytics dataset (1,470 records, 35 columns) across two core dimensions:
1. **Policy, Work Environment & Commute Struggles** (`DistanceFromHome`, `OverTime`, `EnvironmentSatisfaction`, `WorkLifeBalance`, `JobSatisfaction`)
2. **Salary Commensurate with Skills & Tenure** (`MonthlyIncome`, `JobLevel`, `Education`, `PercentSalaryHike`, `YearsAtCompany`)

### What this notebook covers:
- Dataset Loading, Data Info & DataFrame Inspection
- Visual Representation of the Database & **8 Essential Attributes** EDA
- Unified Benchmarking of **13 Classification & Regression Models** (Accuracy, Precision, Recall, Specificity, F1 Score, ROC-AUC, R², MAE, RMSE in one table)
- Excel Upload Batch Scoring → **Top 10 Highest-Risk Employees**
- Individual Employee Retention % & **Possible Reasons** Analyzer"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Install / import dependencies
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams["figure.dpi"] = 110"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 1. Load Dataset (or Upload Your Own Excel File) & Inspect Data Info
Set `USE_COLAB_UPLOAD = True` in Google Colab to upload your own `.xlsx` / `.csv` file; all EDA charts, all 13 models, and Top 10 predictions will automatically adapt to your uploaded file."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Load uploaded file in Colab, or fall back to repository dataset
from pathlib import Path

USE_COLAB_UPLOAD = False  # Set True in Colab to upload your own .xlsx / .csv

LOCAL_CSV = Path("data/employee_attrition.csv")
if not LOCAL_CSV.exists():
    LOCAL_CSV = Path("../data/employee_attrition.csv")

GITHUB_RAW_URL = (
    "https://raw.githubusercontent.com/RDX011008/employee-attrition-retention-predictor/"
    "main/data/employee_attrition.csv"
)

if USE_COLAB_UPLOAD:
    from google.colab import files
    uploaded = files.upload()
    fname = next(iter(uploaded.keys()))
    df = pd.read_excel(fname) if fname.lower().endswith((".xlsx", ".xls")) else pd.read_csv(fname)
    print(f"Loaded uploaded file: {fname}")
else:
    df = pd.read_csv(LOCAL_CSV if LOCAL_CSV.exists() else GITHUB_RAW_URL)

print(f"Dataset Shape: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"Missing Values: {df.isna().sum().sum()} | Duplicate Rows: {df.duplicated().sum()}")
df.head()"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Data Info & Ordinal Mappings
df.info()

ORDINAL_LABELS = {
    "Education": {1: "Below College", 2: "College", 3: "Bachelor", 4: "Master", 5: "Doctor"},
    "EnvironmentSatisfaction": {1: "Low", 2: "Medium", 3: "High", 4: "Very High"},
    "JobInvolvement": {1: "Low", 2: "Medium", 3: "High", 4: "Very High"},
    "JobSatisfaction": {1: "Low", 2: "Medium", 3: "High", 4: "Very High"},
    "PerformanceRating": {1: "Low", 2: "Good", 3: "Excellent", 4: "Outstanding"},
    "RelationshipSatisfaction": {1: "Low", 2: "Medium", 3: "High", 4: "Very High"},
    "WorkLifeBalance": {1: "Bad", 2: "Good", 3: "Better", 4: "Best"},
}

CONSTANT_COLS = ["EmployeeCount", "Over18", "StandardHours"]
print("\\nConstant columns (dropped before training):", CONSTANT_COLS)"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 2. Exploratory Data Analysis (EDA)
### A. Visual Representation of the Database"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 1) Attrition Donut
counts = df["Attrition"].value_counts()
axes[0].pie(
    counts.values,
    labels=[f"{k} ({v})" for k, v in counts.items()],
    autopct="%1.1f%%",
    colors=["#059669", "#dc2626"],
    wedgeprops=dict(width=0.45),
)
axes[0].set_title("Overall Database Attrition Split")

# 2) Department Breakdown
dept_ct = pd.crosstab(df["Department"], df["Attrition"])
dept_ct.plot(kind="bar", stacked=True, ax=axes[1], color=["#10b981", "#ef4444"])
axes[1].set_title("Department Headcount vs Attrition")
axes[1].tick_params(axis="x", rotation=20)

# 3) Top Correlations with Attrition
num_cols = [
    c for c in df.select_dtypes(include=[np.number]).columns
    if c not in CONSTANT_COLS + ["EmployeeNumber"]
]
corr = df[num_cols].corrwith((df["Attrition"] == "Yes").astype(int)).sort_values()
top_corr = pd.concat([corr.head(5), corr.tail(5)])
colors = ["#2563eb" if v < 0 else "#dc2626" for v in top_corr.values]
top_corr.plot(kind="barh", ax=axes[2], color=colors)
axes[2].set_title("Top Numerical Correlations with Attrition")
axes[2].axvline(0, color="black", linewidth=0.8)

plt.tight_layout()
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "### B. Graphical Representation of the 8 Essential Attributes"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """fig, axes = plt.subplots(4, 2, figsize=(17, 20))
work = df.copy()
work["AttrFlag"] = (work["Attrition"] == "Yes").astype(int)

# 1. DistanceFromHome by JobRole & Attrition
dist_role = work.groupby(["JobRole", "Attrition"])["DistanceFromHome"].mean().unstack()
dist_role.plot(kind="bar", ax=axes[0, 0], color=["#2563eb", "#dc2626"])
axes[0, 0].set_title("1. Avg Distance From Home by Job Role & Attrition")
axes[0, 0].set_ylabel("Avg Distance (km)")
axes[0, 0].tick_params(axis="x", rotation=30)

# 2. Average MonthlyIncome by Education & Attrition
inc_edu = work.groupby(["Education", "Attrition"])["MonthlyIncome"].mean().unstack()
inc_edu.index = [f"{i} - {ORDINAL_LABELS['Education'][i]}" for i in inc_edu.index]
inc_edu.plot(kind="bar", ax=axes[0, 1], color=["#059669", "#dc2626"])
axes[0, 1].set_title("2. Avg Monthly Income by Education & Attrition")
axes[0, 1].set_ylabel("Monthly Income ($)")
axes[0, 1].tick_params(axis="x", rotation=15)

# 3. OverTime vs Attrition Rate
(work.groupby("OverTime")["AttrFlag"].mean() * 100).plot(kind="bar", ax=axes[1, 0], color=["#2563eb", "#dc2626"])
axes[1, 0].set_title("3. OverTime vs Attrition Rate (%)")
axes[1, 0].set_ylabel("Attrition Rate (%)")
axes[1, 0].tick_params(axis="x", rotation=0)

# 4. JobSatisfaction vs Attrition Rate
js = work.groupby("JobSatisfaction")["AttrFlag"].mean() * 100
js.index = [f"{i} - {ORDINAL_LABELS['JobSatisfaction'][i]}" for i in js.index]
js.plot(kind="bar", ax=axes[1, 1], color="#f59e0b")
axes[1, 1].set_title("4. Job Satisfaction vs Attrition Rate (%)")
axes[1, 1].set_ylabel("Attrition Rate (%)")
axes[1, 1].tick_params(axis="x", rotation=0)

# 5. EnvironmentSatisfaction vs Attrition Rate
es = work.groupby("EnvironmentSatisfaction")["AttrFlag"].mean() * 100
es.index = [f"{i} - {ORDINAL_LABELS['EnvironmentSatisfaction'][i]}" for i in es.index]
es.plot(kind="bar", ax=axes[2, 0], color="#8b5cf6")
axes[2, 0].set_title("5. Environment Satisfaction vs Attrition Rate (%)")
axes[2, 0].set_ylabel("Attrition Rate (%)")
axes[2, 0].tick_params(axis="x", rotation=0)

# 6. WorkLifeBalance vs Attrition Rate
wlb = work.groupby("WorkLifeBalance")["AttrFlag"].mean() * 100
wlb.index = [f"{i} - {ORDINAL_LABELS['WorkLifeBalance'][i]}" for i in wlb.index]
wlb.plot(kind="bar", ax=axes[2, 1], color="#06b6d4")
axes[2, 1].set_title("6. Work-Life Balance vs Attrition Rate (%)")
axes[2, 1].set_ylabel("Attrition Rate (%)")
axes[2, 1].tick_params(axis="x", rotation=0)

# 7. YearsAtCompany (1-2 Year IT Turnover Window)
work["TenureBucket"] = pd.cut(work["YearsAtCompany"], bins=[-0.1, 1, 2, 5, 10, 50], labels=["0-1 yr", "2 yrs", "3-5 yrs", "6-10 yrs", "10+ yrs"])
(work.groupby("TenureBucket", observed=False)["AttrFlag"].mean() * 100).plot(kind="bar", ax=axes[3, 0], color="#ef4444")
axes[3, 0].set_title("7. Years At Company (1-2 Yr Window) vs Attrition Rate (%)")
axes[3, 0].set_ylabel("Attrition Rate (%)")
axes[3, 0].tick_params(axis="x", rotation=0)

# 8. Age Group vs Attrition Rate
work["AgeBucket"] = pd.cut(work["Age"], bins=[17, 25, 32, 40, 48, 65], labels=["18-25", "26-32", "33-40", "41-48", "49-60"])
(work.groupby("AgeBucket", observed=False)["AttrFlag"].mean() * 100).plot(kind="bar", ax=axes[3, 1], color="#3b82f6")
axes[3, 1].set_title("8. Age Group vs Attrition Rate (%)")
axes[3, 1].set_ylabel("Attrition Rate (%)")
axes[3, 1].tick_params(axis="x", rotation=0)

plt.tight_layout()
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 3. Train & Benchmark All 13 Classification & Regression Models
All 13 models (10 Classification + 3 Regression) are evaluated on the exact same stratified 80/20 split and displayed in one unified table."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """NUMERIC_FEATURES = [
    "Age", "DailyRate", "DistanceFromHome", "Education", "EnvironmentSatisfaction",
    "HourlyRate", "JobInvolvement", "JobLevel", "JobSatisfaction", "MonthlyIncome",
    "MonthlyRate", "NumCompaniesWorked", "PercentSalaryHike", "PerformanceRating",
    "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears",
    "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany",
    "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager",
]
CATEGORICAL_FEATURES = [
    "BusinessTravel", "Department", "EducationField", "Gender",
    "JobRole", "MaritalStatus", "OverTime",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

X = df[ALL_FEATURES].copy()
y = (df["Attrition"] == "Yes").astype(int).values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

def make_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
    ])

models_spec = [
    ("Logistic Regression", "Classification", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
    ("Random Forest Classifier", "Classification", RandomForestClassifier(n_estimators=250, class_weight="balanced", random_state=42)),
    ("Gradient Boosting Classifier", "Classification", GradientBoostingClassifier(n_estimators=180, learning_rate=0.06, random_state=42)),
    ("XGBoost Classifier", "Classification", XGBClassifier(n_estimators=200, learning_rate=0.06, max_depth=4, eval_metric="logloss", random_state=42)),
    ("Extra Trees Classifier", "Classification", ExtraTreesClassifier(n_estimators=250, class_weight="balanced", random_state=42)),
    ("AdaBoost Classifier", "Classification", AdaBoostClassifier(n_estimators=150, learning_rate=0.5, random_state=42)),
    ("Decision Tree Classifier", "Classification", DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42)),
    ("Support Vector Classifier (SVC)", "Classification", SVC(kernel="rbf", C=1.5, probability=True, class_weight="balanced", random_state=42)),
    ("K-Nearest Neighbors (KNN)", "Classification", KNeighborsClassifier(n_neighbors=9)),
    ("Gaussian Naive Bayes", "Classification", GaussianNB()),
    ("Linear Regression", "Regression", LinearRegression()),
    ("Ridge Regression", "Regression", Ridge(alpha=10.0, random_state=42)),
    ("Random Forest Regressor", "Regression", RandomForestRegressor(n_estimators=250, max_depth=10, random_state=42)),
]

results = []
pipelines = {}

for name, mtype, est in models_spec:
    pipe = Pipeline([("prep", make_preprocessor()), ("model", est)])
    pipe.fit(X_train, y_train)
    pipelines[name] = (mtype, pipe)

    if mtype == "Classification":
        y_score = pipe.predict_proba(X_test)[:, 1]
        y_pred = pipe.predict(X_test)
    else:
        y_score = np.clip(pipe.predict(X_test), 0.0, 1.0)
        y_pred = (y_score >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    results.append({
        "Model Name": name,
        "Type": mtype,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "Specificity": round(specificity, 4),
        "F1 Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "ROC-AUC": round(roc_auc_score(y_test, y_score), 4),
        "R2 Score": round(r2_score(y_test, y_score), 4),
        "MAE": round(mean_absolute_error(y_test, y_score), 4),
        "RMSE": round(np.sqrt(mean_squared_error(y_test, y_score)), 4),
    })

results_df = pd.DataFrame(results).sort_values(["ROC-AUC", "F1 Score"], ascending=False).reset_index(drop=True)
results_df"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 4. Excel Upload → Top 10 Highest Attrition Risk Employees
In Google Colab you can upload any `.xlsx` sheet using `files.upload()`, or test directly on the repository's `sample_employees.xlsx`."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Pick best classification model + calibrated Logistic Regression
best_cls_name = results_df[results_df["Type"] == "Classification"].iloc[0]["Model Name"]
print("Winning Classification Model:", best_cls_name)

best_est = dict((n, e) for n, _, e in models_spec)[best_cls_name]
prod_best = Pipeline([("prep", make_preprocessor()), ("model", best_est)]).fit(X, y)
prod_lr = Pipeline([("prep", make_preprocessor()), ("model", LogisticRegression(max_iter=2000, random_state=42))]).fit(X, y)

# Load sample Excel (or use google.colab.files.upload() interactively)
SAMPLE_XLSX_URL = (
    "https://github.com/RDX011008/employee-attrition-retention-predictor/"
    "raw/main/data/sample_employees.xlsx"
)
local_xlsx = Path("data/sample_employees.xlsx")
if not local_xlsx.exists():
    local_xlsx = Path("../data/sample_employees.xlsx")

excel_df = pd.read_excel(local_xlsx if local_xlsx.exists() else SAMPLE_XLSX_URL)
probs = 0.70 * prod_best.predict_proba(excel_df[ALL_FEATURES])[:, 1] + 0.30 * prod_lr.predict_proba(excel_df[ALL_FEATURES])[:, 1]

scored = excel_df[["EmployeeNumber", "Department", "JobRole", "MonthlyIncome", "DistanceFromHome", "OverTime", "YearsAtCompany"]].copy()
scored["AttritionRisk_%"] = np.round(probs * 100, 2)
scored["WorkforceRetention_%"] = np.round((1 - probs) * 100, 2)

top_10 = scored.sort_values("AttritionRisk_%", ascending=False).head(10).reset_index(drop=True)
top_10.index += 1
top_10"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 5. Single Employee Retention % & Possible Reasons Predictor"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """peer_medians = df.groupby(["JobRole", "JobLevel"])["MonthlyIncome"].median().to_dict()

def predict_employee_with_reasons(emp_dict: dict):
    row_df = pd.DataFrame([emp_dict])[ALL_FEATURES]
    p = float(0.70 * prod_best.predict_proba(row_df)[:, 1][0] + 0.30 * prod_lr.predict_proba(row_df)[:, 1][0])
    reasons = []
    if emp_dict.get("OverTime") == "Yes":
        reasons.append("Frequent OverTime increases burnout risk")
    if emp_dict.get("DistanceFromHome", 0) >= 15:
        reasons.append(f"Long daily commute ({emp_dict['DistanceFromHome']} km)")
    if emp_dict.get("EnvironmentSatisfaction", 3) <= 2:
        reasons.append("Low Environment Satisfaction")
    if emp_dict.get("JobSatisfaction", 3) <= 2:
        reasons.append("Low Job Satisfaction")
    if emp_dict.get("WorkLifeBalance", 3) <= 2:
        reasons.append("Strained Work-Life Balance")
    if emp_dict.get("YearsAtCompany", 5) <= 2:
        reasons.append("Early 0-2 year IT tenure window")
    med = peer_medians.get((emp_dict.get("JobRole"), emp_dict.get("JobLevel")), df["MonthlyIncome"].median())
    if emp_dict.get("MonthlyIncome", med) < 0.85 * med:
        reasons.append(f"Underpaid vs peer median (${med:,.0f}/mo)")
    return {
        "Workforce Retention %": round((1 - p) * 100, 2),
        "Attrition Risk %": round(p * 100, 2),
        "Possible Reasons": reasons or ["No major risk drivers flagged"],
    }

# Example prediction on the highest-risk employee from the Excel sheet
example_emp = excel_df.loc[scored["AttritionRisk_%"].idxmax()].to_dict()
predict_employee_with_reasons(example_emp)"""
        )
    )

    nb["cells"] = cells
    return nb


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "notebooks" / "Employee_Attrition_Classification_Regression.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Generated Colab notebook at {out_path}")


if __name__ == "__main__":
    main()
