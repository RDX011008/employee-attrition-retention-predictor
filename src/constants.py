"""Dataset constants, ordinal label mappings, and feature definitions."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "employee_attrition.csv"
DEFAULT_CSV_PATH = DATA_PATH
SAMPLE_EXCEL_PATH = BASE_DIR / "data" / "sample_employees.xlsx"
MODELS_DIR = BASE_DIR / "models"
ARTIFACTS_DIR = MODELS_DIR
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
METRICS_JSON_PATH = MODELS_DIR / "all_models_metrics.json"
BENCHMARKS_PATH = MODELS_DIR / "benchmarks.json"
EDA_SUMMARY_PATH = MODELS_DIR / "eda_summary.json"

TARGET_COL = "Attrition"
ID_COL = "EmployeeNumber"
CONSTANT_COLS = ["EmployeeCount", "Over18", "StandardHours"]

NUMERIC_FEATURES = [
    "Age",
    "DailyRate",
    "DistanceFromHome",
    "Education",
    "EnvironmentSatisfaction",
    "HourlyRate",
    "JobInvolvement",
    "JobLevel",
    "JobSatisfaction",
    "MonthlyIncome",
    "MonthlyRate",
    "NumCompaniesWorked",
    "PercentSalaryHike",
    "PerformanceRating",
    "RelationshipSatisfaction",
    "StockOptionLevel",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "WorkLifeBalance",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
]

SENSITIVE_EXCLUDED_COLS = [
    "Gender",
    "MaritalStatus",
]

CATEGORICAL_FEATURES = [
    "BusinessTravel",
    "Department",
    "EducationField",
    "JobRole",
    "OverTime",
]

ALL_MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET_INCOME_COL = "MonthlyIncome"
INCOME_NUMERIC_FEATURES = [c for c in NUMERIC_FEATURES if c != TARGET_INCOME_COL]
INCOME_MODEL_FEATURES = INCOME_NUMERIC_FEATURES + CATEGORICAL_FEATURES

CLASSIFICATION_MODEL_NAMES = [
    "Logistic Regression",
    "Random Forest Classifier",
    "Extra Trees Classifier",
    "Gradient Boosting Classifier",
    "AdaBoost Classifier",
    "Decision Tree Classifier",
    "Support Vector Classifier (SVC)",
    "K-Nearest Neighbors (KNN)",
    "Gaussian Naive Bayes",
    "XGBoost Classifier",
]

REGRESSION_MODEL_NAMES = [
    "Linear Regression",
    "Ridge Regression",
    "Random Forest Regressor",
]

ORDINAL_LABELS = {
    "Education": {
        1: "Below College",
        2: "College",
        3: "Bachelor",
        4: "Master",
        5: "Doctor",
    },
    "EnvironmentSatisfaction": {
        1: "Low",
        2: "Medium",
        3: "High",
        4: "Very High",
    },
    "JobInvolvement": {
        1: "Low",
        2: "Medium",
        3: "High",
        4: "Very High",
    },
    "JobSatisfaction": {
        1: "Low",
        2: "Medium",
        3: "High",
        4: "Very High",
    },
    "PerformanceRating": {
        1: "Low",
        2: "Good",
        3: "Excellent",
        4: "Outstanding",
    },
    "RelationshipSatisfaction": {
        1: "Low",
        2: "Medium",
        3: "High",
        4: "Very High",
    },
    "WorkLifeBalance": {
        1: "Bad",
        2: "Good",
        3: "Better",
        4: "Best",
    },
}

ESSENTIAL_8_ATTRIBUTES = [
    "DistanceFromHome",
    "MonthlyIncome",
    "OverTime",
    "JobSatisfaction",
    "EnvironmentSatisfaction",
    "WorkLifeBalance",
    "YearsAtCompany",
    "Age",
]
