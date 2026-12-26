"""Train and evaluate 13 Classification & Regression models on the IBM HR dataset."""

import json
import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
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

from .constants import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    DATA_PATH,
    MODELS_DIR,
    NUMERIC_FEATURES,
    SAMPLE_EXCEL_PATH,
    TARGET_COL,
)
from .eda_utils import compute_data_info, compute_eda_payload

warnings.filterwarnings("ignore")


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing transformer matching strictly to the dataset schema."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def get_13_models() -> list[tuple[str, str, Any]]:
    """Return 13 Classification & Regression models for unified evaluation."""
    return [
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


def evaluate_model(
    name: str,
    model_type: str,
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> dict[str, Any]:
    """Evaluate a classification or regression pipeline with unified metrics."""
    if model_type == "Classification":
        y_score = pipeline.predict_proba(X_test)[:, 1]
        y_pred = pipeline.predict(X_test)
    else:
        raw_pred = pipeline.predict(X_test)
        y_score = np.clip(raw_pred, 0.0, 1.0)
        y_pred = (y_score >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fpr, tpr, _ = roc_curve(y_test, y_score)

    # Downsample ROC curve points for compact JSON transport
    step = max(1, len(fpr) // 35)
    roc_points = {
        "fpr": [round(float(x), 4) for x in fpr[::step]] + ([round(float(fpr[-1]), 4)] if len(fpr) > 0 else []),
        "tpr": [round(float(x), 4) for x in tpr[::step]] + ([round(float(tpr[-1]), 4)] if len(tpr) > 0 else []),
    }

    return {
        "model": name,
        "type": model_type,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "specificity": round(specificity, 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_score)), 4),
        "r2_score": round(float(r2_score(y_test, y_score)), 4),
        "mae": round(float(mean_absolute_error(y_test, y_score)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, y_score))), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "roc_curve": roc_points,
    }


def compute_benchmarks_and_defaults(df: pd.DataFrame) -> dict[str, Any]:
    """Compute feature defaults, dropdown choices, and compensation benchmarks."""
    defaults: dict[str, Any] = {}
    for col in NUMERIC_FEATURES:
        defaults[col] = int(round(df[col].median())) if df[col].dtype.kind in "iu" else round(float(df[col].median()), 2)
    for col in CATEGORICAL_FEATURES:
        defaults[col] = str(df[col].mode().iloc[0])

    role_level_med = {
        f"{role}|{int(lvl)}": round(float(val), 2)
        for (role, lvl), val in df.groupby(["JobRole", "JobLevel"])["MonthlyIncome"].median().items()
    }
    role_med = {
        str(role): round(float(val), 2)
        for role, val in df.groupby("JobRole")["MonthlyIncome"].median().items()
    }
    edu_med = {
        str(int(edu)): round(float(val), 2)
        for edu, val in df.groupby("Education")["MonthlyIncome"].median().items()
    }
    cat_options = {col: sorted(df[col].dropna().astype(str).unique().tolist()) for col in CATEGORICAL_FEATURES}
    num_ranges = {
        col: {"min": int(df[col].min()), "max": int(df[col].max()), "median": defaults[col]}
        for col in NUMERIC_FEATURES
    }

    return {
        "defaults": defaults,
        "categorical_options": cat_options,
        "numeric_ranges": num_ranges,
        "overall_median_income": round(float(df["MonthlyIncome"].median()), 2),
        "role_level_median_income": role_level_med,
        "role_median_income": role_med,
        "education_median_income": edu_med,
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    X = df[ALL_MODEL_FEATURES].copy()
    y = (df[TARGET_COL] == "Yes").astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    metrics_list: list[dict[str, Any]] = []
    trained_pipelines: dict[str, Pipeline] = {}

    for name, model_type, estimator in get_13_models():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])
        pipe.fit(X_train, y_train)
        res = evaluate_model(name, model_type, pipe, X_test, y_test)
        metrics_list.append(res)
        trained_pipelines[name] = pipe
        print(
            f"[{model_type:14s}] {name:34s} | Acc={res['accuracy']:.4f} | "
            f"F1={res['f1_score']:.4f} | ROC-AUC={res['roc_auc']:.4f} | RMSE={res['rmse']:.4f}"
        )

    # Sort metrics table by ROC-AUC descending
    metrics_list.sort(key=lambda m: (m["roc_auc"], m["f1_score"]), reverse=True)

    # Select best classification model by ROC-AUC for primary probability predictions
    best_cls = next(m for m in metrics_list if m["type"] == "Classification")
    best_model_name = best_cls["model"]

    # Fit final best model and calibrated Logistic Regression on full dataset?
    # Keep split-trained model or fit on full dataset for deployment:
    # Let's fit the production deployment model on the full dataset using the winning architecture,
    # and also keep Logistic Regression's standardized feature weights for interpretability.
    best_estimator = dict((n, est) for n, _, est in get_13_models())[best_model_name]
    prod_pipeline = Pipeline([("preprocessor", build_preprocessor()), ("model", best_estimator)])
    prod_pipeline.fit(X, y)
    joblib.dump(
        {"model_name": best_model_name, "pipeline": prod_pipeline},
        MODELS_DIR / "best_model.joblib",
    )

    # Also save an un-balanced Logistic Regression probability pipeline for smooth calibration
    lr_prod = Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("model", LogisticRegression(max_iter=2000, random_state=42)),
        ]
    )
    lr_prod.fit(X, y)
    joblib.dump(lr_prod, MODELS_DIR / "calibrated_lr.joblib")

    # Extract top feature importances from Random Forest Classifier for insights
    rf_pipe = trained_pipelines["Random Forest Classifier"]
    feat_names = rf_pipe.named_steps["preprocessor"].get_feature_names_out()
    importances = rf_pipe.named_steps["model"].feature_importances_
    top_feats = sorted(
        [
            {"feature": str(fn).replace("num__", "").replace("cat__", ""), "importance": round(float(imp), 4)}
            for fn, imp in zip(feat_names, importances)
        ],
        key=lambda d: d["importance"],
        reverse=True,
    )[:15]

    benchmarks = compute_benchmarks_and_defaults(df)
    data_info = compute_data_info(df)
    eda_payload = compute_eda_payload(df)

    with open(MODELS_DIR / "all_models_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_model_name": best_model_name,
                "train_size": int(len(X_train)),
                "test_size": int(len(X_test)),
                "models": metrics_list,
                "top_feature_importances": top_feats,
            },
            f,
            indent=2,
        )

    with open(MODELS_DIR / "benchmarks.json", "w", encoding="utf-8") as f:
        json.dump(benchmarks, f, indent=2)

    with open(MODELS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump({"data_info": data_info, "eda": eda_payload}, f, indent=2)

    # Generate a realistic sample Excel sheet (60 employees without Attrition column) for testing uploads
    sample_yes = df[df[TARGET_COL] == "Yes"].sample(n=20, random_state=42)
    sample_no = df[df[TARGET_COL] == "No"].sample(n=40, random_state=42)
    sample_df = pd.concat([sample_yes, sample_no]).sample(frac=1.0, random_state=42).drop(columns=[TARGET_COL])
    sample_df.to_excel(SAMPLE_EXCEL_PATH, index=False)
    print(f"\nSaved best model ({best_model_name}), metrics JSON, EDA summary, and {SAMPLE_EXCEL_PATH}")


if __name__ == "__main__":
    main()
