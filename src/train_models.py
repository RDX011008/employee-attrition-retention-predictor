"""Train and evaluate 13 Classification & Regression models on any compatible dataset."""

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


def normalize_attrition_series(series: pd.Series) -> pd.Series:
    """Normalize Attrition column to canonical 'Yes' / 'No' strings."""
    def _map(val: Any) -> str:
        s = str(val).strip().lower()
        if s in ("yes", "1", "true", "y", "attrited", "left"):
            return "Yes"
        if s in ("no", "0", "false", "n", "retained", "stayed"):
            return "No"
        return str(val).strip()

    return series.map(_map)


def build_preprocessor(
    num_features: list[str] | None = None,
    cat_features: list[str] | None = None,
) -> ColumnTransformer:
    """Create preprocessing transformer matching strictly to the dataset schema."""
    nums = num_features if num_features is not None else NUMERIC_FEATURES
    cats = cat_features if cat_features is not None else CATEGORICAL_FEATURES
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), nums),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
        ]
    )


def get_13_models() -> list[tuple[str, str, Any]]:
    """Return 13 Classification & Regression models tuned for fast dynamic execution."""
    return [
        ("Logistic Regression", "Classification", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42)),
        ("Random Forest Classifier", "Classification", RandomForestClassifier(n_estimators=120, class_weight="balanced", n_jobs=-1, random_state=42)),
        ("Gradient Boosting Classifier", "Classification", GradientBoostingClassifier(n_estimators=120, learning_rate=0.07, random_state=42)),
        ("XGBoost Classifier", "Classification", XGBClassifier(n_estimators=120, learning_rate=0.07, max_depth=4, eval_metric="logloss", n_jobs=-1, random_state=42)),
        ("Extra Trees Classifier", "Classification", ExtraTreesClassifier(n_estimators=120, class_weight="balanced", n_jobs=-1, random_state=42)),
        ("AdaBoost Classifier", "Classification", AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=42)),
        ("Decision Tree Classifier", "Classification", DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42)),
        ("Support Vector Classifier (SVC)", "Classification", SVC(kernel="rbf", C=1.5, probability=True, class_weight="balanced", random_state=42)),
        ("K-Nearest Neighbors (KNN)", "Classification", KNeighborsClassifier(n_neighbors=7, n_jobs=-1)),
        ("Gaussian Naive Bayes", "Classification", GaussianNB()),
        ("Linear Regression", "Regression", LinearRegression()),
        ("Ridge Regression", "Regression", Ridge(alpha=10.0, random_state=42)),
        ("Random Forest Regressor", "Regression", RandomForestRegressor(n_estimators=120, max_depth=10, n_jobs=-1, random_state=42)),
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

    roc_auc = float(roc_auc_score(y_test, y_score)) if len(np.unique(y_test)) > 1 else 0.5
    fpr, tpr, _ = roc_curve(y_test, y_score) if len(np.unique(y_test)) > 1 else (np.array([0, 1]), np.array([0, 1]), None)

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
        "roc_auc": round(roc_auc, 4),
        "r2_score": round(float(r2_score(y_test, y_score)), 4),
        "mae": round(float(mean_absolute_error(y_test, y_score)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, y_score))), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "roc_curve": roc_points,
    }


def compute_benchmarks_and_defaults(df: pd.DataFrame, fallback_defaults: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute feature defaults, dropdown choices, and compensation benchmarks."""
    defaults: dict[str, Any] = dict(fallback_defaults or {})
    for col in NUMERIC_FEATURES:
        if col in df.columns and df[col].notna().any():
            med = df[col].median()
            defaults[col] = int(round(med)) if df[col].dtype.kind in "iu" else round(float(med), 2)
    for col in CATEGORICAL_FEATURES:
        if col in df.columns and df[col].dropna().size > 0:
            defaults[col] = str(df[col].mode().iloc[0])

    # Keep modal JobRole and Department mutually consistent
    if "Department" in df.columns and "JobRole" in df.columns and defaults.get("JobRole"):
        role_rows = df[df["JobRole"].astype(str) == str(defaults["JobRole"])]
        if not role_rows.empty:
            defaults["Department"] = str(role_rows["Department"].mode().iloc[0])

    if "JobRole" in df.columns and "JobLevel" in df.columns and "MonthlyIncome" in df.columns:
        role_level_med = {
            f"{role}|{int(lvl)}": round(float(val), 2)
            for (role, lvl), val in df.groupby(["JobRole", "JobLevel"])["MonthlyIncome"].median().items()
        }
    else:
        role_level_med = {}

    role_med = (
        {str(role): round(float(val), 2) for role, val in df.groupby("JobRole")["MonthlyIncome"].median().items()}
        if "JobRole" in df.columns and "MonthlyIncome" in df.columns
        else {}
    )
    edu_med = (
        {str(int(edu)): round(float(val), 2) for edu, val in df.groupby("Education")["MonthlyIncome"].median().items()}
        if "Education" in df.columns and "MonthlyIncome" in df.columns
        else {}
    )
    cat_options = {
        col: sorted(df[col].dropna().astype(str).unique().tolist())
        for col in CATEGORICAL_FEATURES
        if col in df.columns
    }
    num_ranges = {
        col: {"min": int(df[col].min()), "max": int(df[col].max()), "median": defaults[col]}
        for col in NUMERIC_FEATURES
        if col in df.columns and df[col].notna().any()
    }
    overall_med = round(float(df["MonthlyIncome"].median()), 2) if "MonthlyIncome" in df.columns else 4919.0

    return {
        "defaults": defaults,
        "categorical_options": cat_options,
        "numeric_ranges": num_ranges,
        "overall_median_income": overall_med,
        "role_level_median_income": role_level_med,
        "role_median_income": role_med,
        "education_median_income": edu_med,
    }


def align_model_dataframe(df: pd.DataFrame, fallback_defaults: dict[str, Any] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Ensure all 30 predictive features exist cleanly without copying extra columns."""
    cols_dict: dict[str, Any] = {}
    missing_cols: list[str] = []
    fb = fallback_defaults or {}
    n = len(df)
    stride = max(1, n // 100_000)

    for col in NUMERIC_FEATURES:
        if col not in df.columns:
            missing_cols.append(col)
            cols_dict[col] = np.full(n, float(fb.get(col, 0)), dtype=np.float32)
        else:
            s = pd.to_numeric(df[col], errors="coerce")
            sample_s = s if n <= 100_000 else s.iloc[::stride]
            fill_val = float(sample_s.median()) if sample_s.notna().any() else float(fb.get(col, 0))
            cols_dict[col] = s.fillna(fill_val).to_numpy(dtype=np.float32)

    for col in CATEGORICAL_FEATURES:
        if col not in df.columns:
            missing_cols.append(col)
            cols_dict[col] = pd.Series([str(fb.get(col, "Unknown"))] * n, index=df.index)
        else:
            s = df[col]
            sample_s = s if n <= 100_000 else s.iloc[::stride]
            non_na = sample_s.dropna()
            mode_val = str(non_na.mode().iloc[0]) if len(non_na) > 0 else str(fb.get(col, "Unknown"))
            cols_dict[col] = s.fillna(mode_val).astype(str)

    return pd.DataFrame(cols_dict, index=df.index), missing_cols


def train_and_evaluate_dataset(
    df_raw: pd.DataFrame,
    fallback_defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train all 13 models, compute metrics, EDA, Data Info, and benchmarks dynamically."""
    if TARGET_COL not in df_raw.columns:
        raise ValueError("Dataset must contain an 'Attrition' column to train supervised models.")

    norm_target = normalize_attrition_series(df_raw[TARGET_COL])
    valid_mask = norm_target.isin(["Yes", "No"])
    if bool(valid_mask.all()):
        df = df_raw
        if not df[TARGET_COL].equals(norm_target):
            df = df_raw.copy()
            df[TARGET_COL] = norm_target
    else:
        df = df_raw.loc[valid_mask].copy()
        df[TARGET_COL] = norm_target.loc[valid_mask]

    if len(df) < 20:
        raise ValueError("At least 20 labeled rows are required to train and evaluate the 13 models.")

    y = (df[TARGET_COL] == "Yes").to_numpy(dtype=np.uint8)
    unique_classes, counts = np.unique(y, return_counts=True)
    if len(unique_classes) < 2 or counts.min() < 2:
        raise ValueError("Both 'Yes' and 'No' Attrition classes (at least 2 samples each) are required.")

    work, missing_cols = align_model_dataframe(df, fallback_defaults)
    X = work[ALL_MODEL_FEATURES]

    # For large datasets (>3,500 rows), run 13-model benchmark on a stratified 3,500-row slice
    # so O(n^2) learners like RBF-SVC finish cleanly while keeping full-dataset EDA and scoring.
    if len(X) > 3500:
        X_bench, _, y_bench, _ = train_test_split(X, y, train_size=3500, stratify=y, random_state=42)
    else:
        X_bench, y_bench = X, y

    X_train, X_test, y_train, y_test = train_test_split(
        X_bench, y_bench, test_size=0.20, stratify=y_bench, random_state=42
    )

    metrics_list: list[dict[str, Any]] = []
    trained_pipelines: dict[str, Pipeline] = {}

    for name, model_type, estimator in get_13_models():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])
        pipe.fit(X_train, y_train)
        res = evaluate_model(name, model_type, pipe, X_test, y_test)
        metrics_list.append(res)
        trained_pipelines[name] = pipe

    metrics_list.sort(key=lambda m: (m["roc_auc"], m["f1_score"]), reverse=True)
    best_cls = next(m for m in metrics_list if m["type"] == "Classification")
    best_model_name = best_cls["model"]

    best_estimator = dict((n, est) for n, _, est in get_13_models())[best_model_name]
    prod_pipeline = Pipeline([("preprocessor", build_preprocessor()), ("model", best_estimator)])
    if len(X) > 6000 and best_model_name in ("Support Vector Classifier (SVC)", "K-Nearest Neighbors (KNN)"):
        X_fit, _, y_fit, _ = train_test_split(X, y, train_size=4000, stratify=y, random_state=42)
        prod_pipeline.fit(X_fit, y_fit)
    elif len(X) > 10_000:
        X_fit, _, y_fit, _ = train_test_split(X, y, train_size=10_000, stratify=y, random_state=42)
        prod_pipeline.fit(X_fit, y_fit)
    else:
        prod_pipeline.fit(X, y)

    lr_prod = Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("model", LogisticRegression(max_iter=1500, class_weight="balanced", C=0.8, random_state=42)),
        ]
    )
    if len(X) > 50_000:
        X_lr, _, y_lr, _ = train_test_split(X, y, train_size=50_000, stratify=y, random_state=42)
        lr_prod.fit(X_lr, y_lr)
    else:
        lr_prod.fit(X, y)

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

    benchmarks = compute_benchmarks_and_defaults(work, fallback_defaults)
    data_info = compute_data_info(df)
    eda_payload = compute_eda_payload(df)

    metrics_data = {
        "best_model_name": best_model_name,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "models": metrics_list,
        "top_feature_importances": top_feats,
    }

    return {
        "best_model_name": best_model_name,
        "best_pipeline": prod_pipeline,
        "lr_pipeline": lr_prod,
        "metrics_data": metrics_data,
        "benchmarks": benchmarks,
        "data_info": data_info,
        "eda": eda_payload,
        "missing_columns_filled": missing_cols,
        "cleaned_df": df,
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    bundle = train_and_evaluate_dataset(df)

    for res in bundle["metrics_data"]["models"]:
        print(
            f"[{res['type']:14s}] {res['model']:34s} | Acc={res['accuracy']:.4f} | "
            f"F1={res['f1_score']:.4f} | ROC-AUC={res['roc_auc']:.4f} | RMSE={res['rmse']:.4f}"
        )

    joblib.dump(
        {"model_name": bundle["best_model_name"], "pipeline": bundle["best_pipeline"]},
        MODELS_DIR / "best_model.joblib",
    )
    joblib.dump(bundle["lr_pipeline"], MODELS_DIR / "calibrated_lr.joblib")

    with open(MODELS_DIR / "all_models_metrics.json", "w", encoding="utf-8") as f:
        json.dump(bundle["metrics_data"], f, indent=2)

    with open(MODELS_DIR / "benchmarks.json", "w", encoding="utf-8") as f:
        json.dump(bundle["benchmarks"], f, indent=2)

    with open(MODELS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump({"data_info": bundle["data_info"], "eda": bundle["eda"]}, f, indent=2)

    # Generate two sample Excel sheets:
    # 1) sample_employees.xlsx (450 labeled rows - dynamically retrains 13 models + EDA + Top 10!)
    # 2) sample_employees_unlabeled.xlsx (60 unlabeled rows - pure scoring mode)
    sample_yes = df[df[TARGET_COL] == "Yes"].sample(n=100, random_state=7)
    sample_no = df[df[TARGET_COL] == "No"].sample(n=350, random_state=7)
    sample_labeled = pd.concat([sample_yes, sample_no]).sample(frac=1.0, random_state=7)
    sample_labeled.to_excel(SAMPLE_EXCEL_PATH, index=False)

    unlabeled_df = sample_labeled.sample(n=60, random_state=42).drop(columns=[TARGET_COL])
    unlabeled_df.to_excel(DATA_PATH.parent / "sample_employees_unlabeled.xlsx", index=False)

    print(
        f"\nSaved best model ({bundle['best_model_name']}), metrics JSON, EDA summary, "
        f"{SAMPLE_EXCEL_PATH}, and sample_employees_unlabeled.xlsx"
    )


if __name__ == "__main__":
    main()
