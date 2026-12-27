"""ML training pipeline: 10 calibrated Attrition classifiers + 3 MonthlyIncome regressors.

Key design guarantees:
- Binary Attrition classification excludes all regression models and excludes
  sensitive attributes (Gender, MaritalStatus).
- Classification decision thresholds are tuned strictly via out-of-fold CV on
  the training split (no test leakage).
- The winning classifier is wrapped in CalibratedClassifierCV(method="sigmoid")
  so predicted percentages are true calibrated probabilities (no arbitrary blending).
- Regression models predict continuous MonthlyIncome for skills-vs-pay valuation.
- Evaluation includes Brier Score, PR-AUC, Precision@10, ROC-AUC, F1, Accuracy,
  Precision, Recall, and Specificity (plus R2, MAE, RMSE, MAPE for salary models).
"""

from __future__ import annotations

import json
import os
import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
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
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.constants import (
    ALL_MODEL_FEATURES,
    ARTIFACTS_DIR,
    BENCHMARKS_PATH,
    BEST_MODEL_PATH,
    CATEGORICAL_FEATURES,
    DEFAULT_CSV_PATH,
    EDA_SUMMARY_PATH,
    ID_COL,
    INCOME_MODEL_FEATURES,
    INCOME_NUMERIC_FEATURES,
    METRICS_JSON_PATH,
    NUMERIC_FEATURES,
    ORDINAL_LABELS,
    TARGET_COL,
    TARGET_INCOME_COL,
)
from src.eda_utils import compute_data_info, compute_eda_payload


MAX_BENCHMARK_ROWS = 3500
MAX_LARGE_BENCHMARK_ROWS = 2200
MAX_OOF_FULL_ROWS = 25000
MAX_PRODUCTION_TRAIN_ROWS = 6000
LARGE_SCORE_CHUNK = 50000


def build_preprocessor(
    numeric_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
) -> ColumnTransformer:
    """Create preprocessing transformer with dense OneHotEncoder output."""
    num_cols = list(NUMERIC_FEATURES if numeric_cols is None else numeric_cols)
    cat_cols = list(CATEGORICAL_FEATURES if categorical_cols is None else categorical_cols)
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )


def get_10_classifiers() -> list[tuple[str, str, Any]]:
    """Return the 10 classification estimators for binary Attrition prediction."""
    return [
        (
            "Logistic Regression",
            "Classification",
            LogisticRegression(max_iter=2000, solver="lbfgs", random_state=42),
        ),
        (
            "Random Forest Classifier",
            "Classification",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=2,
                n_jobs=2,
                random_state=42,
            ),
        ),
        (
            "Extra Trees Classifier",
            "Classification",
            ExtraTreesClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=2,
                n_jobs=2,
                random_state=42,
            ),
        ),
        (
            "Gradient Boosting Classifier",
            "Classification",
            GradientBoostingClassifier(
                n_estimators=150,
                learning_rate=0.06,
                max_depth=3,
                random_state=42,
            ),
        ),
        (
            "AdaBoost Classifier",
            "Classification",
            AdaBoostClassifier(n_estimators=120, learning_rate=0.5, random_state=42),
        ),
        (
            "Decision Tree Classifier",
            "Classification",
            DecisionTreeClassifier(max_depth=6, min_samples_leaf=5, random_state=42),
        ),
        (
            "Support Vector Classifier (SVC)",
            "Classification",
            SVC(C=1.5, kernel="rbf", probability=True, random_state=42),
        ),
        (
            "K-Nearest Neighbors (KNN)",
            "Classification",
            KNeighborsClassifier(n_neighbors=11, weights="distance"),
        ),
        (
            "Gaussian Naive Bayes",
            "Classification",
            GaussianNB(),
        ),
        (
            "XGBoost Classifier",
            "Classification",
            XGBClassifier(
                n_estimators=180,
                max_depth=4,
                learning_rate=0.06,
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="logloss",
                n_jobs=2,
                random_state=42,
            ),
        ),
    ]


def get_3_income_regressors() -> list[tuple[str, str, Any]]:
    """Return the 3 continuous regression models predicting MonthlyIncome."""
    return [
        ("Linear Regression", "Regression", LinearRegression()),
        ("Ridge Regression", "Regression", Ridge(alpha=10.0, random_state=42)),
        (
            "Random Forest Regressor",
            "Regression",
            RandomForestRegressor(n_estimators=160, max_depth=12, n_jobs=2, random_state=42),
        ),
    ]


def get_13_models() -> list[tuple[str, str, Any]]:
    """Backwards-compatible registry returning the 10 Attrition classifiers + 3 Salary regressors."""
    return get_10_classifiers() + get_3_income_regressors()


def tune_threshold_from_probs(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select probability threshold maximizing F1 on out-of-fold training probabilities."""
    best_t = 0.50
    best_f1 = -1.0
    candidates = np.linspace(0.20, 0.75, 56)
    for t in candidates:
        preds = (y_prob >= t).astype(int)
        if preds.sum() == 0:
            continue
        score = float(f1_score(y_true, preds, zero_division=0))
        if score > best_f1 + 1e-9 or (abs(score - best_f1) <= 1e-9 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_f1 = score
            best_t = float(t)
    return round(best_t, 4)


def compute_precision_at_k(y_true: np.ndarray, y_prob: np.ndarray, k: int = 10) -> float:
    """Precision among the top-k highest predicted attrition risks."""
    if len(y_true) == 0:
        return 0.0
    top_k = min(k, len(y_true))
    order = np.argsort(-y_prob)[:top_k]
    return round(float(np.mean(y_true[order])), 4)


def evaluate_classifier(
    name: str,
    model_type: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
    calibrated: bool = False,
) -> dict[str, Any]:
    """Compute classification discrimination, thresholded performance, calibration, and ranking metrics."""
    y_prob = np.clip(y_prob.astype(float), 0.0, 1.0)
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    has_two_classes = len(np.unique(y_true)) >= 2
    roc_val = float(roc_auc_score(y_true, y_prob)) if has_two_classes else 0.5
    pr_val = float(average_precision_score(y_true, y_prob)) if has_two_classes else float(np.mean(y_true))
    brier_val = float(brier_score_loss(y_true, y_prob))
    p_at_10 = compute_precision_at_k(y_true, y_prob, k=10)

    if has_two_classes:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        if len(fpr) > 55:
            idx = np.linspace(0, len(fpr) - 1, 55, dtype=int)
            fpr = fpr[idx]
            tpr = tpr[idx]
        roc_curve_pts = {
            "fpr": [round(float(x), 4) for x in fpr],
            "tpr": [round(float(y), 4) for y in tpr],
        }
    else:
        roc_curve_pts = {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0]}

    return {
        "model": name,
        "model_name": name,
        "type": model_type,
        "model_type": model_type,
        "target_task": "Attrition (Binary)",
        "calibrated": bool(calibrated),
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(float(specificity), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(roc_val, 4),
        "pr_auc": round(pr_val, 4),
        "brier_score": round(brier_val, 4),
        "precision_at_10": round(p_at_10, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "roc_curve": roc_curve_pts,
    }


def evaluate_regressor(
    name: str,
    model_type: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute regression metrics for continuous MonthlyIncome valuation."""
    y_true = y_true.astype(float)
    y_pred = np.maximum(y_pred.astype(float), 0.0)
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else 0.0
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    safe_true = np.maximum(y_true, 1.0)
    mape = float(mean_absolute_percentage_error(safe_true, y_pred) * 100.0)
    return {
        "model": name,
        "model_name": name,
        "type": model_type,
        "model_type": model_type,
        "target_task": "MonthlyIncome ($)",
        "r2_score": round(r2, 4),
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape_pct": round(mape, 2),
    }


def compute_benchmarks_and_defaults(df: pd.DataFrame) -> dict[str, Any]:
    """Compute dynamic role/education pay medians, numeric ranges, categorical options, and defaults."""
    defaults: dict[str, Any] = {}
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            med = float(pd.to_numeric(df[col], errors="coerce").median())
            defaults[col] = int(round(med)) if np.isfinite(med) else 0
        else:
            defaults[col] = 0
    for col in CATEGORICAL_FEATURES:
        if col in df.columns and not df[col].dropna().empty:
            defaults[col] = str(df[col].mode().iloc[0])
        else:
            defaults[col] = ""

    role_level_medians: dict[str, float] = {}
    if {"JobRole", "JobLevel", "MonthlyIncome"}.issubset(df.columns):
        for (role, level), grp in df.groupby(["JobRole", "JobLevel"]):
            role_level_medians[f"{role}|{int(level)}"] = round(float(grp["MonthlyIncome"].median()), 2)

    role_medians = (
        {str(k): round(float(v), 2) for k, v in df.groupby("JobRole")["MonthlyIncome"].median().to_dict().items()}
        if {"JobRole", "MonthlyIncome"}.issubset(df.columns)
        else {}
    )
    edu_medians = (
        {str(int(k)): round(float(v), 2) for k, v in df.groupby("Education")["MonthlyIncome"].median().to_dict().items()}
        if {"Education", "MonthlyIncome"}.issubset(df.columns)
        else {}
    )

    categorical_options = {
        col: sorted(df[col].dropna().astype(str).unique().tolist()) if col in df.columns else []
        for col in CATEGORICAL_FEATURES
    }

    numeric_ranges: dict[str, dict[str, float]] = {}
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            col_num = pd.to_numeric(df[col], errors="coerce").dropna()
            if not col_num.empty:
                numeric_ranges[col] = {
                    "min": float(col_num.min()),
                    "max": float(col_num.max()),
                    "median": float(col_num.median()),
                }
                continue
        numeric_ranges[col] = {"min": 0.0, "max": 100.0, "median": 0.0}

    return {
        "defaults": defaults,
        "role_level_median_income": role_level_medians,
        "role_median_income": role_medians,
        "education_median_income": edu_medians,
        "categorical_options": categorical_options,
        "numeric_ranges": numeric_ranges,
        "global_median_income": round(float(df["MonthlyIncome"].median()), 2) if "MonthlyIncome" in df.columns else 5000.0,
    }


def normalize_attrition_series(series: pd.Series) -> pd.Series:
    """Normalize Yes/No, 1/0, True/False values in Attrition column."""
    mapping = {
        "yes": "Yes",
        "1": "Yes",
        "1.0": "Yes",
        "true": "Yes",
        "no": "No",
        "0": "No",
        "0.0": "No",
        "false": "No",
    }
    return series.astype(str).str.strip().str.lower().map(mapping).fillna(series.astype(str).str.strip())


def align_model_dataframe(df_raw: pd.DataFrame, fallback_defaults: dict[str, Any] | None = None) -> tuple[pd.DataFrame, bool]:
    """Ensure uploaded DataFrame has required model columns, clean types, and normalized Attrition."""
    df = df_raw.copy()
    df.columns = [str(c).strip() for c in df.columns]

    has_target = TARGET_COL in df.columns and df[TARGET_COL].notna().any()
    if has_target:
        df[TARGET_COL] = normalize_attrition_series(df[TARGET_COL])

    if ID_COL not in df.columns:
        df[ID_COL] = np.arange(1, len(df) + 1)

    if fallback_defaults is None:
        base_df = pd.read_csv(DEFAULT_CSV_PATH)
        fallback_defaults = {
            c: (int(round(base_df[c].median())) if c in NUMERIC_FEATURES else str(base_df[c].mode().iloc[0]))
            for c in ALL_MODEL_FEATURES
            if c in base_df.columns
        }

    for col in ALL_MODEL_FEATURES:
        if col not in df.columns:
            df[col] = fallback_defaults[col]
        elif col in NUMERIC_FEATURES:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(fallback_defaults[col])
        else:
            df[col] = df[col].fillna(fallback_defaults[col]).astype(str)

    return df, has_target


def _fit_calibrated_classifier(
    base_estimator: Any,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_folds: int,
    raw_oof_train_probs: np.ndarray,
) -> tuple[CalibratedClassifierCV, np.ndarray]:
    """Wrap an unfitted estimator pipeline inside CalibratedClassifierCV(method='sigmoid').

    Derives calibrated training OOF probabilities directly from raw_oof_train_probs via
    out-of-fold Platt scaling so threshold tuning stays leak-free without nested CV slowdowns.
    """
    base_pipe = Pipeline(
        [
            ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("model", clone(base_estimator)),
        ]
    )
    splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    cal = CalibratedClassifierCV(estimator=base_pipe, method="sigmoid", cv=splitter)
    cal.fit(X_train, y_train)

    oof_cal_probs = cross_val_predict(
        LogisticRegression(C=1e6, solver="lbfgs"),
        raw_oof_train_probs.reshape(-1, 1),
        y_train,
        cv=splitter,
        method="predict_proba",
    )[:, 1]
    return cal, oof_cal_probs


def compute_oof_active_probabilities(
    cleaned_df: pd.DataFrame,
    best_estimator: Any,
) -> tuple[np.ndarray, CalibratedClassifierCV, dict[str, Any]]:
    """Compute leak-free out-of-fold calibrated probabilities across labeled rows.

    Returns (full_oof_probs, production_calibrated_pipeline, oof_metadata).
    """
    n_total = len(cleaned_df)
    y_full = (cleaned_df[TARGET_COL].astype(str) == "Yes").astype(int).to_numpy()
    X_full = cleaned_df[ALL_MODEL_FEATURES]

    if n_total <= MAX_OOF_FULL_ROWS:
        min_cls = max(2, int(min(y_full.sum(), (1 - y_full).sum())))
        n_oof_splits = max(2, min(5, min_cls))
        splitter = StratifiedKFold(n_splits=n_oof_splits, shuffle=True, random_state=42)
        oof_probs = np.zeros(n_total, dtype=float)
        inner_cv = 2

        for tr_idx, va_idx in splitter.split(X_full, y_full):
            fold_pipe = Pipeline(
                [
                    ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
                    ("model", clone(best_estimator)),
                ]
            )
            cal_fold = CalibratedClassifierCV(estimator=fold_pipe, method="sigmoid", cv=inner_cv)
            cal_fold.fit(X_full.iloc[tr_idx], y_full[tr_idx])
            oof_probs[va_idx] = cal_fold.predict_proba(X_full.iloc[va_idx])[:, 1]

        prod_pipe = Pipeline(
            [
                ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
                ("model", clone(best_estimator)),
            ]
        )
        prod_cal = CalibratedClassifierCV(estimator=prod_pipe, method="sigmoid", cv=min(3, min_cls))
        prod_cal.fit(X_full, y_full)
        meta = {
            "scoring_mode": f"{n_oof_splits}-fold Out-of-Fold Calibrated CV",
            "in_sample_leakage": False,
        }
        return np.clip(oof_probs, 0.005, 0.995), prod_cal, meta

    # Large dataset (>25k rows): hold out stratified training slice & score it OOF; score rest in 50k vectorized batches.
    est_name = type(best_estimator).__name__
    is_heavy_kernel = est_name in ("SVC", "KNeighborsClassifier")
    prod_rows = min(2500 if is_heavy_kernel else MAX_PRODUCTION_TRAIN_ROWS, n_total - 10)

    all_idx = np.arange(n_total)
    sample_idx, rest_idx = train_test_split(
        all_idx, train_size=prod_rows, stratify=y_full, random_state=42
    )
    X_sub = X_full.iloc[sample_idx]
    y_sub = y_full[sample_idx]
    min_cls = max(2, int(min(y_sub.sum(), (1 - y_sub).sum())))
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros(n_total, dtype=float)
    inner_cv = 2

    # Pre-transform X_sub once cleanly per outer fold / chunk scorer
    shared_pre = build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    X_sub_arr = shared_pre.fit_transform(X_sub).astype(np.float32)

    for tr_local, va_local in splitter.split(X_sub_arr, y_sub):
        cal_fold = CalibratedClassifierCV(estimator=clone(best_estimator), method="sigmoid", cv=inner_cv)
        cal_fold.fit(X_sub_arr[tr_local], y_sub[tr_local])
        oof_probs[sample_idx[va_local]] = cal_fold.predict_proba(X_sub_arr[va_local])[:, 1]

    # Single vectorized preprocessor + CalibratedClassifierCV for ultra-fast 50k-row chunk inference
    fast_cal = CalibratedClassifierCV(estimator=clone(best_estimator), method="sigmoid", cv=min(3, min_cls))
    fast_cal.fit(X_sub_arr, y_sub)

    for start in range(0, len(rest_idx), LARGE_SCORE_CHUNK):
        batch_ids = rest_idx[start : start + LARGE_SCORE_CHUNK]
        X_batch = shared_pre.transform(X_full.iloc[batch_ids]).astype(np.float32)
        oof_probs[batch_ids] = fast_cal.predict_proba(X_batch)[:, 1]

    # Canonical sklearn CalibratedClassifierCV Pipeline for single-profile Tab 2 simulation & export compatibility
    prod_pipe = Pipeline(
        [
            ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("model", clone(best_estimator)),
        ]
    )
    prod_cal = CalibratedClassifierCV(estimator=prod_pipe, method="sigmoid", cv=min(3, min_cls))
    prod_cal.fit(X_sub, y_sub)

    meta = {
        "scoring_mode": f"5-fold OOF ({prod_rows:,}-row slice) + Held-Out Out-of-Sample Scoring",
        "in_sample_leakage": False,
    }
    return np.clip(oof_probs, 0.005, 0.995), prod_cal, meta


def train_and_evaluate_dataset(
    df_raw: pd.DataFrame,
    fallback_defaults: dict[str, Any] | None = None,
    already_aligned: bool = False,
) -> dict[str, Any]:
    """Train 10 Attrition classifiers + 3 MonthlyIncome regressors, calibrate champion, and compute OOF scores."""
    warnings.filterwarnings("ignore", category=UserWarning)
    if already_aligned and TARGET_COL in df_raw.columns:
        cleaned_df = df_raw
        has_target = True
    else:
        cleaned_df, has_target = align_model_dataframe(df_raw, fallback_defaults=fallback_defaults)
    if not has_target:
        raise ValueError("Target column 'Attrition' is required to train and evaluate models.")

    y_all = (cleaned_df[TARGET_COL] == "Yes").astype(int).to_numpy()
    if len(np.unique(y_all)) < 2:
        raise ValueError("Uploaded dataset must include both 'Yes' and 'No' values in Attrition.")
    if len(cleaned_df) < 10:
        raise ValueError("At least 10 labeled rows are required to train and evaluate models.")

    # Stratified sample for comparative benchmarking (2,200 rows at >25k scale to keep CV responsive)
    bench_cap = MAX_LARGE_BENCHMARK_ROWS if len(cleaned_df) > MAX_OOF_FULL_ROWS else MAX_BENCHMARK_ROWS
    if len(cleaned_df) > bench_cap:
        train_slice, _ = train_test_split(
            cleaned_df, train_size=bench_cap, stratify=y_all, random_state=42
        )
        work_df = train_slice.reset_index(drop=True)
    else:
        work_df = cleaned_df

    X_cls = work_df[ALL_MODEL_FEATURES]
    y_cls = (work_df[TARGET_COL] == "Yes").astype(int).to_numpy()
    X_inc = work_df[INCOME_MODEL_FEATURES]
    y_inc = pd.to_numeric(work_df[TARGET_INCOME_COL], errors="coerce").to_numpy(dtype=float)

    n_rows = len(work_df)
    idx_all = np.arange(n_rows)
    test_frac = 0.25 if n_rows < 30 else 0.20
    idx_train, idx_test = train_test_split(
        idx_all, test_size=test_frac, random_state=42, stratify=y_cls
    )

    X_train_cls, X_test_cls = X_cls.iloc[idx_train], X_cls.iloc[idx_test]
    y_train_cls, y_test_cls = y_cls[idx_train], y_cls[idx_test]

    min_train_cls = max(2, int(min(y_train_cls.sum(), (1 - y_train_cls).sum())))
    cv_folds = max(2, min(3, min_train_cls))
    cv_splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

    # Pre-transform train/test feature matrices once across all 10 classifiers
    bench_pre = build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    X_tr_arr = bench_pre.fit_transform(X_train_cls).astype(np.float32)
    X_te_arr = bench_pre.transform(X_test_cls).astype(np.float32)

    # Task A: 10 Attrition Classifiers (with leak-free OOF threshold tuning on X_train)
    cls_metrics_list: list[dict[str, Any]] = []
    trained_estimators: dict[str, Any] = {}
    raw_oof_map: dict[str, np.ndarray] = {}

    for name, model_type, estimator in get_10_classifiers():
        est_clone = clone(estimator)
        oof_train_probs = cross_val_predict(
            est_clone, X_tr_arr, y_train_cls, cv=cv_splitter, method="predict_proba", n_jobs=1
        )[:, 1]
        tuned_t = tune_threshold_from_probs(y_train_cls, oof_train_probs)

        fitted_est = clone(estimator)
        fitted_est.fit(X_tr_arr, y_train_cls)
        y_test_prob = fitted_est.predict_proba(X_te_arr)[:, 1]

        cls_metrics_list.append(
            evaluate_classifier(
                name=name,
                model_type=model_type,
                y_true=y_test_cls,
                y_prob=y_test_prob,
                threshold=tuned_t,
                calibrated=False,
            )
        )
        trained_estimators[name] = estimator
        raw_oof_map[name] = oof_train_probs

    cls_metrics_list.sort(
        key=lambda m: (m["roc_auc"], m["pr_auc"], m["f1_score"]),
        reverse=True,
    )

    # Calibrate winning classifier via CalibratedClassifierCV(method='sigmoid') and re-evaluate on X_test
    best_model_name = cls_metrics_list[0]["model_name"]
    best_raw_est = trained_estimators[best_model_name]
    cal_eval_pipe, oof_cal_train_probs = _fit_calibrated_classifier(
        best_raw_est, X_train_cls, y_train_cls, cv_folds=cv_folds, raw_oof_train_probs=raw_oof_map[best_model_name]
    )
    best_tuned_threshold = tune_threshold_from_probs(y_train_cls, oof_cal_train_probs)
    y_test_cal_prob = cal_eval_pipe.predict_proba(X_test_cls)[:, 1]
    calibrated_winner_metrics = evaluate_classifier(
        name=best_model_name,
        model_type="Classification",
        y_true=y_test_cls,
        y_prob=y_test_cal_prob,
        threshold=best_tuned_threshold,
        calibrated=True,
    )
    cls_metrics_list[0] = calibrated_winner_metrics

    # Task B: 3 Continuous Regressors predicting MonthlyIncome
    X_train_inc, X_test_inc = X_inc.iloc[idx_train], X_inc.iloc[idx_test]
    y_train_inc, y_test_inc = y_inc[idx_train], y_inc[idx_test]

    reg_metrics_list: list[dict[str, Any]] = []
    trained_reg_estimators: dict[str, Any] = {}
    for name, model_type, reg_est in get_3_income_regressors():
        reg_pipe = Pipeline(
            [
                ("preprocessor", build_preprocessor(INCOME_NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
                ("model", clone(reg_est)),
            ]
        )
        reg_pipe.fit(X_train_inc, y_train_inc)
        y_pred_inc = reg_pipe.predict(X_test_inc)
        reg_metrics_list.append(evaluate_regressor(name, model_type, y_test_inc, y_pred_inc))
        trained_reg_estimators[name] = reg_est

    reg_metrics_list.sort(key=lambda m: (m["r2_score"], -m["rmse"]), reverse=True)
    best_income_model_name = reg_metrics_list[0]["model_name"]
    income_pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor(INCOME_NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("model", clone(trained_reg_estimators[best_income_model_name])),
        ]
    )
    income_pipeline.fit(
        cleaned_df[INCOME_MODEL_FEATURES].iloc[:MAX_PRODUCTION_TRAIN_ROWS],
        pd.to_numeric(cleaned_df[TARGET_INCOME_COL].iloc[:MAX_PRODUCTION_TRAIN_ROWS], errors="coerce").to_numpy(dtype=float),
    )

    # Leak-free OOF probabilities across full dataset + production calibrated classifier
    oof_probs, best_pipeline, oof_meta = compute_oof_active_probabilities(cleaned_df, best_raw_est)

    benchmarks = compute_benchmarks_and_defaults(cleaned_df)
    data_info = compute_data_info(cleaned_df)
    eda_payload = compute_eda_payload(cleaned_df)
    eda_summary = {"data_info": data_info, "eda": eda_payload}

    best_f1_cls = max(cls_metrics_list, key=lambda x: x["f1_score"])
    best_reg = reg_metrics_list[0]

    models_report = {
        "best_model": best_model_name,
        "best_roc_auc": cls_metrics_list[0]["roc_auc"],
        "best_pr_auc": cls_metrics_list[0]["pr_auc"],
        "best_brier_score": cls_metrics_list[0]["brier_score"],
        "best_precision_at_10": cls_metrics_list[0]["precision_at_10"],
        "best_threshold": best_tuned_threshold,
        "calibrated": True,
        "calibration_method": "Platt Sigmoid (CalibratedClassifierCV)",
        "best_f1_model": best_f1_cls["model_name"],
        "best_f1_score": best_f1_cls["f1_score"],
        "best_regression_model": best_reg["model_name"],
        "best_regression_r2": best_reg["r2_score"],
        "best_regression_mae": best_reg["mae"],
        "best_regression_rmse": best_reg["rmse"],
        "scoring_mode": oof_meta["scoring_mode"],
        "dataset_rows": int(len(cleaned_df)),
        "train_size": int(len(X_train_cls)),
        "test_size": int(len(X_test_cls)),
        "train_rows": int(len(X_train_cls)),
        "test_rows": int(len(X_test_cls)),
        "models": cls_metrics_list,
        "regression_models": reg_metrics_list,
    }

    return {
        "cleaned_df": cleaned_df,
        "best_model_name": best_model_name,
        "best_pipeline": best_pipeline,
        "decision_threshold": best_tuned_threshold,
        "best_income_model_name": best_income_model_name,
        "income_pipeline": income_pipeline,
        "oof_probs": oof_probs,
        "models_report": models_report,
        "benchmarks": benchmarks,
        "eda_summary": eda_summary,
    }


def main() -> None:
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    df_raw = pd.read_csv(DEFAULT_CSV_PATH)
    result = train_and_evaluate_dataset(df_raw)

    best_bundle = {
        "model_name": result["best_model_name"],
        "pipeline": result["best_pipeline"],
        "decision_threshold": result["decision_threshold"],
        "income_model_name": result["best_income_model_name"],
        "income_pipeline": result["income_pipeline"],
        "baseline_oof_probs": result["oof_probs"].astype(np.float32),
        "calibrated": True,
        "calibration_method": "CalibratedClassifierCV (sigmoid)",
        "feature_columns": ALL_MODEL_FEATURES,
        "income_feature_columns": INCOME_MODEL_FEATURES,
    }
    joblib.dump(best_bundle, BEST_MODEL_PATH)

    # Remove legacy uncalibrated blend artifact if present on disk
    legacy_lr_path = ARTIFACTS_DIR / "calibrated_lr.joblib"
    if legacy_lr_path.exists():
        legacy_lr_path.unlink()

    with open(METRICS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(result["models_report"], f, indent=2)

    with open(BENCHMARKS_PATH, "w", encoding="utf-8") as f:
        json.dump(result["benchmarks"], f, indent=2)

    with open(EDA_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(result["eda_summary"], f, indent=2)

    print("=" * 72)
    print(
        f"Best Calibrated Attrition Classifier: {result['best_model_name']} "
        f"(ROC-AUC={result['models_report']['best_roc_auc']:.4f}, "
        f"PR-AUC={result['models_report']['best_pr_auc']:.4f}, "
        f"Brier={result['models_report']['best_brier_score']:.4f}, "
        f"F1={result['models_report']['models'][0]['f1_score']:.4f} @ thr={result['decision_threshold']:.2f})"
    )
    print(
        f"Best Salary Valuation Regressor:     {result['best_income_model_name']} "
        f"(R2={result['models_report']['best_regression_r2']:.4f}, "
        f"RMSE=${result['models_report']['best_regression_rmse']:.2f})"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
