"""Tests covering ML calibration, task separation, threshold tuning, OOF Top 10, and bias removal."""

from __future__ import annotations

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV

from src.constants import ALL_MODEL_FEATURES, BEST_MODEL_PATH, CATEGORICAL_FEATURES, INCOME_MODEL_FEATURES
from src.reason_engine import analyze_reasons
from src.service import load_baseline_state, predict_employee_profile, process_uploaded_dataframe
from src.train_models import train_and_evaluate_dataset
from tests.conftest import make_valid_hr_df


def test_sensitive_attributes_excluded_from_features_and_reasons() -> None:
    for sensitive in ("Gender", "MaritalStatus"):
        assert sensitive not in CATEGORICAL_FEATURES
        assert sensitive not in ALL_MODEL_FEATURES
        assert sensitive not in INCOME_MODEL_FEATURES

    baseline = load_baseline_state()
    base_attrs = dict(baseline["benchmarks"]["defaults"])

    res_a = predict_employee_profile(baseline, {**base_attrs, "Gender": "Female", "MaritalStatus": "Single"})
    res_b = predict_employee_profile(baseline, {**base_attrs, "Gender": "Male", "MaritalStatus": "Married"})
    assert res_a["attrition_risk_pct"] == res_b["attrition_risk_pct"]
    assert res_a["risk_reasons"] == res_b["risk_reasons"]

    # Direct reason engine check
    r1 = analyze_reasons({**base_attrs, "Age": 24, "MaritalStatus": "Single"}, baseline["benchmarks"], 0.25)
    assert all("Single" not in item["title"] for item in r1["risk_reasons"])


def test_calibrated_classifier_and_task_separation() -> None:
    df = make_valid_hr_df(n_rows=60, seed=19)
    result = train_and_evaluate_dataset(df)

    # Winning pipeline must be CalibratedClassifierCV, not uncalibrated 0.55/0.45 blend
    assert isinstance(result["best_pipeline"], CalibratedClassifierCV)
    assert 0.20 <= result["decision_threshold"] <= 0.75

    report = result["models_report"]
    cls_names = {m["model_name"] for m in report["models"]}
    reg_names = {r["model_name"] for r in report["regression_models"]}

    assert len(report["models"]) == 10
    assert len(report["regression_models"]) == 3
    # Regressors must NEVER appear inside binary Attrition classifiers
    assert "Linear Regression" not in cls_names
    assert "Ridge Regression" not in cls_names
    assert "Random Forest Regressor" not in cls_names
    assert reg_names == {"Linear Regression", "Ridge Regression", "Random Forest Regressor"}

    # Check new calibration, PR-AUC, Precision@10 metrics
    for m in report["models"]:
        assert 0.0 <= m["brier_score"] <= 1.0
        assert 0.0 <= m["pr_auc"] <= 1.0
        assert 0.0 <= m["precision_at_10"] <= 1.0
        assert 0.20 <= m["threshold"] <= 0.75
    assert report["models"][0]["calibrated"] is True

    # Continuous salary regression metrics present
    for r in report["regression_models"]:
        assert r["target_task"] == "MonthlyIncome ($)"
        assert r["mae"] >= 0.0
        assert r["rmse"] >= 0.0
        assert "mape_pct" in r


def test_oof_top10_excludes_already_departed_employees() -> None:
    baseline = load_baseline_state()
    df_sample = pd.read_excel("data/sample_employees.xlsx", engine="openpyxl")
    new_state, note = process_uploaded_dataframe(df_sample, "sample_employees.xlsx", baseline)

    assert new_state["retrained"] is True
    assert new_state["excluded_attrited_count"] > 0
    assert "Out-of-Fold" in new_state["models_report"]["scoring_mode"]
    assert len(new_state["top_10"]) == 10
    for item in new_state["top_10"]:
        assert item["actual_attrition"] != "Yes"
        assert 0.0 < item["attrition_risk_pct"] < 100.0
        assert item["expected_income"] > 0


def test_best_model_artifact_contains_no_legacy_blend() -> None:
    import joblib

    bundle = joblib.load(BEST_MODEL_PATH)
    assert bundle.get("calibrated") is True
    assert isinstance(bundle["pipeline"], CalibratedClassifierCV)
    assert bundle.get("income_pipeline") is not None
