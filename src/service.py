"""Shared Python intelligence service used identically by FastAPI and Gradio runtimes."""

from __future__ import annotations

import io
import json
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.constants import (
    ALL_MODEL_FEATURES,
    BENCHMARKS_PATH,
    BEST_MODEL_PATH,
    CATEGORICAL_FEATURES,
    DEFAULT_CSV_PATH,
    EDA_SUMMARY_PATH,
    ID_COL,
    INCOME_MODEL_FEATURES,
    METRICS_JSON_PATH,
    NUMERIC_FEATURES,
    ORDINAL_LABELS,
    SENSITIVE_EXCLUDED_COLS,
    TARGET_COL,
)
from src.eda_utils import compute_data_info, compute_eda_payload
from src.reason_engine import analyze_reasons, prepare_feature_frame
from src.train_models import (
    align_model_dataframe,
    compute_benchmarks_and_defaults,
    train_and_evaluate_dataset,
)
from src.validation import DatasetValidationError, validate_hr_dataframe


LARGE_SCORE_THRESHOLD = 10000
CHUNK_SIZE = 50000


def load_baseline_state() -> dict[str, Any]:
    """Load precomputed calibrated baseline bundle, metrics, benchmarks, and dataset."""
    try:
        best_bundle = joblib.load(BEST_MODEL_PATH)
    except Exception:
        # Cross-version sklearn unpickle mismatch or missing artifact: rebuild baseline safely.
        from src.train_models import main as rebuild_baseline_models

        rebuild_baseline_models()
        best_bundle = joblib.load(BEST_MODEL_PATH)

    with open(METRICS_JSON_PATH, encoding="utf-8") as f:
        models_report = json.load(f)
    with open(BENCHMARKS_PATH, encoding="utf-8") as f:
        benchmarks = json.load(f)
    with open(EDA_SUMMARY_PATH, encoding="utf-8") as f:
        eda_summary = json.load(f)

    raw_df = pd.read_csv(DEFAULT_CSV_PATH)
    cleaned_df, _ = align_model_dataframe(raw_df, fallback_defaults=benchmarks["defaults"])

    base_oof = best_bundle.get("baseline_oof_probs")
    return build_scored_state(
        df_scored=cleaned_df,
        dataset_name="Company Baseline Dataset (employee_attrition.csv)",
        best_model_name=best_bundle["model_name"],
        best_pipeline=best_bundle["pipeline"],
        decision_threshold=float(best_bundle.get("decision_threshold", models_report.get("best_threshold", 0.40))),
        best_income_model_name=best_bundle.get("income_model_name", models_report.get("best_regression_model", "Ridge Regression")),
        income_pipeline=best_bundle.get("income_pipeline"),
        models_report=models_report,
        benchmarks=benchmarks,
        eda_summary=eda_summary,
        retrained=False,
        precomputed_probs=base_oof,
    )


def build_scored_state(
    df_scored: pd.DataFrame,
    dataset_name: str,
    best_model_name: str,
    best_pipeline: Any,
    decision_threshold: float,
    best_income_model_name: str,
    income_pipeline: Any,
    models_report: dict[str, Any],
    benchmarks: dict[str, Any],
    eda_summary: dict[str, Any],
    retrained: bool,
    precomputed_probs: np.ndarray | None = None,
) -> dict[str, Any]:
    """Score employees using calibrated predictions (OOF when supplied), excluding Attrition==Yes from Top 10."""
    n_rows = len(df_scored)
    if precomputed_probs is not None and len(precomputed_probs) == n_rows:
        probs = np.clip(precomputed_probs.astype(float), 0.005, 0.995)
    else:
        probs = predict_probabilities_chunked(best_pipeline, df_scored)

    high_cut = max(0.20, float(decision_threshold))
    mod_cut = max(0.12, round(high_cut * 0.55, 4))

    has_target = TARGET_COL in df_scored.columns
    if has_target:
        attr_vals = df_scored[TARGET_COL].astype(str)
        active_mask = (attr_vals != "Yes").to_numpy()
        excluded_attrited_count = int((attr_vals == "Yes").sum())
    else:
        active_mask = np.ones(n_rows, dtype=bool)
        excluded_attrited_count = 0

    active_indices = np.flatnonzero(active_mask)
    if len(active_indices) > 0:
        active_probs = probs[active_indices]
        top_local = np.argsort(-active_probs)[: min(100, len(active_indices))]
        top_indices = active_indices[top_local]
    else:
        top_indices = np.array([], dtype=int)

    top_100: list[dict[str, Any]] = []
    for rank, idx_val in enumerate(top_indices, start=1):
        row = df_scored.iloc[int(idx_val)]
        row_dict = row.to_dict()
        prob = float(probs[int(idx_val)])
        exp_inc = predict_expected_income(income_pipeline, row_dict, benchmarks["defaults"])
        analysis = analyze_reasons(
            row_dict,
            benchmarks,
            prob,
            predicted_expected_income=exp_inc,
            decision_threshold=high_cut,
        )
        ot_val = str(row.get("OverTime", "No"))
        reason_titles = [r["title"] for r in analysis["risk_reasons"][:3]]
        top_100.append(
            {
                "rank": rank,
                "employee_number": int(row[ID_COL]),
                "department": str(row.get("Department", "")),
                "job_role": str(row.get("JobRole", "")),
                "job_level": int(row.get("JobLevel", 1)),
                "monthly_income": round(float(row.get("MonthlyIncome", 0)), 2),
                "expected_income": analysis["predicted_expected_income"],
                "distance_from_home": int(row.get("DistanceFromHome", 0)),
                "overtime": ot_val,
                "over_time": ot_val,
                "years_at_company": int(row.get("YearsAtCompany", 0)),
                "actual_attrition": str(row.get(TARGET_COL, "Active / Unlabeled")),
                "attrition_risk_pct": analysis["attrition_risk_pct"],
                "retention_pct": analysis["retention_pct"],
                "risk_tier": analysis["risk_tier"],
                "risk_reasons": analysis["risk_reasons"],
                "top_reasons": reason_titles,
                "analysis": analysis,
                "attributes": {k: _to_json_scalar(row_dict.get(k)) for k in ALL_MODEL_FEATURES},
            }
        )
    top_10 = top_100[:10]

    risk_pct_arr = np.round(probs * 100.0, 2)
    ret_pct_arr = np.round((1.0 - probs) * 100.0, 2)
    tier_arr = np.where(
        probs >= high_cut,
        "High Risk",
        np.where(probs >= mod_cut, "Moderate Risk", "Low Risk"),
    )

    df_out = df_scored.copy()
    df_out["PredictedAttritionRiskPct"] = risk_pct_arr
    df_out["PredictedRetentionPct"] = ret_pct_arr
    df_out["RiskTier"] = tier_arr

    high_risk_count = int(np.sum(probs >= high_cut))
    mod_risk_count = int(np.sum((probs >= mod_cut) & (probs < high_cut)))

    return {
        "dataset_name": dataset_name,
        "retrained": retrained,
        "engine_label": "Python Scikit-Learn Engine (Authoritative)",
        "calibrated": True,
        "sensitive_excluded": list(SENSITIVE_EXCLUDED_COLS),
        "best_model_name": best_model_name,
        "decision_threshold": round(high_cut, 4),
        "best_income_model_name": best_income_model_name,
        "best_pipeline": best_pipeline,
        "income_pipeline": income_pipeline,
        "models_report": models_report,
        "benchmarks": benchmarks,
        "eda_summary": eda_summary,
        "df_scored": df_out,
        "top_10": top_10,
        "top_100": top_100,
        "excluded_attrited_count": excluded_attrited_count,
        "retained_pool_count": int(len(active_indices)),
        "high_risk_count": high_risk_count,
        "moderate_risk_count": mod_risk_count,
        "avg_retention_pct": round(float(np.mean(ret_pct_arr)) if len(ret_pct_arr) else 0.0, 2),
        "total_rows": n_rows,
    }


def predict_probabilities_chunked(pipeline: Any, df: pd.DataFrame) -> np.ndarray:
    """Predict calibrated attrition probabilities without spiking RAM on 1M-row sheets."""
    n = len(df)
    if n == 0:
        return np.array([], dtype=float)
    if n <= LARGE_SCORE_THRESHOLD:
        probs = pipeline.predict_proba(df[ALL_MODEL_FEATURES])[:, 1]
        return np.clip(probs, 0.005, 0.995)

    out = np.empty(n, dtype=float)
    for start in range(0, n, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, n)
        chunk_df = df[ALL_MODEL_FEATURES].iloc[start:end]
        out[start:end] = np.clip(pipeline.predict_proba(chunk_df)[:, 1], 0.005, 0.995)
    return out


def predict_expected_income(
    income_pipeline: Any,
    attributes: dict[str, Any],
    defaults: dict[str, Any] | None = None,
) -> float | None:
    """Run the fitted salary regression pipeline to estimate fair MonthlyIncome for attributes."""
    if income_pipeline is None:
        return None
    try:
        frame = prepare_feature_frame([attributes], defaults or {}, feature_cols=INCOME_MODEL_FEATURES)
        pred = float(income_pipeline.predict(frame)[0])
        return round(max(500.0, pred), 2)
    except Exception:
        return None


def parse_uploaded_path(filepath: str) -> tuple[str, pd.DataFrame]:
    """Read an uploaded CSV/Excel directly from disk path cleanly without byte-buffer duplication."""
    fname = filepath.replace("\\", "/").split("/")[-1]
    lower = fname.lower().strip()
    try:
        if lower.endswith(".csv"):
            df_raw = pd.read_csv(filepath, low_memory=False)
        elif lower.endswith((".xlsx", ".xls")):
            engine = "openpyxl" if lower.endswith(".xlsx") else None
            df_raw = pd.read_excel(filepath, engine=engine)
        else:
            raise DatasetValidationError("Unsupported file type. Please upload an .xlsx, .xls, or .csv spreadsheet.")
    except DatasetValidationError:
        raise
    except Exception as exc:
        raise DatasetValidationError(f"Could not parse spreadsheet '{fname}': {exc}") from exc
    return fname, df_raw


def parse_uploaded_bytes(filename: str, content: bytes) -> pd.DataFrame:
    """Parse CSV/Excel upload bytes cleanly or raise DatasetValidationError."""
    lower = (filename or "").lower().strip()
    if not content:
        raise DatasetValidationError("Uploaded file is empty (0 bytes).")

    try:
        if lower.endswith(".csv"):
            df_raw = pd.read_csv(io.BytesIO(content))
        elif lower.endswith((".xlsx", ".xls")):
            engine = "openpyxl" if lower.endswith(".xlsx") else None
            df_raw = pd.read_excel(io.BytesIO(content), engine=engine)
        else:
            raise DatasetValidationError("Unsupported file type. Please upload an .xlsx, .xls, or .csv spreadsheet.")
    except DatasetValidationError:
        raise
    except Exception as exc:
        raise DatasetValidationError(f"Could not parse spreadsheet '{filename}': {exc}") from exc

    return df_raw


def process_uploaded_dataframe(
    df_raw: pd.DataFrame,
    filename: str,
    baseline_state: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Validate upload, run full ML retraining (when labeled) or inference (unlabeled), and return (new_state, note)."""
    validated = validate_hr_dataframe(df_raw, require_target=False)
    base_defaults = baseline_state["benchmarks"]["defaults"]
    cleaned_probe, has_target = align_model_dataframe(validated, fallback_defaults=base_defaults)

    if has_target and len(np.unique(cleaned_probe[TARGET_COL].to_numpy())) >= 2:
        trained = train_and_evaluate_dataset(
            cleaned_probe, fallback_defaults=base_defaults, already_aligned=True
        )
        new_state = build_scored_state(
            df_scored=trained["cleaned_df"],
            dataset_name=filename,
            best_model_name=trained["best_model_name"],
            best_pipeline=trained["best_pipeline"],
            decision_threshold=trained["decision_threshold"],
            best_income_model_name=trained["best_income_model_name"],
            income_pipeline=trained["income_pipeline"],
            models_report=trained["models_report"],
            benchmarks=trained["benchmarks"],
            eda_summary=trained["eda_summary"],
            retrained=True,
            precomputed_probs=trained["oof_probs"],
        )
        auc = trained["models_report"]["best_roc_auc"]
        pr_auc = trained["models_report"]["best_pr_auc"]
        brier = trained["models_report"]["best_brier_score"]
        note = (
            f"Validated & retrained 10 classifiers + 3 salary regressors live on '{filename}' "
            f"({len(trained['cleaned_df']):,} rows). Calibrated champion: {trained['best_model_name']} "
            f"(ROC-AUC {auc:.4f}, PR-AUC {pr_auc:.4f}, Brier {brier:.4f}, Thr {trained['decision_threshold']:.2f}). "
            f"Top 10 excludes {new_state['excluded_attrited_count']:,} already-departed rows via out-of-fold scoring."
        )
        return new_state, note

    # Unlabeled inference mode
    best_model_name = baseline_state["best_model_name"]
    best_pipeline = baseline_state["best_pipeline"]
    decision_threshold = baseline_state["decision_threshold"]
    best_income_model_name = baseline_state["best_income_model_name"]
    income_pipeline = baseline_state["income_pipeline"]
    benchmarks = compute_benchmarks_and_defaults(cleaned_probe)
    eda_summary = {
        "data_info": compute_data_info(cleaned_probe),
        "eda": compute_eda_payload(cleaned_probe),
    }
    models_report = baseline_state["models_report"]

    new_state = build_scored_state(
        df_scored=cleaned_probe,
        dataset_name=filename,
        best_model_name=best_model_name,
        best_pipeline=best_pipeline,
        decision_threshold=decision_threshold,
        best_income_model_name=best_income_model_name,
        income_pipeline=income_pipeline,
        models_report=models_report,
        benchmarks=benchmarks,
        eda_summary=eda_summary,
        retrained=False,
        precomputed_probs=None,
    )
    note = (
        f"Scored '{filename}' ({len(cleaned_probe):,} rows) with calibrated {best_model_name}. "
        "Upload a file with an 'Attrition' (Yes/No) column to retrain all models on your own workforce data."
    )
    return new_state, note


def predict_employee_profile(state: dict[str, Any], attributes: dict[str, Any]) -> dict[str, Any]:
    """Run live prediction for a single employee profile (Tab 2) without leaking sensitive attributes."""
    defaults = state["benchmarks"]["defaults"]
    merged = dict(defaults)
    for k, v in attributes.items():
        if k in ALL_MODEL_FEATURES and v is not None and v != "":
            merged[k] = v

    # Never pass excluded sensitive fields even if caller sends them
    for sensitive_col in SENSITIVE_EXCLUDED_COLS:
        merged.pop(sensitive_col, None)

    X_row = prepare_feature_frame([merged], defaults)
    prob = float(np.clip(state["best_pipeline"].predict_proba(X_row)[:, 1][0], 0.005, 0.995))
    exp_inc = predict_expected_income(state.get("income_pipeline"), merged, defaults)

    result = analyze_reasons(
        merged,
        state["benchmarks"],
        prob,
        predicted_expected_income=exp_inc,
        decision_threshold=float(state.get("decision_threshold", 0.40)),
    )
    result["model_used"] = state["best_model_name"]
    result["income_model_used"] = state.get("best_income_model_name", "Ridge Regression")
    result["calibrated"] = True
    return result


def build_overview_payload(state: dict[str, Any]) -> dict[str, Any]:
    """Serialize overview metadata identically to API /api/overview contract."""
    return {
        "dataset_name": state["dataset_name"],
        "retrained": state["retrained"],
        "engine_label": state["engine_label"],
        "calibrated": state["calibrated"],
        "sensitive_excluded": state["sensitive_excluded"],
        "best_model_name": state["best_model_name"],
        "decision_threshold": state["decision_threshold"],
        "best_income_model_name": state["best_income_model_name"],
        "excluded_attrited_count": state["excluded_attrited_count"],
        "retained_pool_count": state["retained_pool_count"],
        "data_info": state["eda_summary"]["data_info"],
        "eda": state["eda_summary"]["eda"],
        "models_report": state["models_report"],
        "benchmarks": state["benchmarks"],
        "ordinal_labels": ORDINAL_LABELS,
    }


def filter_explorer_dataframe(
    state: dict[str, Any],
    search: str = "",
    attrition: str = "All",
    department: str = "All",
    risk_tier: str = "All",
    limit: int = 100,
    page: int | None = None,
    page_size: int | None = None,
) -> dict[str, Any]:
    """Filter scored DataFrame rows for interactive DataFrame Explorer views."""
    df = state["df_scored"]
    mask = pd.Series(True, index=df.index)

    if department != "All" and "Department" in df.columns:
        mask &= df["Department"].astype(str) == department

    if attrition != "All" and TARGET_COL in df.columns:
        mask &= df[TARGET_COL].astype(str) == attrition

    if risk_tier != "All" and "RiskTier" in df.columns:
        mask &= df["RiskTier"] == risk_tier

    q = (search or "").strip().lower()
    if q:
        emp_match = df[ID_COL].astype(str).str.contains(q, case=False, na=False)
        role_match = (
            df["JobRole"].astype(str).str.lower().str.contains(q, na=False)
            if "JobRole" in df.columns
            else pd.Series(False, index=df.index)
        )
        dept_match = (
            df["Department"].astype(str).str.lower().str.contains(q, na=False)
            if "Department" in df.columns
            else pd.Series(False, index=df.index)
        )
        mask &= emp_match | role_match | dept_match

    filtered = df.loc[mask].sort_values("PredictedAttritionRiskPct", ascending=False)
    total_matching = int(len(filtered))
    display_cols = [
        ID_COL,
        *(["Attrition"] if TARGET_COL in filtered.columns else []),
        "Department",
        "JobRole",
        "JobLevel",
        "Age",
        "MonthlyIncome",
        "DistanceFromHome",
        "OverTime",
        "YearsAtCompany",
        "JobSatisfaction",
        "EnvironmentSatisfaction",
        "WorkLifeBalance",
        "PredictedAttritionRiskPct",
        "PredictedRetentionPct",
        "RiskTier",
    ]
    available_cols = [c for c in display_cols if c in filtered.columns]

    if page is not None or page_size is not None:
        safe_ps = max(5, min(int(page_size or 12), 100))
        max_page = max(1, (total_matching + safe_ps - 1) // safe_ps)
        safe_pg = max(1, min(int(page or 1), max_page))
        start = (safe_pg - 1) * safe_ps
        sliced = filtered[available_cols].iloc[start : start + safe_ps]
    else:
        safe_pg = 1
        safe_ps = max(10, min(int(limit), 500))
        sliced = filtered[available_cols].head(safe_ps)

    records = [{k: _to_json_scalar(v) for k, v in rec.items()} for rec in sliced.to_dict(orient="records")]
    return {
        "dataset_name": state["dataset_name"],
        "total": total_matching,
        "total_rows": len(df),
        "filtered_count": total_matching,
        "page": safe_pg,
        "page_size": safe_ps,
        "columns": available_cols,
        "rows": records,
    }


def _to_json_scalar(val: Any) -> Any:
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        return round(float(val), 4) if float(val) % 1 != 0 else int(val)
    if pd.isna(val):
        return ""
    return val
