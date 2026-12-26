"""FastAPI web application with dynamic retraining, EDA, and Top-10 predictions on upload."""

import io
import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.constants import (
    ALL_MODEL_FEATURES,
    BASE_DIR,
    DATA_PATH,
    ID_COL,
    MODELS_DIR,
    ORDINAL_LABELS,
    SAMPLE_EXCEL_PATH,
    TARGET_COL,
)
from src.eda_utils import compute_data_info, compute_eda_payload
from src.reason_engine import analyze_reasons, prepare_feature_frame
from src.train_models import (
    align_model_dataframe,
    compute_benchmarks_and_defaults,
    normalize_attrition_series,
    train_and_evaluate_dataset,
)

app = FastAPI(
    title="TalentGuard AI — Dynamic Employee Attrition & Retention Intelligence",
    version="2.0.0",
)

STATIC_DIR = BASE_DIR / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _load_baseline_state() -> dict[str, Any]:
    best_bundle = joblib.load(MODELS_DIR / "best_model.joblib")
    lr_pipeline = joblib.load(MODELS_DIR / "calibrated_lr.joblib")
    with open(MODELS_DIR / "all_models_metrics.json", "r", encoding="utf-8") as f:
        metrics_data = json.load(f)
    with open(MODELS_DIR / "benchmarks.json", "r", encoding="utf-8") as f:
        benchmarks = json.load(f)
    with open(MODELS_DIR / "eda_summary.json", "r", encoding="utf-8") as f:
        eda_summary = json.load(f)
    base_df = pd.read_csv(DATA_PATH)
    return {
        "dataset_name": "Company Baseline Dataset (employee_attrition.csv)",
        "retrained": False,
        "best_model_name": best_bundle["model_name"],
        "best_pipeline": best_bundle["pipeline"],
        "lr_pipeline": lr_pipeline,
        "metrics_data": metrics_data,
        "benchmarks": benchmarks,
        "data_info": eda_summary["data_info"],
        "eda": eda_summary["eda"],
        "active_df": base_df,
        "baseline_defaults": benchmarks["defaults"],
    }


STATE = _load_baseline_state()


def _predict_probabilities(feature_df: pd.DataFrame) -> np.ndarray:
    """Blend active winning model with balanced LR for responsive, well-calibrated risk %."""
    best_probs = STATE["best_pipeline"].predict_proba(feature_df)[:, 1]
    lr_probs = STATE["lr_pipeline"].predict_proba(feature_df)[:, 1]
    blended = 0.55 * best_probs + 0.45 * lr_probs
    return np.clip(blended, 0.01, 0.99)


def _process_uploaded_dataframe(df_raw: pd.DataFrame, filename: str) -> dict[str, Any]:
    """Dynamically retrain 13 models (when labeled), recompute EDA, Data Info, and score Top 10."""
    df = df_raw.copy()
    fallback_defaults = STATE["baseline_defaults"]

    has_valid_target = False
    if TARGET_COL in df.columns:
        norm_target = normalize_attrition_series(df[TARGET_COL])
        valid_mask = norm_target.isin(["Yes", "No"])
        if valid_mask.sum() >= 20:
            vc = norm_target[valid_mask].value_counts()
            if len(vc) == 2 and vc.min() >= 2:
                has_valid_target = True

    if has_valid_target:
        # Full dynamic pipeline: retrain all 13 models, recompute EDA, Data Info, and Benchmarks
        bundle = train_and_evaluate_dataset(df, fallback_defaults=fallback_defaults)
        STATE["dataset_name"] = filename
        STATE["retrained"] = True
        STATE["best_model_name"] = bundle["best_model_name"]
        STATE["best_pipeline"] = bundle["best_pipeline"]
        STATE["lr_pipeline"] = bundle["lr_pipeline"]
        STATE["metrics_data"] = bundle["metrics_data"]
        STATE["benchmarks"] = bundle["benchmarks"]
        STATE["data_info"] = bundle["data_info"]
        STATE["eda"] = bundle["eda"]
        STATE["active_df"] = bundle["cleaned_df"]
        retrained = True
        retrain_note = (
            f"Retrained all 13 models, EDA, and benchmarks live on '{filename}' "
            f"(Winning model: {bundle['best_model_name']})."
        )
        df_for_scoring = bundle["cleaned_df"]
        missing_cols = bundle["missing_columns_filled"]
    else:
        # Unlabeled file: score rows with active model, update Data Info, Benchmarks & Predicted EDA
        aligned_df, missing_cols = align_model_dataframe(df, fallback_defaults)
        probs_preview = _predict_probabilities(aligned_df[ALL_MODEL_FEATURES])

        df_eda = df.copy()
        df_eda[TARGET_COL] = np.where(probs_preview >= 0.50, "Yes", "No")

        STATE["dataset_name"] = filename
        STATE["retrained"] = False
        STATE["data_info"] = compute_data_info(df)
        STATE["eda"] = compute_eda_payload(df_eda)
        STATE["benchmarks"] = compute_benchmarks_and_defaults(aligned_df, fallback_defaults)
        STATE["active_df"] = df
        retrained = False
        retrain_note = (
            f"'{filename}' has no 'Attrition' target column — updated Data Info, EDA (using predicted risk >= 50%), "
            f"and Top 10 risk scores using active model ({STATE['best_model_name']}). "
            "Upload a sheet with an 'Attrition' (Yes/No) column to also retrain & re-benchmark all 13 models."
        )
        df_for_scoring = df

    defaults = STATE["benchmarks"]["defaults"]
    aligned_score_df, _ = align_model_dataframe(df_for_scoring, defaults)
    probs = _predict_probabilities(aligned_score_df[ALL_MODEL_FEATURES])

    total_employees = int(len(df_for_scoring))
    high_risk_count = int(np.sum(probs >= 0.55))
    mod_risk_count = int(np.sum((probs >= 0.30) & (probs < 0.55)))
    avg_retention = round(float(np.mean((1.0 - probs) * 100.0)), 2) if total_employees else 0.0

    # Score full reason details only for the top 100 highest-risk employees so 20k+ datasets stay fast
    top_indices = np.argsort(-probs)[:100]
    scored_rows = []
    for rank_idx, orig_idx in enumerate(top_indices, start=1):
        rec = df_for_scoring.iloc[int(orig_idx)].to_dict()
        prob_f = float(probs[int(orig_idx)])
        analysis = analyze_reasons(rec, STATE["benchmarks"], prob_f)
        emp_id = rec.get(ID_COL, int(orig_idx) + 1)
        try:
            emp_id = int(emp_id)
        except (TypeError, ValueError):
            emp_id = str(emp_id)

        clean_rec = {}
        for k, v in rec.items():
            if pd.isna(v):
                clean_rec[k] = None
            elif isinstance(v, (np.integer,)):
                clean_rec[k] = int(v)
            elif isinstance(v, (np.floating,)):
                clean_rec[k] = float(v)
            else:
                clean_rec[k] = v

        scored_rows.append(
            {
                "rank": rank_idx,
                "employee_number": emp_id,
                "department": str(rec.get("Department", defaults["Department"])),
                "job_role": str(rec.get("JobRole", defaults["JobRole"])),
                "job_level": int(float(rec.get("JobLevel", defaults["JobLevel"]))),
                "age": int(float(rec.get("Age", defaults["Age"]))),
                "monthly_income": float(rec.get("MonthlyIncome", defaults["MonthlyIncome"])),
                "distance_from_home": float(rec.get("DistanceFromHome", defaults["DistanceFromHome"])),
                "over_time": str(rec.get("OverTime", defaults["OverTime"])),
                "years_at_company": float(rec.get("YearsAtCompany", defaults["YearsAtCompany"])),
                "attrition_risk_pct": analysis["attrition_risk_pct"],
                "retention_pct": analysis["retention_pct"],
                "risk_tier": analysis["risk_tier"],
                "top_reasons": [r["title"] for r in analysis["risk_reasons"][:3]],
                "analysis": analysis,
                "attributes": {
                    feat: clean_rec.get(feat, defaults[feat])
                    if clean_rec.get(feat) is not None
                    else defaults[feat]
                    for feat in ALL_MODEL_FEATURES
                },
            }
        )

    top_10 = scored_rows[:10]

    return {
        "filename": filename,
        "retrained": retrained,
        "retrain_note": retrain_note,
        "best_model_name": STATE["best_model_name"],
        "total_employees": total_employees,
        "high_risk_count": high_risk_count,
        "moderate_risk_count": mod_risk_count,
        "avg_retention_pct": avg_retention,
        "missing_columns_filled": missing_cols,
        "top_10": top_10,
        "all_scored": scored_rows,
        "data_info": STATE["data_info"],
        "eda": STATE["eda"],
        "models_report": STATE["metrics_data"],
        "benchmarks": STATE["benchmarks"],
    }


class PredictRequest(BaseModel):
    attributes: dict[str, Any]


@app.get("/", response_class=HTMLResponse)
async def serve_home() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/overview")
async def get_overview() -> dict[str, Any]:
    """Return active dataset info, EDA charts, 13-model table, and form metadata."""
    return {
        "dataset_name": STATE["dataset_name"],
        "retrained": STATE["retrained"],
        "best_model_name": STATE["best_model_name"],
        "data_info": STATE["data_info"],
        "eda": STATE["eda"],
        "models_report": STATE["metrics_data"],
        "benchmarks": STATE["benchmarks"],
        "ordinal_labels": ORDINAL_LABELS,
    }


@app.post("/api/reset-baseline")
async def reset_baseline() -> dict[str, Any]:
    """Restore original 1,470-row company baseline models, EDA, and Data Info."""
    global STATE
    STATE = _load_baseline_state()
    return await get_overview()


@app.get("/api/dataframe")
async def get_dataframe(
    page: int = Query(1, ge=1),
    page_size: int = Query(12, ge=5, le=100),
    search: str = Query(""),
    attrition: str = Query("All"),
) -> dict[str, Any]:
    """Return paginated and filtered rows for the currently active DataFrame."""
    df = STATE["active_df"].copy()
    if attrition in ("Yes", "No") and TARGET_COL in df.columns:
        df = df[normalize_attrition_series(df[TARGET_COL]) == attrition]
    if search.strip():
        q = search.strip().lower()
        mask = df.astype(str).apply(lambda col: col.str.lower().str.contains(q, regex=False)).any(axis=1)
        df = df[mask]

    total = len(df)
    start = (page - 1) * page_size
    end = start + page_size
    page_df = df.iloc[start:end].fillna("")

    return {
        "dataset_name": STATE["dataset_name"],
        "total": total,
        "page": page,
        "page_size": page_size,
        "columns": list(df.columns),
        "rows": page_df.to_dict(orient="records"),
    }


@app.get("/api/sample-excel")
async def download_sample_excel() -> FileResponse:
    if not SAMPLE_EXCEL_PATH.exists():
        raise HTTPException(status_code=404, detail="Sample Excel file not found.")
    return FileResponse(
        path=str(SAMPLE_EXCEL_PATH),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename="sample_employees.xlsx",
    )


@app.get("/api/extended-5000-excel")
async def download_extended_5000_excel() -> FileResponse:
    extended_path = BASE_DIR / "data" / "extended_employees_5000.xlsx"
    if not extended_path.exists():
        raise HTTPException(status_code=404, detail="Extended 5,000-row Excel file not found.")
    return FileResponse(
        path=str(extended_path),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename="extended_employees_5000.xlsx",
    )


@app.post("/api/analyze-sample-excel")
async def analyze_sample_excel() -> dict[str, Any]:
    """Load bundled sample_employees.xlsx and dynamically retrain + score."""
    if not SAMPLE_EXCEL_PATH.exists():
        raise HTTPException(status_code=404, detail="Sample Excel file not found.")
    df = pd.read_excel(SAMPLE_EXCEL_PATH)
    return _process_uploaded_dataframe(df, "sample_employees.xlsx")


@app.post("/api/upload-excel")
async def upload_excel(file: UploadFile = File(...)) -> dict[str, Any]:
    """Accept .xlsx, .xls, or .csv and dynamically update models, EDA, Data Info, and Top 10."""
    filename = file.filename or "uploaded_file.xlsx"
    lower_name = filename.lower()
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        if lower_name.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(raw_bytes))
        elif lower_name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(io.BytesIO(raw_bytes))
        else:
            raise HTTPException(
                status_code=400,
                detail="Unsupported file type. Please upload an .xlsx, .xls, or .csv file.",
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse file: {exc}") from exc

    if df.empty:
        raise HTTPException(status_code=400, detail="The uploaded sheet contains 0 rows.")

    try:
        return _process_uploaded_dataframe(df, filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/predict")
async def predict_individual(payload: PredictRequest) -> dict[str, Any]:
    """Predict retention % and explainable attrition reasons using the active trained model."""
    defaults = STATE["benchmarks"]["defaults"]
    feature_df = prepare_feature_frame([payload.attributes], defaults)
    prob = float(_predict_probabilities(feature_df)[0])
    analysis = analyze_reasons(payload.attributes, STATE["benchmarks"], prob)
    analysis["model_used"] = STATE["best_model_name"]
    return analysis
