"""FastAPI web application for Employee Attrition & Workforce Retention Prediction."""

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
from src.eda_utils import compute_data_info
from src.reason_engine import analyze_reasons, prepare_feature_frame

app = FastAPI(
    title="Workforce Retention & Employee Attrition Intelligence",
    version="1.0.0",
)

STATIC_DIR = BASE_DIR / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _load_artifacts() -> dict[str, Any]:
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
        "best_model_name": best_bundle["model_name"],
        "best_pipeline": best_bundle["pipeline"],
        "lr_pipeline": lr_pipeline,
        "metrics_data": metrics_data,
        "benchmarks": benchmarks,
        "eda_summary": eda_summary,
        "base_df": base_df,
    }


STATE = _load_artifacts()


def _predict_probabilities(feature_df: pd.DataFrame) -> np.ndarray:
    """Blend primary winning model with calibrated LR for smooth, reliable risk %."""
    best_probs = STATE["best_pipeline"].predict_proba(feature_df)[:, 1]
    lr_probs = STATE["lr_pipeline"].predict_proba(feature_df)[:, 1]
    blended = 0.70 * best_probs + 0.30 * lr_probs
    return np.clip(blended, 0.01, 0.99)


def _score_dataframe(df_raw: pd.DataFrame) -> dict[str, Any]:
    """Score an uploaded DataFrame and extract Top 10 highest-risk employees."""
    df = df_raw.copy()
    defaults = STATE["benchmarks"]["defaults"]
    records = df.to_dict(orient="records")
    feature_df = prepare_feature_frame(records, defaults)
    probs = _predict_probabilities(feature_df)

    scored_rows = []
    for idx, (rec, prob) in enumerate(zip(records, probs)):
        prob_f = float(prob)
        analysis = analyze_reasons(rec, STATE["benchmarks"], prob_f)
        emp_id = rec.get(ID_COL, idx + 1)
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
                "rank": 0,
                "employee_number": emp_id,
                "department": str(rec.get("Department", defaults["Department"])),
                "job_role": str(rec.get("JobRole", defaults["JobRole"])),
                "job_level": int(float(rec.get("JobLevel", defaults["JobLevel"]))),
                "age": int(float(rec.get("Age", defaults["Age"]))),
                "monthly_income": float(rec.get("MonthlyIncome", defaults["MonthlyIncome"])),
                "distance_from_home": float(
                    rec.get("DistanceFromHome", defaults["DistanceFromHome"])
                ),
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

    scored_rows.sort(key=lambda r: r["attrition_risk_pct"], reverse=True)
    for i, row in enumerate(scored_rows, start=1):
        row["rank"] = i

    top_10 = scored_rows[:10]
    high_risk_count = sum(1 for r in scored_rows if r["risk_tier"] == "High Risk")
    mod_risk_count = sum(1 for r in scored_rows if r["risk_tier"] == "Moderate Risk")
    avg_retention = round(
        sum(r["retention_pct"] for r in scored_rows) / max(len(scored_rows), 1), 2
    )

    missing_cols = [c for c in ALL_MODEL_FEATURES if c not in df.columns]
    preview_cols = list(df.columns)
    preview_rows = df.head(100).fillna("").to_dict(orient="records")

    return {
        "total_employees": len(scored_rows),
        "high_risk_count": high_risk_count,
        "moderate_risk_count": mod_risk_count,
        "avg_retention_pct": avg_retention,
        "missing_columns_filled": missing_cols,
        "top_10": top_10,
        "all_scored": scored_rows,
        "data_info": compute_data_info(df),
        "dataframe_preview": {
            "columns": preview_cols,
            "rows": preview_rows,
        },
    }


class PredictRequest(BaseModel):
    attributes: dict[str, Any]


@app.get("/", response_class=HTMLResponse)
async def serve_home() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/overview")
async def get_overview() -> dict[str, Any]:
    """Return base dataset info, EDA charts, 13-model table, and form metadata."""
    df = STATE["base_df"]
    return {
        "best_model_name": STATE["best_model_name"],
        "data_info": STATE["eda_summary"]["data_info"],
        "eda": STATE["eda_summary"]["eda"],
        "models_report": STATE["metrics_data"],
        "benchmarks": STATE["benchmarks"],
        "ordinal_labels": ORDINAL_LABELS,
        "sample_rows_count": len(df),
    }


@app.get("/api/dataframe")
async def get_dataframe(
    page: int = Query(1, ge=1),
    page_size: int = Query(15, ge=5, le=100),
    search: str = Query(""),
    attrition: str = Query("All"),
) -> dict[str, Any]:
    """Return paginated and filtered base DataFrame rows."""
    df = STATE["base_df"].copy()
    if attrition in ("Yes", "No"):
        df = df[df[TARGET_COL] == attrition]
    if search.strip():
        q = search.strip().lower()
        mask = df.astype(str).apply(lambda col: col.str.lower().str.contains(q, regex=False)).any(axis=1)
        df = df[mask]

    total = len(df)
    start = (page - 1) * page_size
    end = start + page_size
    page_df = df.iloc[start:end]

    return {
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


@app.post("/api/analyze-sample-excel")
async def analyze_sample_excel() -> dict[str, Any]:
    """Score the bundled sample_employees.xlsx for instant one-click testing."""
    if not SAMPLE_EXCEL_PATH.exists():
        raise HTTPException(status_code=404, detail="Sample Excel file not found.")
    df = pd.read_excel(SAMPLE_EXCEL_PATH)
    return _score_dataframe(df)


@app.post("/api/upload-excel")
async def upload_excel(file: UploadFile = File(...)) -> dict[str, Any]:
    """Accept an uploaded .xlsx, .xls, or .csv sheet and return Top 10 risk + Data Info."""
    filename = (file.filename or "").lower()
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        if filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(raw_bytes))
        elif filename.endswith((".xlsx", ".xls")):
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

    result = _score_dataframe(df)
    result["filename"] = file.filename
    return result


@app.post("/api/predict")
async def predict_individual(payload: PredictRequest) -> dict[str, Any]:
    """Predict retention % and explainable attrition reasons for one employee."""
    defaults = STATE["benchmarks"]["defaults"]
    feature_df = prepare_feature_frame([payload.attributes], defaults)
    prob = float(_predict_probabilities(feature_df)[0])
    analysis = analyze_reasons(payload.attributes, STATE["benchmarks"], prob)
    analysis["model_used"] = STATE["best_model_name"]
    return analysis
