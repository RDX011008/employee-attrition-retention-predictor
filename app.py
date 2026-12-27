"""FastAPI backend serving the Employee Attrition & Retention Intelligence web app."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.constants import BASE_DIR, SAMPLE_EXCEL_PATH
from src.service import (
    build_overview_payload,
    filter_explorer_dataframe,
    load_baseline_state,
    parse_uploaded_bytes,
    predict_employee_profile,
    process_uploaded_dataframe,
)
from src.validation import DatasetValidationError


_DEFAULT_ALLOWED_ORIGINS = [
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://127.0.0.1:7860",
    "http://localhost:7860",
    "https://rdx011008.github.io",
]
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("ALLOWED_ORIGINS", ",".join(_DEFAULT_ALLOWED_ORIGINS)).split(",")
    if origin.strip()
]

app = FastAPI(
    title="TalentGuard AI — Employee Attrition & Retention Intelligence",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

STATIC_DIR = Path(BASE_DIR) / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _get_state() -> dict[str, Any]:
    """Lazily initialize and return the active server dataset & model state."""
    if not hasattr(app.state, "active_state") or app.state.active_state is None:
        app.state.active_state = load_baseline_state()
    return app.state.active_state


class PredictRequest(BaseModel):
    attributes: dict[str, Any]


@app.get("/", response_class=HTMLResponse)
async def serve_home() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/overview")
async def get_overview() -> dict[str, Any]:
    """Return active dataset info, EDA charts, calibrated 10-classifier + 3-regressor tables."""
    return build_overview_payload(_get_state())


@app.post("/api/reset-baseline")
async def reset_baseline() -> dict[str, Any]:
    """Reset active dataset and calibrated models back to company baseline."""
    app.state.active_state = load_baseline_state()
    return await get_overview()


@app.get("/api/dataframe")
async def get_dataframe(
    search: str = Query(default=""),
    attrition: str = Query(default="All"),
    department: str = Query(default="All"),
    risk_tier: str = Query(default="All"),
    page: int | None = Query(default=None, ge=1),
    page_size: int | None = Query(default=None, ge=5, le=100),
    limit: int = Query(default=100, ge=10, le=500),
) -> dict[str, Any]:
    """Return paginated and filterable DataFrame explorer rows ordered by risk."""
    return filter_explorer_dataframe(
        _get_state(),
        search=search,
        attrition=attrition,
        department=department,
        risk_tier=risk_tier,
        limit=limit,
        page=page,
        page_size=page_size,
    )


@app.get("/api/sample-excel")
async def download_sample_excel() -> FileResponse:
    if not SAMPLE_EXCEL_PATH.exists():
        raise HTTPException(status_code=404, detail="Sample Excel file not found.")
    return FileResponse(
        path=str(SAMPLE_EXCEL_PATH),
        filename="sample_employees.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@app.get("/api/extended-5000-excel")
async def download_extended_5000_excel() -> FileResponse:
    ext_path = Path(BASE_DIR) / "data" / "extended_employees_5000.xlsx"
    if not ext_path.exists():
        raise HTTPException(status_code=404, detail="Extended 5,000-row Excel file not found.")
    return FileResponse(
        path=str(ext_path),
        filename="extended_employees_5000.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@app.post("/api/analyze-sample-excel")
async def analyze_sample_excel() -> dict[str, Any]:
    """Run full dynamic retraining + EDA + OOF active Top-10 prediction on sample_employees.xlsx."""
    if not SAMPLE_EXCEL_PATH.exists():
        raise HTTPException(status_code=404, detail="Sample Excel file not found.")
    df_raw = pd.read_excel(SAMPLE_EXCEL_PATH, engine="openpyxl")
    baseline = load_baseline_state()
    new_state, note = process_uploaded_dataframe(df_raw, "sample_employees.xlsx", baseline)
    app.state.active_state = new_state
    return _format_upload_response(new_state, note)


@app.post("/api/upload-excel")
async def upload_excel(file: UploadFile = File(...)) -> dict[str, Any]:
    """Validate and process uploaded CSV/Excel sheet with live dynamic retraining and OOF scoring."""
    filename = file.filename or "uploaded.xlsx"
    content = await file.read()
    try:
        df_raw = parse_uploaded_bytes(filename, content)
        new_state, note = process_uploaded_dataframe(df_raw, filename, _get_state())
    except DatasetValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not process uploaded file: {exc}") from exc

    app.state.active_state = new_state
    return _format_upload_response(new_state, note)


@app.post("/api/predict")
async def predict_individual(payload: PredictRequest) -> dict[str, Any]:
    """Live single-employee simulation using calibrated attrition & salary valuation models."""
    return predict_employee_profile(_get_state(), payload.attributes)


def _format_upload_response(state: dict[str, Any], note: str) -> dict[str, Any]:
    overview = build_overview_payload(state)
    return {
        "filename": state["dataset_name"],
        "retrained": state["retrained"],
        "retrain_note": note,
        "note": note,
        "engine_label": state["engine_label"],
        "missing_columns_filled": [],
        "total_employees": state["total_rows"],
        "total_rows": state["total_rows"],
        "high_risk_count": state["high_risk_count"],
        "moderate_risk_count": state["moderate_risk_count"],
        "avg_retention_pct": state["avg_retention_pct"],
        "excluded_attrited_count": state["excluded_attrited_count"],
        "retained_pool_count": state["retained_pool_count"],
        "best_model_name": state["best_model_name"],
        "model_used": state["best_model_name"],
        "best_income_model_name": state["best_income_model_name"],
        "income_model_used": state["best_income_model_name"],
        "top_10": state["top_10"],
        "all_scored": state.get("top_100", state["top_10"]),
        "data_info": overview["data_info"],
        "eda": overview["eda"],
        "models_report": overview["models_report"],
        "benchmarks": overview["benchmarks"],
        "ordinal_labels": overview["ordinal_labels"],
        "overview": overview,
    }
