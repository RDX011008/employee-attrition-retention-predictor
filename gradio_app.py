"""TalentGuard AI — Complete Gradio Web Application (Google Colab & Local Ready)."""

from __future__ import annotations

import html
import inspect
import json
import math
import uuid
from typing import Any

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.constants import (
    ALL_MODEL_FEATURES,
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

CUSTOM_CSS = """
:root, .dark, body.dark {
  --body-background-fill: #f4f7fb !important;
  --background-fill-primary: #ffffff !important;
  --background-fill-secondary: #f8fafc !important;
  --block-background-fill: #ffffff !important;
  --block-border-color: #dbe3ee !important;
  --block-label-background-fill: #eff6ff !important;
  --block-label-text-color: #1e3a8a !important;
  --block-title-text-color: #0f172a !important;
  --body-text-color: #0f172a !important;
  --body-text-color-subdued: #334155 !important;
  --table-even-background-fill: #ffffff !important;
  --table-odd-background-fill: #f8fafc !important;
  --table-border-color: #e2e8f0 !important;
  --table-row-focus: #eff6ff !important;
  --table-text-color: #0f172a !important;
  --input-background-fill: #ffffff !important;
  --checkbox-background-color: #ffffff !important;
  --checkbox-label-background-fill: #f8fafc !important;
  --checkbox-label-text-color: #0f172a !important;
  --button-secondary-background-fill: #f1f5f9 !important;
  --button-secondary-text-color: #0f172a !important;
  color-scheme: light !important;
}
body, .gradio-container {
  background: #f4f7fb !important;
  color: #0f172a !important;
  max-width: 1440px !important;
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}
.tg-hero strong, .tg-hero b {
  color: #ffffff !important;
}
.tg-hero {
  background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #1d4ed8 100%);
  color: #f8fafc;
  padding: 24px 28px;
  border-radius: 16px;
  margin-bottom: 12px;
  box-shadow: 0 10px 26px rgba(15, 23, 42, 0.16);
}
.tg-hero-badge {
  display: inline-block;
  background: rgba(59, 130, 246, 0.24);
  border: 1px solid rgba(147, 197, 253, 0.4);
  color: #bfdbfe;
  font-size: 12.5px;
  font-weight: 700;
  padding: 4px 12px;
  border-radius: 999px;
  margin-bottom: 10px;
}
.tg-hero h1 {
  margin: 0 0 8px;
  font-size: 28px;
  font-weight: 800;
  color: #ffffff;
  line-height: 1.2;
}
.tg-hero p {
  margin: 0;
  font-size: 15.5px;
  color: #cbd5e1;
  max-width: 900px;
  line-height: 1.5;
}
.tg-kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 12px;
  margin: 8px 0 14px;
}
.tg-kpi-card {
  background: #ffffff;
  color: #0f172a;
  border: 1px solid #e2e8f0;
  border-radius: 14px;
  padding: 15px 18px;
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}
.tg-kpi-lbl {
  font-size: 12.5px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: #334155;
}
.tg-kpi-val {
  font-size: 22px;
  font-weight: 800;
  color: #0f172a;
  margin-top: 4px;
  word-break: break-word;
}
.tg-kpi-sub {
  font-size: 14px;
  color: #1e293b;
  margin-top: 3px;
}
.tg-alert {
  background: #eff6ff;
  border: 1px solid #bfdbfe;
  border-left: 4px solid #2563eb;
  color: #1e3a8a;
  padding: 12px 16px;
  border-radius: 10px;
  font-size: 14.5px;
  margin: 8px 0 12px;
}
.tg-story-box {
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-left: 4px solid #059669;
  border-radius: 10px;
  padding: 14px 18px;
  font-size: 14.5px;
  line-height: 1.6;
  color: #334155;
  margin-top: 8px;
}
.tg-section-title {
  margin: 14px 0 6px;
  font-size: 19px;
  font-weight: 800;
  color: #0f172a !important;
}
.tg-section-sub {
  margin: 0 0 10px;
  font-size: 14.5px;
  color: #334155 !important;
}
.tg-kpi-card b,
.tg-kpi-card strong,
.tg-story-box b,
.tg-story-box strong,
.tg-story-box li,
.tg-light-card b,
.tg-light-card strong,
.tg-light-card th,
.tg-light-card td,
.tg-light-card li {
  color: #0f172a;
}
"""

# In-memory session registry so 1M+ row DataFrames & sklearn Pipelines are never deep-copied on every slider drag
_SESSIONS: dict[str, dict[str, Any]] = {}


def _load_baseline_state() -> dict[str, Any]:
    best_bundle = joblib.load(MODELS_DIR / "best_model.joblib")
    lr_pipeline = joblib.load(MODELS_DIR / "calibrated_lr.joblib")
    metrics_data = json.loads((MODELS_DIR / "all_models_metrics.json").read_text(encoding="utf-8"))
    benchmarks = json.loads((MODELS_DIR / "benchmarks.json").read_text(encoding="utf-8"))
    eda_summary = json.loads((MODELS_DIR / "eda_summary.json").read_text(encoding="utf-8"))
    base_df = pd.read_csv(DATA_PATH)
    state: dict[str, Any] = {
        "dataset_name": "Company Baseline Dataset (employee_attrition.csv)",
        "retrained": False,
        "retrain_note": (
            f"Loaded pre-trained baseline (1,470 rows, 35 columns | Active Winning Model: {best_bundle['model_name']}). "
            "Upload any .xlsx, .xls, or .csv sheet to dynamically refresh models, EDA, and Top 10 predictions."
        ),
        "best_model_name": best_bundle["model_name"],
        "best_pipeline": best_bundle["pipeline"],
        "lr_pipeline": lr_pipeline,
        "metrics_data": metrics_data,
        "benchmarks": benchmarks,
        "data_info": eda_summary["data_info"],
        "eda": eda_summary["eda"],
        "active_df": base_df,
        "baseline_defaults": benchmarks["defaults"],
        "missing_columns_filled": [],
    }
    _attach_scored_top100(state)
    return state


_BASELINE_TEMPLATE: dict[str, Any] | None = None
_LAST_ACTIVE_STATE: dict[str, Any] | None = None


def get_latest_active_state() -> dict[str, Any] | None:
    """Return the most recent dataset/model state uploaded or activated in Gradio."""
    return _LAST_ACTIVE_STATE


def _get_session(session_id: str | None) -> tuple[str, dict[str, Any]]:
    global _BASELINE_TEMPLATE
    if _BASELINE_TEMPLATE is None:
        _BASELINE_TEMPLATE = _load_baseline_state()

    if not session_id or session_id not in _SESSIONS:
        sid = session_id or str(uuid.uuid4())
        # Sync new tabs to the active uploaded dataset when one has been loaded in this runtime
        source = _LAST_ACTIVE_STATE if _LAST_ACTIVE_STATE is not None else _BASELINE_TEMPLATE
        _SESSIONS[sid] = dict(source)
        return sid, _SESSIONS[sid]
    return session_id, _SESSIONS[session_id]


def _predict_probabilities(state: dict[str, Any], feature_df: pd.DataFrame) -> np.ndarray:
    n = len(feature_df)
    if n == 0:
        return np.empty(0, dtype=np.float32)
    out = np.empty(n, dtype=np.float32)
    batch = 50_000
    best_p = state["best_pipeline"]
    lr_p = state["lr_pipeline"]
    for start in range(0, n, batch):
        end = min(start + batch, n)
        chunk = feature_df.iloc[start:end]
        out[start:end] = np.clip(0.55 * best_p.predict_proba(chunk)[:, 1] + 0.45 * lr_p.predict_proba(chunk)[:, 1], 0.01, 0.99)
    return out


def _score_df_chunked(state: dict[str, Any], df_src: pd.DataFrame, defaults: dict[str, Any]) -> np.ndarray:
    n = len(df_src)
    if n == 0:
        return np.empty(0, dtype=np.float32)
    out = np.empty(n, dtype=np.float32)
    batch = 50_000
    for start in range(0, n, batch):
        end = min(start + batch, n)
        chunk_aligned, _ = align_model_dataframe(df_src.iloc[start:end], defaults)
        out[start:end] = _predict_probabilities(state, chunk_aligned[ALL_MODEL_FEATURES])
    return out


def _attach_scored_top100(state: dict[str, Any]) -> None:
    df = state["active_df"]
    defaults = state["benchmarks"]["defaults"]
    probs = _score_df_chunked(state, df, defaults)
    total = int(len(df))
    state["total_employees"] = total
    state["high_risk_count"] = int(np.sum(probs >= 0.55))
    state["moderate_risk_count"] = int(np.sum((probs >= 0.30) & (probs < 0.55)))
    state["avg_retention_pct"] = round(float(np.mean((1.0 - probs) * 100.0)), 2) if total else 0.0

    top_idx = np.argsort(-probs)[:100]
    top_100 = []
    for rank_idx, orig_idx in enumerate(top_idx, start=1):
        rec = df.iloc[int(orig_idx)].to_dict()
        prob_f = float(probs[int(orig_idx)])
        analysis = analyze_reasons(rec, state["benchmarks"], prob_f)
        raw_id = rec.get(ID_COL, int(orig_idx) + 1)
        try:
            emp_id: int | str = int(float(raw_id))
        except (TypeError, ValueError):
            emp_id = str(raw_id)

        attrs = {
            feat: (defaults[feat] if (rec.get(feat) is None or pd.isna(rec.get(feat))) else rec.get(feat))
            for feat in ALL_MODEL_FEATURES
        }
        top_100.append(
            {
                "rank": rank_idx,
                "employee_number": emp_id,
                "department": str(rec.get("Department", defaults["Department"])),
                "job_role": str(rec.get("JobRole", defaults["JobRole"])),
                "monthly_income": float(rec.get("MonthlyIncome", defaults["MonthlyIncome"])),
                "distance_from_home": float(rec.get("DistanceFromHome", defaults["DistanceFromHome"])),
                "over_time": str(rec.get("OverTime", defaults["OverTime"])),
                "years_at_company": float(rec.get("YearsAtCompany", defaults["YearsAtCompany"])),
                "attrition_risk_pct": analysis["attrition_risk_pct"],
                "retention_pct": analysis["retention_pct"],
                "risk_tier": analysis["risk_tier"],
                "top_reasons": [r["title"] for r in analysis["risk_reasons"][:3]],
                "analysis": analysis,
                "attributes": attrs,
            }
        )
    state["top_100"] = top_100


def _ingest_dataframe(state: dict[str, Any], df_raw: pd.DataFrame, filename: str, progress: gr.Progress | None = None) -> None:
    if df_raw.empty:
        raise ValueError("Uploaded file contains 0 rows.")

    df_raw = df_raw.copy()
    df_raw.columns = [str(c).strip() for c in df_raw.columns]
    canon_map = {col.lower(): col for col in ALL_MODEL_FEATURES + [TARGET_COL, ID_COL]}
    renamed = {}
    existing_lower = {c.lower() for c in df_raw.columns}
    for col in df_raw.columns:
        canon = canon_map.get(col.lower())
        if canon and canon not in df_raw.columns and canon.lower() in existing_lower:
            renamed[col] = canon
    if renamed:
        df_raw = df_raw.rename(columns=renamed)

    fallback_defaults = state["baseline_defaults"]
    if progress:
        progress(0.15, desc="Checking Attrition target & column schema...")

    has_valid_target = False
    if TARGET_COL in df_raw.columns:
        norm_target = normalize_attrition_series(df_raw[TARGET_COL])
        valid_mask = norm_target.isin(["Yes", "No"])
        if valid_mask.sum() >= 20:
            vc = norm_target[valid_mask].value_counts()
            has_valid_target = bool(len(vc) == 2 and vc.min() >= 2)

    if has_valid_target:
        if progress:
            progress(0.40, desc="Retraining all 13 models & recomputing EDA...")
        bundle = train_and_evaluate_dataset(df_raw, fallback_defaults=fallback_defaults)
        state["dataset_name"] = filename
        state["retrained"] = True
        state["best_model_name"] = bundle["best_model_name"]
        state["best_pipeline"] = bundle["best_pipeline"]
        state["lr_pipeline"] = bundle["lr_pipeline"]
        state["metrics_data"] = bundle["metrics_data"]
        state["benchmarks"] = bundle["benchmarks"]
        state["data_info"] = bundle["data_info"]
        state["eda"] = bundle["eda"]
        state["active_df"] = bundle["cleaned_df"]
        state["missing_columns_filled"] = bundle["missing_columns_filled"]
        extra = f" ({len(bundle['missing_columns_filled'])} missing cols filled)" if bundle["missing_columns_filled"] else ""
        state["retrain_note"] = (
            f"Retrained all 13 models, EDA, and benchmarks live on '{filename}' "
            f"(Winning Model: {bundle['best_model_name']}){extra}. "
            "Colab Sections 2–6 automatically sync to this uploaded file when re-run."
        )
    else:
        if progress:
            progress(0.40, desc="Scoring unlabeled rows in memory-safe chunks...")
        probs_preview = _score_df_chunked(state, df_raw, fallback_defaults)
        pred_vec = (probs_preview >= 0.50).astype(np.uint8)
        state["dataset_name"] = filename
        state["retrained"] = False
        state["data_info"] = compute_data_info(df_raw)
        state["eda"] = compute_eda_payload(df_raw, target_override=pred_vec)
        sample_slice = df_raw if len(df_raw) <= 100_000 else df_raw.iloc[:: max(1, len(df_raw) // 100_000)]
        state["benchmarks"] = compute_benchmarks_and_defaults(
            align_model_dataframe(sample_slice, fallback_defaults)[0], fallback_defaults
        )
        state["active_df"] = df_raw
        state["missing_columns_filled"] = []
        state["retrain_note"] = (
            f"'{filename}' has no 'Attrition' column — updated Data Info, EDA (using predicted >=50% risk), "
            f"and Top 10 risk scores using {state['best_model_name']}. "
            "Colab Sections 2–6 automatically sync to this uploaded file when re-run."
        )

    if progress:
        progress(0.80, desc="Ranking Top 10 highest-risk employees & risk drivers...")
    _attach_scored_top100(state)
    if progress:
        progress(1.0, desc="Done!")


# ==================== HTML & PLOTLY RENDERERS ====================


def _render_hero_html() -> str:
    return """
    <div class="tg-hero">
      <div class="tg-hero-badge">TalentGuard AI &middot; 13 Models &middot; Interactive EDA &middot; Live Simulator</div>
      <h1>See Who Might Leave Before They Quit</h1>
      <p>
        Upload any employee Excel or CSV sheet (from small teams up to <strong>1,000,000+ rows</strong>) to spot
        the Top 10 retention risks, explore cursor-hover EDA stories, benchmark all 13 models, and test live changes in Tab 2.
      </p>
    </div>
    """


def _render_kpi_html(state: dict[str, Any]) -> str:
    info = state["data_info"]
    best = state["metrics_data"]["models"][0]
    if info["has_attrition_col"]:
        attr_lbl = "Dataset Attrition Rate"
        attr_val = f"{info['attrition_rate_pct']}%"
        attr_sub = f"{info['attrition_yes']:,} Left vs {info['attrition_no']:,} Retained"
    else:
        split = state["eda"]["database_overview"]["attrition_split"]
        yes_p = split.get("Attrited (Yes)", 0)
        no_p = split.get("Retained (No)", 0)
        rate = round((yes_p / max(1, info["rows"])) * 100, 2)
        attr_lbl = "Predicted Attrition Rate"
        attr_val = f"{rate}%"
        attr_sub = f"{yes_p:,} High-Risk vs {no_p:,} Retained"

    return f"""
    <div class="tg-kpi-grid">
      <div class="tg-kpi-card">
        <div class="tg-kpi-lbl">Active Dataset</div>
        <div class="tg-kpi-val">{info['rows']:,} Employees</div>
        <div class="tg-kpi-sub">{info['columns']} attributes ({info['numeric_columns']} num / {info['categorical_columns']} cat)</div>
      </div>
      <div class="tg-kpi-card">
        <div class="tg-kpi-lbl">{attr_lbl}</div>
        <div class="tg-kpi-val" style="color:#dc2626">{attr_val}</div>
        <div class="tg-kpi-sub">{attr_sub}</div>
      </div>
      <div class="tg-kpi-card">
        <div class="tg-kpi-lbl">Top Model (ROC-AUC)</div>
        <div class="tg-kpi-val" style="color:#2563eb;font-size:19px">{html.escape(best['model'])}</div>
        <div class="tg-kpi-sub">ROC-AUC {best['roc_auc']:.4f} &middot; F1 {best['f1_score']:.4f}</div>
      </div>
      <div class="tg-kpi-card">
        <div class="tg-kpi-lbl">Loaded File &amp; Retention</div>
        <div class="tg-kpi-val" style="font-size:17px">{html.escape(state['dataset_name'])}</div>
        <div class="tg-kpi-sub">Avg Retention: <strong>{state['avg_retention_pct']}%</strong> &middot; {state['high_risk_count']:,} High Risk</div>
      </div>
    </div>
    <div class="tg-alert">{html.escape(state['retrain_note'])}</div>
    """


def _render_top10_html(state: dict[str, Any]) -> str:
    top_10 = state["top_100"][:10]
    podium_cards = []
    for i, emp in enumerate(top_10[:3]):
        tag = "URGENT PRIORITY" if i == 0 else "HIGH FLIGHT RISK"
        chips = "".join(
            f"<span style='background:#f1f5f9;border:1px solid #e2e8f0;color:#334155;font-size:12.5px;"
            f"padding:3px 9px;border-radius:999px'>{html.escape(r)}</span>"
            for r in (emp["top_reasons"] or ["Multiple Drivers"])
        )
        podium_cards.append(
            f"""
            <div class="tg-light-card" style="background:#ffffff;color:#0f172a;border:1px solid #e2e8f0;border-top:4px solid #dc2626;border-radius:14px;padding:16px">
              <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px">
                <div>
                  <span style="font-size:11.5px;font-weight:700;background:#fee2e2;color:#b91c1c;padding:3px 9px;border-radius:999px">
                    #{emp['rank']} {tag}
                  </span>
                  <div style="font-size:16px;font-weight:800;color:#0f172a;margin-top:8px">
                    Emp #{html.escape(str(emp['employee_number']))} &middot; {html.escape(emp['job_role'])}
                  </div>
                  <div style="font-size:14px;color:#475569">{html.escape(emp['department'])}</div>
                </div>
                <div style="text-align:right">
                  <div style="font-size:22px;font-weight:800;color:#dc2626">{emp['attrition_risk_pct']}%</div>
                  <div style="font-size:12.5px;color:#64748b">Leave Risk</div>
                </div>
              </div>
              <div style="height:7px;background:#f1f5f9;border-radius:999px;margin:10px 0;overflow:hidden">
                <div style="height:100%;width:{emp['attrition_risk_pct']}%;background:linear-gradient(90deg,#f59e0b,#dc2626)"></div>
              </div>
              <div style="font-size:14px;color:#334155;margin-bottom:8px">
                <b>${emp['monthly_income']:,.0f}/mo</b> &middot; {emp['distance_from_home']:.0f} km &middot;
                OT: {html.escape(emp['over_time'])} &middot; {emp['years_at_company']:.0f} yrs
              </div>
              <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px">{chips}</div>
              <div style="font-size:13.5px;font-weight:700;color:#059669">Retention Odds: {emp['retention_pct']}%</div>
            </div>
            """
        )

    rows_html = []
    for emp in top_10:
        badge_bg, badge_fg = ("#fee2e2", "#b91c1c") if emp["risk_tier"] == "High Risk" else ("#fef3c7", "#b45309")
        chips = "".join(
            f"<span style='background:#f8fafc;border:1px solid #cbd5e1;color:#334155;font-size:12.5px;"
            f"padding:2px 8px;border-radius:999px;display:inline-block;margin:2px'>{html.escape(r)}</span>"
            for r in (emp["top_reasons"] or ["Low Risk Margin"])
        )
        rows_html.append(
            f"""
            <tr style="border-bottom:1px solid #e2e8f0">
              <td style="padding:10px;font-weight:800;color:#0f172a">#{emp['rank']}</td>
              <td style="padding:10px"><b>Emp #{html.escape(str(emp['employee_number']))}</b><br>
                  <span style="font-size:13.5px;color:#475569">{html.escape(emp['job_role'])} ({html.escape(emp['department'])})</span></td>
              <td style="padding:10px"><b>${emp['monthly_income']:,.0f}/mo</b><br>
                  <span style="font-size:13.5px;color:#475569">{emp['distance_from_home']:.0f} km travel</span></td>
              <td style="padding:10px"><span style="font-size:12.5px;font-weight:700;background:#f1f5f9;color:#1e293b;padding:2px 8px;border-radius:999px">OT: {html.escape(emp['over_time'])}</span><br>
                  <span style="font-size:13.5px;color:#475569">{emp['years_at_company']:.0f} yrs tenure</span></td>
              <td style="padding:10px;min-width:155px">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
                  <b style="color:#dc2626">{emp['attrition_risk_pct']}%</b>
                  <span style="font-size:12px;font-weight:700;background:{badge_bg};color:{badge_fg};padding:2px 8px;border-radius:999px">{emp['risk_tier']}</span>
                </div>
                <div style="height:6px;background:#f1f5f9;border-radius:999px;overflow:hidden">
                  <div style="height:100%;width:{emp['attrition_risk_pct']}%;background:linear-gradient(90deg,#f59e0b,#dc2626)"></div>
                </div>
              </td>
              <td style="padding:10px;font-weight:800;color:#059669">{emp['retention_pct']}%</td>
              <td style="padding:10px">{chips}</td>
            </tr>
            """
        )

    return f"""
    <div>
      <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:12px">
        <span style="background:#eff6ff;color:#1d4ed8;padding:5px 12px;border-radius:999px;font-size:13.5px;font-weight:700">{state['total_employees']:,} Scanned</span>
        <span style="background:#fee2e2;color:#b91c1c;padding:5px 12px;border-radius:999px;font-size:13.5px;font-weight:700">{state['high_risk_count']:,} High Risk</span>
        <span style="background:#fef3c7;color:#b45309;padding:5px 12px;border-radius:999px;font-size:13.5px;font-weight:700">{state['moderate_risk_count']:,} Moderate Risk</span>
        <span style="background:#ecfdf5;color:#047857;padding:5px 12px;border-radius:999px;font-size:13.5px;font-weight:700">Avg Retention: {state['avg_retention_pct']}%</span>
      </div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px;margin-bottom:14px">
        {''.join(podium_cards)}
      </div>
      <div class="tg-light-card" style="background:#ffffff;color:#0f172a;border:1px solid #e2e8f0;border-radius:14px;overflow-x:auto">
        <table style="width:100%;border-collapse:collapse;font-size:14.5px;text-align:left;color:#0f172a">
          <thead>
            <tr style="background:#f8fafc;border-bottom:1px solid #e2e8f0;font-size:13px;color:#334155">
              <th style="padding:10px">Rank</th>
              <th style="padding:10px">Employee</th>
              <th style="padding:10px">Pay &amp; Commute</th>
              <th style="padding:10px">OT &amp; Tenure</th>
              <th style="padding:10px">Leave Risk Meter</th>
              <th style="padding:10px">Retention %</th>
              <th style="padding:10px">Possible Reasons</th>
            </tr>
          </thead>
          <tbody>{''.join(rows_html)}</tbody>
        </table>
      </div>
    </div>
    """


def _render_schema_health_html(state: dict[str, Any]) -> str:
    info = state["data_info"]
    total_cells = max(1, info["rows"] * info["columns"])
    completeness = round(100 - (info["missing_values"] / total_cells) * 100, 2)
    dup_free = round(100 - (info["duplicate_rows"] / max(1, info["rows"])) * 100, 2)
    num_pct = round((info["numeric_columns"] / max(1, info["columns"])) * 100)
    const_cnt = len(info.get("constant_columns", []))

    return f"""
    <div class="tg-light-card" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:8px 0 12px;color:#0f172a">
      <div style="background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:12px 15px;color:#0f172a">
        <div style="display:flex;justify-content:space-between;font-size:12.5px;font-weight:700;color:#334155"><span style="color:#334155">Data Completeness</span><span style="color:#0f172a">{completeness}%</span></div>
        <div style="font-size:17px;font-weight:800;color:#059669;margin:4px 0">{'100% Clean' if info['missing_values'] == 0 else f"{info['missing_values']:,} missing"}</div>
        <div style="height:6px;background:#f1f5f9;border-radius:999px;overflow:hidden"><div style="height:100%;width:{completeness}%;background:#059669"></div></div>
      </div>
      <div style="background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:12px 15px;color:#0f172a">
        <div style="display:flex;justify-content:space-between;font-size:12.5px;font-weight:700;color:#334155"><span style="color:#334155">Unique Rows</span><span style="color:#0f172a">{dup_free}%</span></div>
        <div style="font-size:17px;font-weight:800;color:#0f172a;margin:4px 0">{'No Duplicates' if info['duplicate_rows'] == 0 else f"{info['duplicate_rows']:,} duplicates"}</div>
        <div style="height:6px;background:#f1f5f9;border-radius:999px;overflow:hidden"><div style="height:100%;width:{dup_free}%;background:#2563eb"></div></div>
      </div>
      <div style="background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:12px 15px;color:#0f172a">
        <div style="display:flex;justify-content:space-between;font-size:12.5px;font-weight:700;color:#334155"><span style="color:#334155">Column Mix</span><span style="color:#0f172a">{num_pct}% Num</span></div>
        <div style="font-size:17px;font-weight:800;color:#0f172a;margin:4px 0">{info['numeric_columns']} Numeric / {info['categorical_columns']} Text</div>
        <div style="height:6px;background:#f1f5f9;border-radius:999px;overflow:hidden"><div style="height:100%;width:{num_pct}%;background:#06b6d4"></div></div>
      </div>
      <div style="background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:12px 15px;color:#0f172a">
        <div style="display:flex;justify-content:space-between;font-size:12.5px;font-weight:700;color:#334155"><span style="color:#334155">Schema Check</span><span style="color:#0f172a">{info['columns']} Cols</span></div>
        <div style="font-size:17px;font-weight:800;color:#0f172a;margin:4px 0">{const_cnt} Constant Columns</div>
        <div style="height:6px;background:#f1f5f9;border-radius:999px;overflow:hidden"><div style="height:100%;width:100%;background:#10b981"></div></div>
      </div>
    </div>
    """


def _schema_df(state: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(state["data_info"]["columns_info"]).rename(
        columns={
            "column": "Column",
            "dtype": "Type",
            "non_null": "Non-Null",
            "null_count": "Nulls",
            "unique": "Unique",
            "mean_or_mode": "Mean / Mode",
            "is_constant": "Constant",
        }
    )


def _query_dataframe(state: dict[str, Any], search: str, attrition: str, page: int, page_size: int = 12) -> tuple[pd.DataFrame, str, int]:
    df = state["active_df"]
    n = len(df)
    q = (search or "").strip().lower()
    use_attr = attrition in ("Yes", "No") and TARGET_COL in df.columns

    if not use_attr and not q:
        total = n
        max_page = max(1, (total + page_size - 1) // page_size)
        page = max(1, min(int(page), max_page))
        start = (page - 1) * page_size
        page_df = df.iloc[start : start + page_size].fillna("")
    else:
        mask = np.ones(n, dtype=bool)
        if use_attr:
            mask &= (normalize_attrition_series(df[TARGET_COL]) == attrition).to_numpy()
        if q:
            search_mask = np.zeros(n, dtype=bool)
            has_letters = any(ch.isalpha() for ch in q)
            for col in df.columns:
                if has_letters and pd.api.types.is_numeric_dtype(df[col]):
                    continue
                col_match = df[col].astype(str).str.lower().str.contains(q, regex=False, na=False).to_numpy()
                search_mask |= col_match
            mask &= search_mask
        matched_idx = np.flatnonzero(mask)
        total = int(len(matched_idx))
        max_page = max(1, (total + page_size - 1) // page_size)
        page = max(1, min(int(page), max_page))
        start = (page - 1) * page_size
        page_df = df.iloc[matched_idx[start : start + page_size]].fillna("")

    info_html = f"<div style='padding:8px 0;font-size:14px;color:var(--body-text-color-subdued, #334155)'><b>Page {page:,} of {max_page:,}</b> ({total:,} matching rows)</div>"
    return page_df, info_html, page


def _build_eda_figures_and_stories(state: dict[str, Any]) -> tuple[go.Figure, str, go.Figure, str, go.Figure, str]:
    db = state["eda"]["database_overview"]
    e8 = state["eda"]["essential_8"]

    # Figure 1: Database Visual Representation
    fig_db = make_subplots(
        rows=2, cols=2,
        specs=[[{"type": "domain"}, {"type": "xy"}], [{"type": "xy"}, {"type": "xy"}]],
        subplot_titles=(
            "Overall Workforce Attrition Split",
            "Department Headcount vs Attrition",
            "Job Role Retention vs Attrition",
            "Top Numerical Drivers Correlated with Attrition",
        ),
        vertical_spacing=0.22,
        horizontal_spacing=0.14,
    )
    split = db["attrition_split"]
    fig_db.add_trace(
        go.Pie(
            labels=list(split.keys()), values=list(split.values()), hole=0.56,
            marker=dict(colors=["#059669", "#dc2626"]), showlegend=False,
            hovertemplate="<b>%{label}</b><br>Employees: %{value:,} (%{percent})<extra></extra>",
        ),
        row=1, col=1,
    )
    dept = db["department_breakdown"]
    fig_db.add_trace(go.Bar(name="Retained", x=dept["labels"], y=dept["retained"], marker_color="#10b981", hovertemplate="<b>%{x}</b><br>Retained: %{y:,}<extra></extra>"), row=1, col=2)
    fig_db.add_trace(go.Bar(name="Attrited", x=dept["labels"], y=dept["attrited"], marker_color="#ef4444", customdata=dept["attrition_rate"], hovertemplate="<b>%{x}</b><br>Attrited: %{y:,}<br>Rate: %{customdata:.2f}%<extra></extra>"), row=1, col=2)

    jr = db["jobrole_breakdown"]
    fig_db.add_trace(go.Bar(name="Retained", y=jr["labels"], x=jr["retained"], orientation="h", marker_color="#2563eb", showlegend=False, hovertemplate="<b>%{y}</b><br>Retained: %{x:,}<extra></extra>"), row=2, col=1)
    fig_db.add_trace(go.Bar(name="Attrited", y=jr["labels"], x=jr["attrited"], orientation="h", marker_color="#dc2626", showlegend=False, customdata=jr["attrition_rate"], hovertemplate="<b>%{y}</b><br>Attrited: %{x:,}<br>Attrition Rate: %{customdata:.2f}%<extra></extra>"), row=2, col=1)

    corrs = db["correlations_with_attrition"]
    fig_db.add_trace(
        go.Bar(y=corrs["features"], x=corrs["values"], orientation="h", marker_color=["#2563eb" if v < 0 else "#dc2626" for v in corrs["values"]], showlegend=False,
               hovertemplate="<b>%{y}</b><br>Correlation: %{x:+.4f}<extra></extra>"),
        row=2, col=2,
    )
    fig_db.update_layout(
        barmode="stack", height=760, template="plotly_white",
        font=dict(family="Inter, Arial, sans-serif", size=12.5),
        margin=dict(t=65, b=45, l=150, r=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
    )

    db_bullets = []
    if dept["labels"]:
        top_i = max(range(len(dept["labels"])), key=lambda i: dept["attrition_rate"][i])
        low_i = min(range(len(dept["labels"])), key=lambda i: dept["attrition_rate"][i])
        db_bullets.append(f"<li><b>Department Spotlight:</b> {html.escape(dept['labels'][top_i])} leads turnover at <b>{dept['attrition_rate'][top_i]}%</b> vs <b>{dept['attrition_rate'][low_i]}%</b> in {html.escape(dept['labels'][low_i])}.</li>")
    if jr["labels"]:
        jr_i = max(range(len(jr["labels"])), key=lambda i: jr["attrition_rate"][i])
        db_bullets.append(f"<li><b>Role Exposure:</b> {html.escape(jr['labels'][jr_i])} sees the highest exit rate at <b>{jr['attrition_rate'][jr_i]}%</b> ({jr['attrited'][jr_i]:,} exits).</li>")
    if corrs["features"]:
        db_bullets.append(f"<li><b>Strongest Pulls:</b> <b>{html.escape(corrs['features'][0])}</b> ({corrs['values'][0]:+.3f}) protects retention while <b>{html.escape(corrs['features'][-1])}</b> ({corrs['values'][-1]:+.3f}) increases turnover risk.</li>")
    story_db = f"<div class='tg-story-box'><b>Database Insights (Hover any chart above to inspect exact counts)</b><ul style='margin:6px 0 0;padding-left:18px'>{''.join(db_bullets)}</ul></div>"

    # Figure 2: Essential Attributes 1-4
    fig_e1 = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "1. Avg Commute Distance by Job Role & Attrition",
            "2. Avg Monthly Income by Education & Attrition",
            "3. OverTime vs Attrition Rate (%)",
            "4. Job Satisfaction vs Attrition Rate (%)",
        ),
        vertical_spacing=0.24,
        horizontal_spacing=0.12,
    )
    d1 = e8["distance_by_role_attrition"]
    fig_e1.add_trace(go.Bar(name="Retained", x=d1["roles"], y=d1["no_avg_distance"], marker_color="#2563eb", hovertemplate="<b>%{x}</b><br>Stayers Avg: %{y:.1f} km<extra></extra>"), row=1, col=1)
    fig_e1.add_trace(go.Bar(name="Attrited", x=d1["roles"], y=d1["yes_avg_distance"], marker_color="#dc2626", hovertemplate="<b>%{x}</b><br>Leavers Avg: %{y:.1f} km<extra></extra>"), row=1, col=1)

    d2 = e8["income_by_education_attrition"]
    fig_e1.add_trace(go.Bar(name="Retained Pay", x=d2["education_levels"], y=d2["no_avg_income"], marker_color="#059669", hovertemplate="<b>%{x}</b><br>Stayers Avg: $%{y:,.0f}/mo<extra></extra>"), row=1, col=2)
    fig_e1.add_trace(go.Bar(name="Attrited Pay", x=d2["education_levels"], y=d2["yes_avg_income"], marker_color="#f97316", hovertemplate="<b>%{x}</b><br>Leavers Avg: $%{y:,.0f}/mo<extra></extra>"), row=1, col=2)

    d3 = e8["overtime"]
    fig_e1.add_trace(go.Bar(x=d3["labels"], y=d3["attrition_rate"], marker_color=["#2563eb", "#dc2626"], showlegend=False, customdata=list(zip(d3["attrited"], d3["total"])), hovertemplate="<b>OverTime: %{x}</b><br>Rate: %{y:.2f}% (%{customdata[0]:,} of %{customdata[1]:,})<extra></extra>"), row=2, col=1)
    d4 = e8["job_satisfaction"]
    fig_e1.add_trace(go.Bar(x=d4["labels"], y=d4["attrition_rate"], marker_color="#f59e0b", showlegend=False, customdata=list(zip(d4["attrited"], d4["total"])), hovertemplate="<b>%{x}</b><br>Rate: %{y:.2f}% (%{customdata[0]:,} of %{customdata[1]:,})<extra></extra>"), row=2, col=2)

    fig_e1.update_layout(
        barmode="group", height=760, template="plotly_white",
        font=dict(family="Inter, Arial, sans-serif", size=12.5),
        margin=dict(t=65, b=95, l=60, r=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
    )
    fig_e1.update_xaxes(tickangle=-25, row=1, col=1)
    fig_e1.update_xaxes(tickangle=-15, row=1, col=2)
    fig_e1.update_yaxes(title_text="Distance (km)", row=1, col=1)
    fig_e1.update_yaxes(title_text="Monthly Pay ($)", row=1, col=2)
    fig_e1.update_yaxes(title_text="Attrition Rate (%)", row=2, col=1)
    fig_e1.update_yaxes(title_text="Attrition Rate (%)", row=2, col=2)

    def _ext(blk: dict[str, Any]) -> tuple[str, float, str, float]:
        lbls, rts = blk.get("labels", []), blk.get("attrition_rate", [])
        if not lbls:
            return ("N/A", 0.0, "N/A", 0.0)
        hi = max(range(len(rts)), key=lambda i: rts[i])
        lo = min(range(len(rts)), key=lambda i: rts[i])
        return (lbls[hi], rts[hi], lbls[lo], rts[lo])

    s1_bullets = []
    if d1["roles"]:
        s1_bullets.append(f"<li><b>Commute Distance:</b> {html.escape(d1['roles'][0])} leavers average <b>{d1['yes_avg_distance'][0]} km</b> vs {d1['no_avg_distance'][0]} km for stayers.</li>")
    if d2["education_levels"]:
        gaps = [(d2["education_levels"][i], d2["no_avg_income"][i] - d2["yes_avg_income"][i]) for i in range(len(d2["education_levels"]))]
        tg = max(gaps, key=lambda t: t[1])
        if tg[1] > 0:
            s1_bullets.append(f"<li><b>Pay vs Education:</b> Biggest shortfall in <b>{html.escape(tg[0])}</b> (${tg[1]:,.0f}/mo below stayers).</li>")
    if d3["labels"]:
        om = dict(zip(d3["labels"], d3["attrition_rate"]))
        yr, nr = om.get("Yes", 0.0), om.get("No", 0.0)
        s1_bullets.append(f"<li><b>OverTime Impact:</b> Working overtime drives <b>{yr}%</b> exits vs <b>{nr}%</b> without overtime ({round(yr/nr, 1) if nr else 0}x).</li>")
    jh, jhr, jl, jlr = _ext(d4)
    s1_bullets.append(f"<li><b>Job Satisfaction:</b> Peak turnover at <b>{html.escape(jh)}</b> ({jhr}% vs {jlr}% at {html.escape(jl)}).</li>")
    story_e1 = f"<div class='tg-story-box'><b>Attributes 1–4 Takeaways</b><ul style='margin:6px 0 0;padding-left:18px'>{''.join(s1_bullets)}</ul></div>"

    # Figure 3: Essential Attributes 5-8
    fig_e2 = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "5. Environment Satisfaction vs Attrition Rate (%)",
            "6. Work-Life Balance vs Attrition Rate (%)",
            "7. Years At Company (1–2 Yr Critical Window)",
            "8. Age Groups vs Attrition Rate (%)",
        ),
        vertical_spacing=0.22,
        horizontal_spacing=0.12,
    )
    for (blk, clr), r, c in [
        ((e8["environment_satisfaction"], "#8b5cf6"), 1, 1),
        ((e8["work_life_balance"], "#06b6d4"), 1, 2),
        ((e8["years_at_company"], "#ef4444"), 2, 1),
        ((e8["age_distribution"], "#3b82f6"), 2, 2),
    ]:
        fig_e2.add_trace(
            go.Bar(x=blk["labels"], y=blk["attrition_rate"], marker_color=clr, showlegend=False,
                   customdata=list(zip(blk["attrited"], blk["total"])),
                   hovertemplate="<b>%{x}</b><br>Rate: %{y:.2f}% (%{customdata[0]:,} of %{customdata[1]:,})<extra></extra>"),
            row=r, col=c,
        )
        fig_e2.update_yaxes(title_text="Attrition Rate (%)", row=r, col=c)

    fig_e2.update_layout(height=700, template="plotly_white", font=dict(family="Inter, Arial, sans-serif", size=12.5), margin=dict(t=65, b=55, l=60, r=25))

    eh, ehr, el, elr = _ext(e8["environment_satisfaction"])
    wh, whr, wl, wlr = _ext(e8["work_life_balance"])
    th, thr, _, _ = _ext(e8["years_at_company"])
    ah, ahr, al, alr = _ext(e8["age_distribution"])
    story_e2 = f"""
    <div class='tg-story-box'>
      <b>Attributes 5–8 Takeaways</b>
      <ul style='margin:6px 0 0;padding-left:18px'>
        <li><b>Environment Climate:</b> Turnover jumps to <b>{ehr}%</b> in {html.escape(eh)} vs {elr}% in {html.escape(el)}.</li>
        <li><b>Work-Life Balance:</b> {html.escape(wh)} reaches <b>{whr}%</b> exit rate vs {wlr}% in {html.escape(wl)}.</li>
        <li><b>Early IT Window:</b> Highest attrition hits at <b>{html.escape(th)}</b> ({thr}% exits).</li>
        <li><b>Age Profile:</b> Ages <b>{html.escape(ah)}</b> exit most frequently ({ahr}%), cooling to {alr}% in {html.escape(al)}.</li>
      </ul>
    </div>
    """
    return fig_db, story_db, fig_e1, story_e1, fig_e2, story_e2


def _render_champion_arena_html(state: dict[str, Any]) -> str:
    models = state["metrics_data"]["models"]
    win_auc = max(models, key=lambda m: m["roc_auc"])
    win_f1 = max(models, key=lambda m: m["f1_score"])
    regs = [m for m in models if m["type"] == "Regression"]
    win_reg = max(regs, key=lambda m: m["r2_score"]) if regs else models[0]
    return f"""
    <div class="tg-light-card" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin:8px 0 12px">
      <div style="background:linear-gradient(135deg,#eff6ff,#ffffff);border:1px solid #bfdbfe;border-radius:12px;padding:15px">
        <div style="font-size:12px;font-weight:700;text-transform:uppercase;color:#1d4ed8">Top ROC-AUC Champion</div>
        <div style="font-size:18px;font-weight:800;color:#0f172a;margin-top:4px">{html.escape(win_auc['model'])}</div>
        <div style="font-size:14px;color:#475569;margin-top:4px">ROC-AUC <b>{win_auc['roc_auc']:.4f}</b> &middot; Acc {win_auc['accuracy']:.4f}</div>
      </div>
      <div style="background:linear-gradient(135deg,#ecfdf5,#ffffff);border:1px solid #a7f3d0;border-radius:12px;padding:15px">
        <div style="font-size:12px;font-weight:700;text-transform:uppercase;color:#047857">Best Precision / Recall Balance</div>
        <div style="font-size:18px;font-weight:800;color:#0f172a;margin-top:4px">{html.escape(win_f1['model'])}</div>
        <div style="font-size:14px;color:#475569;margin-top:4px">F1 Score <b>{win_f1['f1_score']:.4f}</b> &middot; Recall {win_f1['recall']:.4f}</div>
      </div>
      <div style="background:linear-gradient(135deg,#fefce8,#ffffff);border:1px solid #fde68a;border-radius:12px;padding:15px">
        <div style="font-size:12px;font-weight:700;text-transform:uppercase;color:#b45309">Best Regression Fit</div>
        <div style="font-size:18px;font-weight:800;color:#0f172a;margin-top:4px">{html.escape(win_reg['model'])}</div>
        <div style="font-size:14px;color:#475569;margin-top:4px">R&sup2; <b>{win_reg['r2_score']:.4f}</b> &middot; RMSE {win_reg['rmse']:.4f}</div>
      </div>
    </div>
    """


def _build_models_df_and_plot(state: dict[str, Any], filter_val: str = "All 13 Models") -> tuple[pd.DataFrame, go.Figure]:
    models = state["metrics_data"]["models"]
    if filter_val == "Classification (10)":
        shown = [m for m in models if m["type"] == "Classification"]
    elif filter_val == "Regression (3)":
        shown = [m for m in models if m["type"] == "Regression"]
    else:
        shown = models

    table_df = pd.DataFrame(
        [
            {
                "Rank": i + 1,
                "Model": m["model"],
                "Type": m["type"],
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "Specificity": m["specificity"],
                "F1 Score": m["f1_score"],
                "ROC-AUC": m["roc_auc"],
                "R2 Score": m["r2_score"],
                "MAE": m["mae"],
                "RMSE": m["rmse"],
            }
            for i, m in enumerate(shown)
        ]
    )

    fig = make_subplots(rows=1, cols=2, subplot_titles=("ROC Curves (Top 6 Models)", "Model Comparison (ROC-AUC, F1, Accuracy)"), horizontal_spacing=0.12)
    for m in models[:6]:
        roc = m.get("roc_curve", {"fpr": [0, 1], "tpr": [0, 1]})
        fig.add_trace(
            go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", name=f"{m['model']} ({m['roc_auc']:.3f})",
                       hovertemplate=f"<b>{m['model']}</b><br>FPR: %{{x:.2f}} | TPR: %{{y:.2f}}<extra></extra>"),
            row=1, col=1,
        )
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="#94a3b8")), row=1, col=1)

    short = [m["model"].replace(" Classifier", "").replace(" Regressor", " Reg") for m in shown]
    fig.add_trace(go.Bar(name="ROC-AUC", x=short, y=[m["roc_auc"] for m in shown], marker_color="#2563eb", showlegend=False, hovertemplate="<b>%{x}</b><br>ROC-AUC: %{y:.4f}<extra></extra>"), row=1, col=2)
    fig.add_trace(go.Bar(name="F1 Score", x=short, y=[m["f1_score"] for m in shown], marker_color="#059669", showlegend=False, hovertemplate="<b>%{x}</b><br>F1 Score: %{y:.4f}<extra></extra>"), row=1, col=2)
    fig.add_trace(go.Bar(name="Accuracy", x=short, y=[m["accuracy"] for m in shown], marker_color="#94a3b8", showlegend=False, hovertemplate="<b>%{x}</b><br>Accuracy: %{y:.4f}<extra></extra>"), row=1, col=2)

    fig.update_layout(barmode="group", height=460, template="plotly_white", font=dict(family="Inter, Arial, sans-serif", size=12.5), margin=dict(t=55, b=105, l=55, r=20), legend=dict(font=dict(size=11)))
    fig.update_xaxes(title_text="False Positive Rate", row=1, col=1)
    fig.update_yaxes(title_text="True Positive Rate", row=1, col=1)
    fig.update_xaxes(tickangle=-32, row=1, col=2)
    fig.update_yaxes(title_text="Score (0–1)", range=[0, 1.05], row=1, col=2)
    return table_df, fig


def _render_svg_gauge(ret_pct: float, risk_pct: float, active_model: str) -> str:
    """Instant crisp SVG semicircular gauge (no Plotly re-render lag, zero overlap behind meter)."""
    clamped = max(0.0, min(100.0, float(ret_pct)))
    theta = math.pi * (1.0 - clamped / 100.0)
    cx, cy, r = 140.0, 138.0, 102.0
    ex = cx + r * math.cos(theta)
    ey = cy - r * math.sin(theta)
    nx = cx + 78.0 * math.cos(theta)
    ny = cy - 78.0 * math.sin(theta)
    bar_color = "#dc2626" if risk_pct >= 55 else "#f59e0b" if risk_pct >= 30 else "#059669"

    # Precomputed zone breakpoints at 45% and 70% along clockwise top semicircle
    p45_x = cx + r * math.cos(math.pi * (1.0 - 0.45))
    p45_y = cy - r * math.sin(math.pi * (1.0 - 0.45))
    p70_x = cx + r * math.cos(math.pi * (1.0 - 0.70))
    p70_y = cy - r * math.sin(math.pi * (1.0 - 0.70))

    return f"""
    <div style="text-align:center;padding:8px 0 4px;background:#ffffff;border:1px solid #e2e8f0;border-radius:14px;margin-bottom:10px">
      <div style="font-size:13.5px;font-weight:700;color:#334155;margin-bottom:2px">
        Active Model: <span style="color:#1d4ed8">{html.escape(active_model)}</span>
      </div>
      <svg viewBox="0 0 280 160" style="width:100%;max-width:290px;height:auto;display:block;margin:0 auto" role="img" aria-label="Workforce Retention Gauge">
        <path d="M 38 138 A 102 102 0 0 1 {p45_x:.1f} {p45_y:.1f}" fill="none" stroke="#fecaca" stroke-width="20" stroke-linecap="butt"/>
        <path d="M {p45_x:.1f} {p45_y:.1f} A 102 102 0 0 1 {p70_x:.1f} {p70_y:.1f}" fill="none" stroke="#fde68a" stroke-width="20" stroke-linecap="butt"/>
        <path d="M {p70_x:.1f} {p70_y:.1f} A 102 102 0 0 1 242 138" fill="none" stroke="#bbf7d0" stroke-width="20" stroke-linecap="butt"/>
        <path d="M 38 138 A 102 102 0 0 1 {ex:.1f} {ey:.1f}" fill="none" stroke="{bar_color}" stroke-width="11" stroke-linecap="round"/>
        <line x1="140" y1="138" x2="{nx:.1f}" y2="{ny:.1f}" stroke="#0f172a" stroke-width="3.5" stroke-linecap="round"/>
        <circle cx="140" cy="138" r="6.5" fill="#0f172a"/>
        <text x="20" y="143" font-size="11.5" font-weight="700" fill="#475569">0%</text>
        <text x="131" y="20" font-size="11.5" font-weight="700" fill="#475569">50%</text>
        <text x="247" y="143" font-size="11.5" font-weight="700" fill="#475569">100%</text>
      </svg>
    </div>
    """


def _render_simulator_outputs(state: dict[str, Any], attr_values: list[Any]) -> str:
    defaults = state["benchmarks"]["defaults"]
    attrs = {feat: val for feat, val in zip(ALL_MODEL_FEATURES, attr_values)}
    frame = prepare_feature_frame([attrs], defaults)
    prob = float(_predict_probabilities(state, frame)[0])
    res = analyze_reasons(attrs, state["benchmarks"], prob)

    ret_pct = res["retention_pct"]
    risk_pct = res["attrition_risk_pct"]
    tier = res["risk_tier"]
    gauge_svg = _render_svg_gauge(ret_pct, risk_pct, state["best_model_name"])

    input_inc = float(attrs.get("MonthlyIncome", defaults["MonthlyIncome"]))
    peer_med = float(res["peer_median_income"])
    gap = float(res["income_vs_peer_pct"])
    gap_sign = "+" if gap >= 0 else ""

    drivers = "".join(
        f"<div style='padding:9px 12px;border-left:3px solid #dc2626;background:#fef2f2;color:#1e293b;border-radius:8px;margin-bottom:7px;font-size:14px'>"
        f"<b style='color:#991b1b'>{html.escape(r['title'])}</b> ({html.escape(r['severity'])}): {html.escape(r['detail'])}</div>"
        for r in res["risk_reasons"]
    )
    prot = "".join(
        f"<div style='padding:9px 12px;border-left:3px solid #059669;background:#ecfdf5;color:#1e293b;border-radius:8px;margin-bottom:7px;font-size:14px'>"
        f"<b style='color:#065f46'>{html.escape(r['title'])}</b>: {html.escape(r['detail'])}</div>"
        for r in res["protective_factors"]
    )
    actions = "".join(f"<li style='margin-bottom:4px;color:#1e293b'>{html.escape(a)}</li>" for a in res["recommended_actions"])

    return f"""
    <div>
      {gauge_svg}
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:4px 0 12px">
        <div style="background:#ecfdf5;color:#065f46;border-radius:12px;padding:12px;text-align:center">
          <div style="font-size:13px;color:#047857;font-weight:700">Retention Likelihood</div>
          <div style="font-size:28px;font-weight:800;color:#059669">{ret_pct}%</div>
        </div>
        <div style="background:#fef2f2;color:#991b1b;border-radius:12px;padding:12px;text-align:center">
          <div style="font-size:13px;color:#b91c1c;font-weight:700">Attrition Risk ({html.escape(tier)})</div>
          <div style="font-size:28px;font-weight:800;color:#dc2626">{risk_pct}%</div>
        </div>
      </div>
      <div class="tg-light-card" style="background:#f8fafc;color:#1e293b;border:1px solid #e2e8f0;border-radius:10px;padding:11px 14px;font-size:14px;margin-bottom:12px">
        <b>Salary vs Company Peer Median:</b> ${input_inc:,.0f}/mo vs ${peer_med:,.0f}/mo
        (<b>{gap_sign}{gap}%</b> vs same JobLevel &amp; JobRole peers)
      </div>
      <div style="font-size:15px;font-weight:800;color:#0f172a;margin:10px 0 6px">Possible Reasons (Risk Drivers)</div>
      {drivers}
      <div style="font-size:15px;font-weight:800;color:#0f172a;margin:12px 0 6px">Protective Factors</div>
      {prot or "<div style='font-size:14px;color:#334155'>None active at current settings.</div>"}
      <div style="font-size:15px;font-weight:800;color:#0f172a;margin:12px 0 6px">Recommended HR Actions</div>
      <ul style="margin:0;padding-left:18px;font-size:14px;color:#1e293b">{actions}</ul>
    </div>
    """


def _top10_choices(state: dict[str, Any]) -> list[tuple[str, int]]:
    return [
        (f"#{e['rank']} | Emp #{e['employee_number']} — {e['job_role']} (Risk {e['attrition_risk_pct']}%)", idx)
        for idx, e in enumerate(state["top_100"][:25])
    ]


def _clamp_int(val: Any, lo: int, hi: int, fb: int) -> int:
    try:
        return max(lo, min(hi, int(round(float(val)))))
    except (TypeError, ValueError):
        return fb


def _extract_attr_values(state: dict[str, Any], override: dict[str, Any] | None = None) -> list[Any]:
    defaults = state["benchmarks"]["defaults"]
    src = {**defaults, **(override or {})}
    ranges = {
        "Age": (18, 65), "DailyRate": (100, 1600), "DistanceFromHome": (1, 40),
        "Education": (1, 5), "EnvironmentSatisfaction": (1, 4), "HourlyRate": (25, 120),
        "JobInvolvement": (1, 4), "JobLevel": (1, 5), "JobSatisfaction": (1, 4),
        "MonthlyIncome": (500, 25000), "MonthlyRate": (2000, 28000), "NumCompaniesWorked": (0, 15),
        "PercentSalaryHike": (10, 30), "PerformanceRating": (1, 4), "RelationshipSatisfaction": (1, 4),
        "StockOptionLevel": (0, 3), "TotalWorkingYears": (0, 45), "TrainingTimesLastYear": (0, 10),
        "WorkLifeBalance": (1, 4), "YearsAtCompany": (0, 40), "YearsInCurrentRole": (0, 25),
        "YearsSinceLastPromotion": (0, 20), "YearsWithCurrManager": (0, 20),
    }
    vals = []
    for feat in ALL_MODEL_FEATURES:
        if feat in ranges:
            lo, hi = ranges[feat]
            vals.append(_clamp_int(src.get(feat), lo, hi, int(defaults.get(feat, lo))))
        else:
            vals.append(str(src.get(feat, defaults.get(feat, ""))))
    return vals


def build_gradio_app() -> tuple[gr.Blocks, dict[str, Any]]:
    """Construct the complete two-tab TalentGuard Gradio dashboard + version-safe styling kwargs."""
    _, init_state = _get_session(None)
    cat_opts = init_state["benchmarks"]["categorical_options"]
    init_vals = _extract_attr_values(init_state)

    def _cat_choices(col: str, fb: list[str]) -> list[str]:
        opts = list(cat_opts.get(col, [])) or list(fb)
        d = str(init_state["benchmarks"]["defaults"].get(col, opts[0]))
        if d not in opts:
            opts.append(d)
        return opts

    def _ord_choices(col: str) -> list[tuple[str, int]]:
        return [(f"{k} - {v}", k) for k, v in ORDINAL_LABELS[col].items()]

    block_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs: dict[str, Any] = {"title": "TalentGuard AI — Employee Attrition & Retention Predictor"}
    launch_style_kwargs: dict[str, Any] = {}
    if "css" in block_params and "theme" in block_params:
        blocks_kwargs["css"] = CUSTOM_CSS
        blocks_kwargs["theme"] = gr.themes.Soft(primary_hue="blue", neutral_hue="slate")
    else:
        launch_style_kwargs["css"] = CUSTOM_CSS
        launch_style_kwargs["theme"] = gr.themes.Soft(primary_hue="blue", neutral_hue="slate")

    with gr.Blocks(**blocks_kwargs) as demo:
        session_id_state = gr.State(value="")
        df_page_state = gr.State(value=1)

        gr.HTML(_render_hero_html())
        kpi_banner = gr.HTML(_render_kpi_html(init_state))

        with gr.Tabs(selected="tab1") as main_tabs:
            # ==================== TAB 1 ====================
            with gr.Tab("1. Upload, Top 10 Risk, Data & EDA", id="tab1"):
                gr.HTML("<div class='tg-section-title'>1. Upload Employee Excel / CSV Sheet</div><div class='tg-section-sub'>Upload any labeled or unlabeled sheet up to 1M+ rows to update models, EDA, Data Info, and Top 10 predictions.</div>")
                with gr.Row():
                    upload_file = gr.File(label="Drop Excel / CSV File (.xlsx, .xls, .csv)", file_types=[".xlsx", ".xls", ".csv"], scale=2)
                    with gr.Column(scale=1):
                        btn_sample = gr.Button("Load & Retrain on Sample Excel (450 rows)", variant="primary")
                        btn_ext5000 = gr.Button("Load Extended 5,000-Row Sheet", variant="secondary")
                        dl_sample = gr.DownloadButton("Download Sample Excel", value=str(SAMPLE_EXCEL_PATH) if SAMPLE_EXCEL_PATH.exists() else None, variant="secondary")
                        btn_reset = gr.Button("Reset Baseline (1,470 rows)", variant="secondary")

                gr.HTML("<div class='tg-section-title'>2. Top 10 Employees at Highest Flight Risk</div>")
                with gr.Row():
                    top10_inspect_dd = gr.Dropdown(label="Select Top Risk Employee to Simulate", choices=_top10_choices(init_state), value=0, scale=3)
                    btn_analyze_top = gr.Button("Analyze Selected Employee in Tab 2 ->", variant="primary", scale=1)
                top10_html = gr.HTML(_render_top10_html(init_state))

                gr.HTML("<div class='tg-section-title'>3. Schema Health &amp; Data Frame Explorer</div>")
                schema_health_html = gr.HTML(_render_schema_health_html(init_state))
                with gr.Row():
                    df_search = gr.Textbox(label="Search Rows", placeholder="Filter by ID, Role, Department, OverTime...", scale=3)
                    df_attr_filter = gr.Dropdown(label="Attrition Filter", choices=["All", "Yes", "No"], value="All", scale=1)
                with gr.Row():
                    btn_prev_pg = gr.Button("Prev Page", scale=1)
                    df_page_info = gr.HTML("<div style='padding:8px 0;font-size:14px'><b>Page 1</b></div>")
                    btn_next_pg = gr.Button("Next Page", scale=1)
                init_df_page, init_pg_html, _ = _query_dataframe(init_state, "", "All", 1)
                df_table = gr.Dataframe(value=init_df_page, interactive=False, wrap=True)
                with gr.Accordion("Column-by-Column Schema & Summary Stats (Dtype, Non-Null, Mean / Mode)", open=False):
                    schema_table = gr.Dataframe(value=_schema_df(init_state), interactive=False)

                gr.HTML("<div class='tg-section-title'>4. Interactive Exploratory Data Analysis (Cursor Hover + Stories)</div>")
                fig_db0, st_db0, fig_e10, st_e10, fig_e20, st_e20 = _build_eda_figures_and_stories(init_state)
                with gr.Tabs():
                    with gr.Tab("Database Overview"):
                        eda_db_plot = gr.Plot(value=fig_db0)
                        eda_db_story = gr.HTML(value=st_db0)
                    with gr.Tab("Essential Attributes 1–4 (Commute, Pay, OT, Job Sat)"):
                        eda_e1_plot = gr.Plot(value=fig_e10)
                        eda_e1_story = gr.HTML(value=st_e10)
                    with gr.Tab("Essential Attributes 5–8 (Climate, Balance, Tenure, Age)"):
                        eda_e2_plot = gr.Plot(value=fig_e20)
                        eda_e2_story = gr.HTML(value=st_e20)

                gr.HTML("<div class='tg-section-title'>5. All 13 Classification &amp; Regression Models</div>")
                models_arena_html = gr.HTML(_render_champion_arena_html(init_state))
                model_filter_radio = gr.Radio(choices=["All 13 Models", "Classification (10)", "Regression (3)"], value="All 13 Models", label="Filter Models")
                init_models_df, init_models_fig = _build_models_df_and_plot(init_state)
                models_table = gr.Dataframe(value=init_models_df, interactive=False)
                models_plot = gr.Plot(value=init_models_fig)

            # ==================== TAB 2 ====================
            with gr.Tab("2. Live Predictor & Reasons", id="tab2"):
                gr.HTML("<div class='tg-section-title'>Employee Profile Simulator</div><div class='tg-section-sub'>Adjust any attribute or quick-load an uploaded row — Workforce Retention % and reasons update live on the right.</div>")
                with gr.Row():
                    sim_quick_dd = gr.Dropdown(label="Quick-Load Top Risk Employee", choices=_top10_choices(init_state), value=0, scale=3)
                    btn_preset_star = gr.Button("Balanced Star", variant="secondary")
                    btn_preset_ot = gr.Button("Overworked Commuter", variant="secondary")
                    btn_preset_underpaid = gr.Button("Underpaid Rookie", variant="secondary")
                    btn_preset_stalled = gr.Button("Stalled Mid-Tenure", variant="secondary")
                    btn_preset_reset = gr.Button("Reset Medians", variant="secondary")

                with gr.Row(equal_height=False):
                    with gr.Column(scale=6):
                        with gr.Accordion("1. Role, Tenure & Commute Factors", open=True):
                            with gr.Row():
                                c_Department = gr.Dropdown(_cat_choices("Department", ["Research & Development", "Sales", "Human Resources"]), value=init_vals[ALL_MODEL_FEATURES.index("Department")], label="Department", allow_custom_value=True)
                                c_JobRole = gr.Dropdown(_cat_choices("JobRole", ["Sales Executive"]), value=init_vals[ALL_MODEL_FEATURES.index("JobRole")], label="Job Role", allow_custom_value=True)
                                c_JobLevel = gr.Slider(1, 5, step=1, value=init_vals[ALL_MODEL_FEATURES.index("JobLevel")], label="Job Level (1–5)")
                            with gr.Row():
                                c_OverTime = gr.Radio(_cat_choices("OverTime", ["No", "Yes"]), value=init_vals[ALL_MODEL_FEATURES.index("OverTime")], label="OverTime")
                                c_BusinessTravel = gr.Dropdown(_cat_choices("BusinessTravel", ["Travel_Rarely"]), value=init_vals[ALL_MODEL_FEATURES.index("BusinessTravel")], label="Business Travel", allow_custom_value=True)
                                c_DistanceFromHome = gr.Slider(1, 40, step=1, value=init_vals[ALL_MODEL_FEATURES.index("DistanceFromHome")], label="Distance From Home (km)")
                            with gr.Row():
                                c_YearsAtCompany = gr.Slider(0, 40, step=1, value=init_vals[ALL_MODEL_FEATURES.index("YearsAtCompany")], label="Years At Company")
                                c_YearsInCurrentRole = gr.Slider(0, 25, step=1, value=init_vals[ALL_MODEL_FEATURES.index("YearsInCurrentRole")], label="Years In Current Role")
                                c_YearsSinceLastPromotion = gr.Slider(0, 20, step=1, value=init_vals[ALL_MODEL_FEATURES.index("YearsSinceLastPromotion")], label="Years Since Last Promotion")
                            with gr.Row():
                                c_YearsWithCurrManager = gr.Slider(0, 20, step=1, value=init_vals[ALL_MODEL_FEATURES.index("YearsWithCurrManager")], label="Years With Manager")
                                c_TotalWorkingYears = gr.Slider(0, 45, step=1, value=init_vals[ALL_MODEL_FEATURES.index("TotalWorkingYears")], label="Total Working Years")

                        with gr.Accordion("2. Compensation, Skills & Career Growth", open=True):
                            with gr.Row():
                                c_MonthlyIncome = gr.Slider(500, 25000, step=100, value=init_vals[ALL_MODEL_FEATURES.index("MonthlyIncome")], label="Monthly Income ($)")
                                c_PercentSalaryHike = gr.Slider(10, 30, step=1, value=init_vals[ALL_MODEL_FEATURES.index("PercentSalaryHike")], label="Salary Hike (%)")
                                c_StockOptionLevel = gr.Slider(0, 3, step=1, value=init_vals[ALL_MODEL_FEATURES.index("StockOptionLevel")], label="Stock Option Level (0–3)")
                            with gr.Row():
                                c_Education = gr.Dropdown(_ord_choices("Education"), value=init_vals[ALL_MODEL_FEATURES.index("Education")], label="Education Level")
                                c_EducationField = gr.Dropdown(_cat_choices("EducationField", ["Life Sciences"]), value=init_vals[ALL_MODEL_FEATURES.index("EducationField")], label="Education Field", allow_custom_value=True)
                                c_PerformanceRating = gr.Dropdown(_ord_choices("PerformanceRating"), value=init_vals[ALL_MODEL_FEATURES.index("PerformanceRating")], label="Performance Rating")
                            with gr.Row():
                                c_DailyRate = gr.Number(value=init_vals[ALL_MODEL_FEATURES.index("DailyRate")], label="Daily Rate ($)", precision=0)
                                c_HourlyRate = gr.Number(value=init_vals[ALL_MODEL_FEATURES.index("HourlyRate")], label="Hourly Rate ($)", precision=0)
                                c_MonthlyRate = gr.Number(value=init_vals[ALL_MODEL_FEATURES.index("MonthlyRate")], label="Monthly Rate ($)", precision=0)

                        with gr.Accordion("3. Satisfaction & Work-Life Ratings (1–4)", open=True):
                            c_EnvironmentSatisfaction = gr.Radio(_ord_choices("EnvironmentSatisfaction"), value=init_vals[ALL_MODEL_FEATURES.index("EnvironmentSatisfaction")], label="Environment Satisfaction")
                            c_JobSatisfaction = gr.Radio(_ord_choices("JobSatisfaction"), value=init_vals[ALL_MODEL_FEATURES.index("JobSatisfaction")], label="Job Satisfaction")
                            c_WorkLifeBalance = gr.Radio(_ord_choices("WorkLifeBalance"), value=init_vals[ALL_MODEL_FEATURES.index("WorkLifeBalance")], label="Work-Life Balance")
                            c_JobInvolvement = gr.Radio(_ord_choices("JobInvolvement"), value=init_vals[ALL_MODEL_FEATURES.index("JobInvolvement")], label="Job Involvement")
                            c_RelationshipSatisfaction = gr.Radio(_ord_choices("RelationshipSatisfaction"), value=init_vals[ALL_MODEL_FEATURES.index("RelationshipSatisfaction")], label="Relationship Satisfaction")

                        with gr.Accordion("4. Personal Background", open=False):
                            with gr.Row():
                                c_Age = gr.Slider(18, 65, step=1, value=init_vals[ALL_MODEL_FEATURES.index("Age")], label="Age")
                                c_Gender = gr.Dropdown(_cat_choices("Gender", ["Male", "Female"]), value=init_vals[ALL_MODEL_FEATURES.index("Gender")], label="Gender", allow_custom_value=True)
                                c_MaritalStatus = gr.Dropdown(_cat_choices("MaritalStatus", ["Married", "Single", "Divorced"]), value=init_vals[ALL_MODEL_FEATURES.index("MaritalStatus")], label="Marital Status", allow_custom_value=True)
                            with gr.Row():
                                c_NumCompaniesWorked = gr.Slider(0, 15, step=1, value=init_vals[ALL_MODEL_FEATURES.index("NumCompaniesWorked")], label="Companies Worked")
                                c_TrainingTimesLastYear = gr.Slider(0, 10, step=1, value=init_vals[ALL_MODEL_FEATURES.index("TrainingTimesLastYear")], label="Trainings Last Year")

                    with gr.Column(scale=5):
                        gr.HTML("<div class='tg-section-title' style='margin-top:0'>Workforce Retention Forecast</div>")
                        init_forecast = _render_simulator_outputs(init_state, init_vals)
                        sim_forecast_html = gr.HTML(value=init_forecast)

        sim_component_map = {
            "Age": c_Age, "DailyRate": c_DailyRate, "DistanceFromHome": c_DistanceFromHome,
            "Education": c_Education, "EnvironmentSatisfaction": c_EnvironmentSatisfaction,
            "HourlyRate": c_HourlyRate, "JobInvolvement": c_JobInvolvement, "JobLevel": c_JobLevel,
            "JobSatisfaction": c_JobSatisfaction, "MonthlyIncome": c_MonthlyIncome,
            "MonthlyRate": c_MonthlyRate, "NumCompaniesWorked": c_NumCompaniesWorked,
            "PercentSalaryHike": c_PercentSalaryHike, "PerformanceRating": c_PerformanceRating,
            "RelationshipSatisfaction": c_RelationshipSatisfaction, "StockOptionLevel": c_StockOptionLevel,
            "TotalWorkingYears": c_TotalWorkingYears, "TrainingTimesLastYear": c_TrainingTimesLastYear,
            "WorkLifeBalance": c_WorkLifeBalance, "YearsAtCompany": c_YearsAtCompany,
            "YearsInCurrentRole": c_YearsInCurrentRole, "YearsSinceLastPromotion": c_YearsSinceLastPromotion,
            "YearsWithCurrManager": c_YearsWithCurrManager, "BusinessTravel": c_BusinessTravel,
            "Department": c_Department, "EducationField": c_EducationField, "Gender": c_Gender,
            "JobRole": c_JobRole, "MaritalStatus": c_MaritalStatus, "OverTime": c_OverTime,
        }
        sim_inputs = [sim_component_map[feat] for feat in ALL_MODEL_FEATURES]

        dashboard_outputs = [
            session_id_state, kpi_banner, top10_html, top10_inspect_dd, sim_quick_dd,
            schema_health_html, schema_table, df_table, df_page_info, df_page_state, df_attr_filter,
            eda_db_plot, eda_db_story, eda_e1_plot, eda_e1_story, eda_e2_plot, eda_e2_story,
            models_arena_html, models_table, models_plot,
            *sim_inputs, sim_forecast_html,
        ]

        def _extract_attr_updates(state: dict[str, Any], override: dict[str, Any] | None = None) -> list[Any]:
            raw_vals = _extract_attr_values(state, override)
            cat_options = state["benchmarks"].get("categorical_options", {})
            cat_set = {"BusinessTravel", "Department", "EducationField", "Gender", "JobRole", "MaritalStatus", "OverTime"}
            out_updates = []
            for feat, val in zip(ALL_MODEL_FEATURES, raw_vals):
                if feat in cat_set:
                    opts = list(cat_options.get(feat, []))
                    if str(val) not in opts:
                        opts.append(str(val))
                    out_updates.append(gr.update(choices=opts, value=str(val)))
                else:
                    out_updates.append(val)
            return out_updates

        def _full_refresh_tuple(sid: str, state: dict[str, Any], attr_filter: str = "All"):
            fig_db, st_db, fig_e1, st_e1, fig_e2, st_e2 = _build_eda_figures_and_stories(state)
            m_df, m_fig = _build_models_df_and_plot(state, "All 13 Models")
            pg_df, pg_html, pg_num = _query_dataframe(state, "", attr_filter, 1)
            choices = _top10_choices(state)
            dd_update = gr.update(choices=choices, value=0 if choices else None)
            first_emp = state["top_100"][0]["attributes"] if state["top_100"] else None
            attr_updates = _extract_attr_updates(state, first_emp)
            raw_vals = _extract_attr_values(state, first_emp)
            f_html = _render_simulator_outputs(state, raw_vals)
            has_attr = state["data_info"]["has_attrition_col"]
            attr_dd = gr.update(interactive=has_attr, value="All")
            return (
                sid,
                _render_kpi_html(state),
                _render_top10_html(state),
                dd_update,
                dd_update,
                _render_schema_health_html(state),
                _schema_df(state),
                pg_df,
                pg_html,
                pg_num,
                attr_dd,
                fig_db, st_db, fig_e1, st_e1, fig_e2, st_e2,
                _render_champion_arena_html(state),
                m_df,
                m_fig,
                *attr_updates,
                f_html,
            )

        def on_app_load(sid: str):
            sid, state = _get_session(sid or None)
            if _LAST_ACTIVE_STATE is not None:
                return _full_refresh_tuple(sid, state)
            return (sid, *[gr.skip() for _ in range(len(dashboard_outputs) - 1)])

        def on_upload_file(file_obj, sid: str, progress=gr.Progress(track_tqdm=False)):
            global _LAST_ACTIVE_STATE
            sid, state = _get_session(sid or None)
            if file_obj is None:
                return _full_refresh_tuple(sid, state)
            state = dict(state)
            _SESSIONS[sid] = state
            fpath = getattr(file_obj, "name", str(file_obj))
            fname = fpath.replace("\\", "/").split("/")[-1]
            df_in = pd.read_excel(fpath) if fname.lower().endswith((".xlsx", ".xls")) else pd.read_csv(fpath, low_memory=False)
            _ingest_dataframe(state, df_in, fname, progress=progress)
            _LAST_ACTIVE_STATE = state
            return _full_refresh_tuple(sid, state)

        def on_load_sample(sid: str, progress=gr.Progress(track_tqdm=False)):
            global _LAST_ACTIVE_STATE
            sid, state = _get_session(sid or None)
            state = dict(state)
            _SESSIONS[sid] = state
            df_in = pd.read_excel(SAMPLE_EXCEL_PATH)
            _ingest_dataframe(state, df_in, "sample_employees.xlsx", progress=progress)
            _LAST_ACTIVE_STATE = state
            return _full_refresh_tuple(sid, state)

        def on_load_extended(sid: str, progress=gr.Progress(track_tqdm=False)):
            global _LAST_ACTIVE_STATE
            sid, state = _get_session(sid or None)
            state = dict(state)
            _SESSIONS[sid] = state
            ext_path = DATA_PATH.parent / "extended_employees_5000.xlsx"
            df_in = pd.read_excel(ext_path if ext_path.exists() else SAMPLE_EXCEL_PATH)
            _ingest_dataframe(state, df_in, ext_path.name if ext_path.exists() else "sample_employees.xlsx", progress=progress)
            _LAST_ACTIVE_STATE = state
            return _full_refresh_tuple(sid, state)

        def on_reset_baseline(sid: str):
            global _LAST_ACTIVE_STATE
            _LAST_ACTIVE_STATE = None
            sid = sid or str(uuid.uuid4())
            _SESSIONS[sid] = dict(_BASELINE_TEMPLATE or _load_baseline_state())
            return _full_refresh_tuple(sid, _SESSIONS[sid])

        def on_df_update(sid: str, search: str, attr: str, pg: int, delta: int):
            _, state = _get_session(sid or None)
            pg_df, pg_html, new_pg = _query_dataframe(state, search, attr, max(1, int(pg) + delta))
            return pg_df, pg_html, new_pg

        def on_model_filter(sid: str, filter_val: str):
            _, state = _get_session(sid or None)
            return _build_models_df_and_plot(state, filter_val)

        def on_load_emp(sid: str, emp_idx: int | None, switch_to_tab2: bool = False):
            _, state = _get_session(sid or None)
            override = None
            if emp_idx is not None and 0 <= int(emp_idx) < len(state["top_100"]):
                override = state["top_100"][int(emp_idx)]["attributes"]
            vals = _extract_attr_values(state, override)
            f_html = _render_simulator_outputs(state, vals)
            if switch_to_tab2:
                return (*vals, f_html, emp_idx, gr.update(selected="tab2"))
            return (*vals, f_html)

        def on_preset(preset_name: str, sid: str):
            _, state = _get_session(sid or None)
            presets = {
                "star": {"JobLevel": 3, "MonthlyIncome": 10500, "DistanceFromHome": 4, "OverTime": "No", "EnvironmentSatisfaction": 4, "JobSatisfaction": 4, "WorkLifeBalance": 3, "YearsAtCompany": 7, "StockOptionLevel": 2, "Age": 36},
                "commuter": {"JobLevel": 1, "MonthlyIncome": 2650, "DistanceFromHome": 26, "OverTime": "Yes", "EnvironmentSatisfaction": 1, "JobSatisfaction": 2, "WorkLifeBalance": 1, "YearsAtCompany": 1, "StockOptionLevel": 0, "Age": 24},
                "underpaid": {"JobLevel": 2, "MonthlyIncome": 2400, "DistanceFromHome": 14, "OverTime": "Yes", "PercentSalaryHike": 11, "JobSatisfaction": 1, "YearsAtCompany": 1, "YearsSinceLastPromotion": 1, "Age": 23},
                "stalled": {"JobLevel": 2, "MonthlyIncome": 4700, "DistanceFromHome": 12, "OverTime": "No", "YearsAtCompany": 7, "YearsSinceLastPromotion": 6, "JobSatisfaction": 2, "EnvironmentSatisfaction": 2, "StockOptionLevel": 0, "Age": 35},
                "reset": None,
            }
            vals = _extract_attr_values(state, presets.get(preset_name))
            f_html = _render_simulator_outputs(state, vals)
            return (*vals, f_html)

        def on_simulator_input(sid: str, *attr_values):
            _, state = _get_session(sid or None)
            return _render_simulator_outputs(state, list(attr_values))

        demo.load(on_app_load, inputs=[session_id_state], outputs=dashboard_outputs)
        upload_file.change(on_upload_file, inputs=[upload_file, session_id_state], outputs=dashboard_outputs)
        btn_sample.click(on_load_sample, inputs=[session_id_state], outputs=dashboard_outputs)
        btn_ext5000.click(on_load_extended, inputs=[session_id_state], outputs=dashboard_outputs)
        btn_reset.click(on_reset_baseline, inputs=[session_id_state], outputs=dashboard_outputs)

        df_search.input(lambda s, q, a: on_df_update(s, q, a, 1, 0), inputs=[session_id_state, df_search, df_attr_filter], outputs=[df_table, df_page_info, df_page_state], trigger_mode="always_last")
        df_attr_filter.input(lambda s, q, a: on_df_update(s, q, a, 1, 0), inputs=[session_id_state, df_search, df_attr_filter], outputs=[df_table, df_page_info, df_page_state])
        btn_prev_pg.click(lambda s, q, a, p: on_df_update(s, q, a, p, -1), inputs=[session_id_state, df_search, df_attr_filter, df_page_state], outputs=[df_table, df_page_info, df_page_state])
        btn_next_pg.click(lambda s, q, a, p: on_df_update(s, q, a, p, 1), inputs=[session_id_state, df_search, df_attr_filter, df_page_state], outputs=[df_table, df_page_info, df_page_state])

        model_filter_radio.input(on_model_filter, inputs=[session_id_state, model_filter_radio], outputs=[models_table, models_plot])

        btn_analyze_top.click(
            lambda s, idx: on_load_emp(s, idx, switch_to_tab2=True),
            inputs=[session_id_state, top10_inspect_dd],
            outputs=[*sim_inputs, sim_forecast_html, sim_quick_dd, main_tabs],
        )
        sim_quick_dd.input(
            lambda s, idx: on_load_emp(s, idx, switch_to_tab2=False),
            inputs=[session_id_state, sim_quick_dd],
            outputs=[*sim_inputs, sim_forecast_html],
        )

        btn_preset_star.click(lambda s: on_preset("star", s), inputs=[session_id_state], outputs=[*sim_inputs, sim_forecast_html])
        btn_preset_ot.click(lambda s: on_preset("commuter", s), inputs=[session_id_state], outputs=[*sim_inputs, sim_forecast_html])
        btn_preset_underpaid.click(lambda s: on_preset("underpaid", s), inputs=[session_id_state], outputs=[*sim_inputs, sim_forecast_html])
        btn_preset_stalled.click(lambda s: on_preset("stalled", s), inputs=[session_id_state], outputs=[*sim_inputs, sim_forecast_html])
        btn_preset_reset.click(lambda s: on_preset("reset", s), inputs=[session_id_state], outputs=[*sim_inputs, sim_forecast_html])

        gr.on(
            triggers=[c.input for c in sim_inputs],
            fn=on_simulator_input,
            inputs=[session_id_state, *sim_inputs],
            outputs=[sim_forecast_html],
            trigger_mode="always_last",
        )

    launch_params = inspect.signature(demo.launch).parameters
    if "js" in launch_params:
        launch_style_kwargs["js"] = (
            "() => { const strip = () => { "
            "document.documentElement.classList.remove('dark'); "
            "document.body.classList.remove('dark'); "
            "}; strip(); "
            "new MutationObserver(strip).observe(document.body, { attributes: true, attributeFilter: ['class'] }); }"
        )

    return demo, launch_style_kwargs


def launch_app(share: bool = False) -> None:
    demo, style_kwargs = build_gradio_app()
    demo.queue().launch(share=share, **style_kwargs)


if __name__ == "__main__":
    launch_app(share=False)
