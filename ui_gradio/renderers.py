"""HTML and DataFrame renderers for the modular Gradio interface."""

from __future__ import annotations

import html as _html
import math as _math
from typing import Any

import pandas as pd

from src.service import filter_explorer_dataframe, predict_employee_profile


def render_hero_html() -> str:
    return """
    <div class="tg-hero">
      <div class="tg-hero-badge">TalentGuard AI &middot; Calibrated ML Engine &middot; Authoritative Python Runtime</div>
      <h1>Employee Attrition &amp; Retention Intelligence</h1>
      <p style="margin:0;opacity:0.95">
        Upload any company sheet (.xlsx or .csv). All 10 attrition classifiers are threshold-tuned &amp; sigmoid-calibrated,
        3 regression models benchmark skills-vs-pay compensation, and out-of-fold scoring ranks your Top 10 retained staff at risk.
      </p>
    </div>
    """


def render_kpi_html(state: dict[str, Any]) -> str:
    info = state["eda_summary"]["data_info"]
    rep = state["models_report"]
    avg_ret = state["avg_retention_pct"]
    best_model = state["best_model_name"]
    thr_pct = round(float(state.get("decision_threshold", 0.4)) * 100.0, 1)
    excluded = int(state.get("excluded_attrited_count", 0))
    retained_pool = int(state.get("retained_pool_count", state["total_rows"]))

    return f"""
    <div class="tg-kpi-grid">
      <div class="tg-kpi-card">
        <div class="tg-kpi-label">Active Dataset</div>
        <div class="tg-kpi-val">{info['rows']:,} Staff</div>
        <div class="tg-kpi-sub">{_html.escape(state['dataset_name'])} &middot; {info['columns']} cols</div>
      </div>
      <div class="tg-kpi-card">
        <div class="tg-kpi-label">Retained Pool Ranked</div>
        <div class="tg-kpi-val">{retained_pool:,} Active</div>
        <div class="tg-kpi-sub">Excluded {excluded:,} departed (Attrition=Yes)</div>
      </div>
      <div class="tg-kpi-card">
        <div class="tg-kpi-label">Calibrated Risk Alerts</div>
        <div class="tg-kpi-val" style="color:#dc2626 !important">{state['high_risk_count']:,} High Risk</div>
        <div class="tg-kpi-sub">Avg Retention Odds: {avg_ret}% (Threshold &ge; {thr_pct}%)</div>
      </div>
      <div class="tg-kpi-card">
        <div class="tg-kpi-label">Calibrated Champion</div>
        <div class="tg-kpi-val" style="font-size:20px !important;color:#1d4ed8 !important">{_html.escape(best_model)}</div>
        <div class="tg-kpi-sub">ROC-AUC {rep['best_roc_auc']:.4f} &middot; PR-AUC {rep.get('best_pr_auc', 0):.4f} &middot; Brier {rep.get('best_brier_score', 0):.4f}</div>
      </div>
    </div>
    """


def render_top10_html(state: dict[str, Any]) -> str:
    top_10 = state.get("top_10", [])
    excluded = int(state.get("excluded_attrited_count", 0))
    retained_pool = int(state.get("retained_pool_count", state["total_rows"]))
    scoring_mode = state["models_report"].get("scoring_mode", "Calibrated Out-of-Fold Scoring")

    notice = (
        f"<div style='background:#eff6ff;border:1px solid #bfdbfe;border-radius:10px;padding:10px 14px;"
        f"margin-bottom:12px;color:#1e3a8a;font-size:14px'>"
        f"<b>Out-of-Fold Active Retention Shield:</b> {_html.escape(scoring_mode)}. "
        f"Excluded <b>{excluded:,}</b> already-departed employees (<code>Attrition = Yes</code>) so HR focuses strictly on saving "
        f"the Top 10 highest-risk active employees out of <b>{retained_pool:,}</b> currently retained staff."
        f"</div>"
    )

    if not top_10:
        return notice + "<div class='tg-story-box'>No active employees remaining in dataset to rank.</div>"

    podium_cards = []
    for emp in top_10[:3]:
        tag = "#1 URGENT PRIORITY" if emp["rank"] == 1 else f"#{emp['rank']} HIGH FLIGHT RISK"
        chips = "".join(
            f"<span style='background:#f1f5f9;border:1px solid #cbd5e1;color:#0f172a;font-size:12.5px;"
            f"padding:3px 9px;border-radius:999px'>{_html.escape(r['title'])}</span>"
            for r in emp["risk_reasons"][:3]
        )
        podium_cards.append(
            f"""
            <div class="tg-podium-card">
              <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px">
                <div>
                  <span style="font-size:11.5px;font-weight:800;background:#fee2e2;color:#991b1b;padding:3px 10px;border-radius:999px">{tag}</span>
                  <div style="font-size:17px;font-weight:800;color:#0f172a;margin-top:8px">Emp #{emp['employee_number']} &middot; {_html.escape(emp['job_role'])}</div>
                  <div style="font-size:14px;color:#1e293b">{_html.escape(emp['department'])}</div>
                </div>
                <div style="text-align:right">
                  <div style="font-size:23px;font-weight:800;color:#dc2626">{emp['attrition_risk_pct']}%</div>
                  <div style="font-size:12px;color:#334155">Calibrated Risk</div>
                </div>
              </div>
              <div style="height:8px;background:#e2e8f0;border-radius:999px;margin:10px 0;overflow:hidden">
                <div style="height:100%;width:{min(100, emp['attrition_risk_pct'])}%;background:linear-gradient(90deg,#f59e0b,#dc2626)"></div>
              </div>
              <div style="font-size:13.5px;color:#0f172a;margin-bottom:8px">
                <b>${emp['monthly_income']:,.0f}/mo</b> (Est. fair: ${emp.get('expected_income', emp['monthly_income']):,.0f}) &middot;
                {emp['distance_from_home']} km &middot; OT: {_html.escape(emp['overtime'])} &middot; {emp['years_at_company']} yrs
              </div>
              <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px">{chips}</div>
              <div style="font-size:13.5px;font-weight:700;color:#047857">Retention Likelihood: {emp['retention_pct']}%</div>
            </div>
            """
        )

    rows_html = []
    for emp in top_10:
        reasons_txt = "".join(
            f"<span style='display:inline-block;background:#f8fafc;border:1px solid #cbd5e1;color:#0f172a;"
            f"font-size:12px;padding:2px 8px;border-radius:999px;margin:2px'>{_html.escape(r['title'])}</span>"
            for r in emp["risk_reasons"][:3]
        )
        rows_html.append(
            f"""
            <tr>
              <td><b>#{emp['rank']}</b></td>
              <td><b>Emp #{emp['employee_number']}</b><br><span style="color:#334155;font-size:13px">{_html.escape(emp['job_role'])} ({_html.escape(emp['department'])})</span></td>
              <td><b>${emp['monthly_income']:,.0f}/mo</b><br><span style="color:#334155;font-size:13px">Est. ${emp.get('expected_income', 0):,.0f}/mo &middot; {emp['distance_from_home']} km</span></td>
              <td><b>OT: {_html.escape(emp['overtime'])}</b><br><span style="color:#334155;font-size:13px">{emp['years_at_company']} yrs tenure</span></td>
              <td style="min-width:140px">
                <div style="display:flex;justify-content:space-between;font-weight:700;color:#dc2626">
                  <span>{emp['attrition_risk_pct']}%</span><span>{_html.escape(emp['risk_tier'])}</span>
                </div>
                <div style="height:6px;background:#e2e8f0;border-radius:999px;margin-top:4px;overflow:hidden">
                  <div style="height:100%;width:{min(100, emp['attrition_risk_pct'])}%;background:#dc2626"></div>
                </div>
              </td>
              <td style="font-weight:700;color:#059669">{emp['retention_pct']}%</td>
              <td>{reasons_txt}</td>
            </tr>
            """
        )

    return (
        notice
        + f"<div class='tg-podium-grid'>{''.join(podium_cards)}</div>"
        + "<div class='tg-table-wrap'><table class='tg-table'>"
        + "<thead><tr><th>Rank</th><th>Active Employee</th><th>Pay &amp; Commute</th><th>OT &amp; Tenure</th><th>Calibrated Risk</th><th>Retention %</th><th>Primary Drivers</th></tr></thead>"
        + f"<tbody>{''.join(rows_html)}</tbody></table></div>"
    )


def render_schema_health_html(state: dict[str, Any]) -> str:
    info = state["eda_summary"]["data_info"]
    total_cells = max(1, info["rows"] * info["columns"])
    clean_pct = round(100 - (info["missing_values"] / total_cells) * 100, 2)
    dup_pct = round(100 - (info["duplicate_rows"] / max(1, info["rows"])) * 100, 2)
    sensitive = ", ".join(state.get("sensitive_excluded", ["Gender", "MaritalStatus"]))
    return f"""
    <div class="tg-kpi-grid">
      <div class="tg-kpi-card">
        <div class="tg-kpi-label">Pandera Schema Cleanliness</div>
        <div class="tg-kpi-val" style="color:#059669 !important">{clean_pct}%</div>
        <div class="tg-kpi-sub">{info['missing_values']} missing values detected</div>
      </div>
      <div class="tg-kpi-card">
        <div class="tg-kpi-label">Row Uniqueness</div>
        <div class="tg-kpi-val">{dup_pct}%</div>
        <div class="tg-kpi-sub">{info['duplicate_rows']} duplicate rows</div>
      </div>
      <div class="tg-kpi-card">
        <div class="tg-kpi-label">Feature Types</div>
        <div class="tg-kpi-val">{info['numeric_columns']} Num / {info['categorical_columns']} Cat</div>
        <div class="tg-kpi-sub">Total attributes: {info['columns']}</div>
      </div>
      <div class="tg-kpi-card">
        <div class="tg-kpi-label">Fairness &amp; Noise Guard</div>
        <div class="tg-kpi-val" style="font-size:18px !important;color:#1d4ed8 !important">Excluded from ML</div>
        <div class="tg-kpi-sub">Sensitive cols excluded: {_html.escape(sensitive)}</div>
      </div>
    </div>
    """


def format_schema_df(state: dict[str, Any]) -> pd.DataFrame:
    cols = state["eda_summary"]["data_info"]["columns_info"]
    return pd.DataFrame(cols).rename(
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


def query_dataframe_page(
    state: dict[str, Any],
    search: str,
    attrition: str,
    page: int,
    page_size: int = 12,
) -> tuple[pd.DataFrame, str, int]:
    """Paginate filtered DataFrame explorer cleanly without copying full multi-million datasets."""
    res = filter_explorer_dataframe(state, search=search or "", attrition=attrition or "All", limit=500)
    rows = res["rows"]
    total = len(rows)
    max_page = max(1, (total + page_size - 1) // page_size)
    safe_page = max(1, min(int(page or 1), max_page))
    start = (safe_page - 1) * page_size
    page_rows = rows[start : start + page_size]
    df_page = pd.DataFrame(page_rows) if page_rows else pd.DataFrame(columns=res["columns"])
    info_txt = (
        f"Showing {start + 1 if page_rows else 0}–{start + len(page_rows)} of "
        f"{res['filtered_count']:,} matching employees (Dataset total: {res['total_rows']:,}). Page {safe_page}/{max_page}"
    )
    return df_page, info_txt, safe_page


def render_champion_arena_html(state: dict[str, Any]) -> str:
    rep = state["models_report"]
    cls_top = rep["models"][0]
    best_f1 = max(rep["models"], key=lambda m: m["f1_score"])
    reg_list = rep.get("regression_models", [])
    best_reg = reg_list[0] if reg_list else {"model_name": "Ridge Regression", "r2_score": 0.0, "rmse": 0.0}

    return f"""
    <div style="background:#fffbeb;border:1px solid #fde68a;border-radius:10px;padding:10px 14px;margin-bottom:10px;color:#78350f;font-size:13.5px">
      <b>Methodology Note:</b> Classification models are trained strictly on binary <code>Attrition</code> using 10 classifiers with
      CV-tuned F1 thresholds and <code>CalibratedClassifierCV(method='sigmoid')</code> probability calibration.
      The 3 regression models predict continuous <b>MonthlyIncome ($)</b> for skills-vs-pay valuation.
    </div>
    <div class="tg-kpi-grid">
      <div class="tg-kpi-card" style="border-top:4px solid #2563eb">
        <div class="tg-kpi-label">Calibrated Attrition Champion</div>
        <div class="tg-kpi-val" style="font-size:20px !important">{_html.escape(cls_top['model_name'])}</div>
        <div class="tg-kpi-sub">ROC-AUC <b>{cls_top['roc_auc']:.4f}</b> &middot; PR-AUC <b>{cls_top.get('pr_auc', 0):.4f}</b> &middot; Brier <b>{cls_top.get('brier_score', 0):.4f}</b></div>
      </div>
      <div class="tg-kpi-card" style="border-top:4px solid #059669">
        <div class="tg-kpi-label">Best Tuned F1 / Recall Balance</div>
        <div class="tg-kpi-val" style="font-size:20px !important">{_html.escape(best_f1['model_name'])}</div>
        <div class="tg-kpi-sub">F1 <b>{best_f1['f1_score']:.4f}</b> at threshold <b>{best_f1.get('threshold', 0.5):.2f}</b> &middot; Recall {best_f1['recall']:.4f}</div>
      </div>
      <div class="tg-kpi-card" style="border-top:4px solid #d97706">
        <div class="tg-kpi-label">Best Salary Valuation Regressor</div>
        <div class="tg-kpi-val" style="font-size:20px !important">{_html.escape(best_reg['model_name'])}</div>
        <div class="tg-kpi-sub">R&sup2; <b>{best_reg['r2_score']:.4f}</b> &middot; RMSE <b>${best_reg['rmse']:,.0f}/mo</b></div>
      </div>
    </div>
    """


def render_svg_gauge(ret_pct: float, risk_pct: float, active_model: str, thr_pct: float) -> str:
    clamped = max(0.0, min(100.0, float(ret_pct)))
    theta = _math.pi * (1.0 - clamped / 100.0)
    cx, cy, r = 140.0, 134.0, 98.0
    ex, ey = cx + r * _math.cos(theta), cy - r * _math.sin(theta)
    nx, ny = cx + 72.0 * _math.cos(theta), cy - 72.0 * _math.sin(theta)
    bar_color = "#dc2626" if risk_pct >= thr_pct else "#d97706" if risk_pct >= thr_pct * 0.55 else "#059669"
    p45_x, p45_y = cx + r * _math.cos(_math.pi * 0.55), cy - r * _math.sin(_math.pi * 0.55)
    p70_x, p70_y = cx + r * _math.cos(_math.pi * 0.30), cy - r * _math.sin(_math.pi * 0.30)
    return f"""
    <div style="text-align:center;margin-bottom:8px">
      <div style="font-size:13.5px;font-weight:700;color:#1d4ed8;margin-bottom:4px">
        Calibrated Model: {_html.escape(active_model)} &middot; Alert Threshold &ge; {thr_pct:.1f}%
      </div>
      <svg viewBox="0 0 280 156" style="width:100%;max-width:270px;height:auto;display:block;margin:0 auto">
        <path d="M 42 134 A 98 98 0 0 1 {p45_x:.1f} {p45_y:.1f}" fill="none" stroke="#fecaca" stroke-width="18"/>
        <path d="M {p45_x:.1f} {p45_y:.1f} A 98 98 0 0 1 {p70_x:.1f} {p70_y:.1f}" fill="none" stroke="#fde68a" stroke-width="18"/>
        <path d="M {p70_x:.1f} {p70_y:.1f} A 98 98 0 0 1 238 134" fill="none" stroke="#bbf7d0" stroke-width="18"/>
        <path d="M 42 134 A 98 98 0 0 1 {ex:.1f} {ey:.1f}" fill="none" stroke="{bar_color}" stroke-width="10" stroke-linecap="round"/>
        <line x1="140" y1="134" x2="{nx:.1f}" y2="{ny:.1f}" stroke="#0f172a" stroke-width="3.5" stroke-linecap="round"/>
        <circle cx="140" cy="134" r="6" fill="#0f172a"/>
        <text x="16" y="139" font-size="11.5" font-weight="700" fill="#0f172a">0%</text>
        <text x="131" y="20" font-size="11.5" font-weight="700" fill="#0f172a">50%</text>
        <text x="242" y="139" font-size="11.5" font-weight="700" fill="#0f172a">100%</text>
      </svg>
    </div>
    """


def render_simulator_outputs(state: dict[str, Any], attributes: dict[str, Any]) -> str:
    """Compute live calibrated probability & render clean high-contrast side panel HTML."""
    res = predict_employee_profile(state, attributes)
    ret_pct = res["retention_pct"]
    risk_pct = res["attrition_risk_pct"]
    tier = res["risk_tier"]
    thr_pct = res["decision_threshold_pct"]
    gauge = render_svg_gauge(ret_pct, risk_pct, res["model_used"], thr_pct)

    income = float(attributes.get("MonthlyIncome", 0))
    peer_med = float(res["peer_median_income"])
    peer_gap = float(res["income_vs_peer_pct"])
    exp_sal = float(res["predicted_expected_income"])
    exp_gap = float(res["income_vs_expected_pct"])

    sign_p = "+" if peer_gap >= 0 else ""
    sign_e = "+" if exp_gap >= 0 else ""

    drivers = "".join(
        f"<div style='padding:9px 12px;border-left:4px solid #dc2626;background:#fef2f2;color:#0f172a;"
        f"border-radius:8px;margin-bottom:7px'><b style='color:#991b1b'>{_html.escape(r['title'])}</b> "
        f"({_html.escape(r['severity'])}): {_html.escape(r['detail'])}</div>"
        for r in res["risk_reasons"]
    )
    prot = "".join(
        f"<div style='padding:9px 12px;border-left:4px solid #059669;background:#ecfdf5;color:#0f172a;"
        f"border-radius:8px;margin-bottom:7px'><b style='color:#065f46'>{_html.escape(p['title'])}</b>: "
        f"{_html.escape(p['detail'])}</div>"
        for p in res["protective_factors"]
    ) or "<div style='color:#334155'>No strong protective anchors highlighted for these inputs.</div>"

    actions = "".join(f"<li>{_html.escape(a)}</li>" for a in res["recommended_actions"])

    return f"""
    <div style="background:#ffffff;border:1px solid #cbd5e1;border-radius:16px;padding:18px;color:#0f172a">
      {gauge}
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:6px 0 12px">
        <div style="background:#ecfdf5;border:1px solid #a7f3d0;border-radius:12px;padding:12px;text-align:center">
          <div style="font-size:12.5px;font-weight:700;color:#065f46">Retention Likelihood</div>
          <div style="font-size:27px;font-weight:800;color:#059669">{ret_pct}%</div>
        </div>
        <div style="background:#fef2f2;border:1px solid #fecaca;border-radius:12px;padding:12px;text-align:center">
          <div style="font-size:12.5px;font-weight:700;color:#991b1b">Attrition Risk ({_html.escape(tier)})</div>
          <div style="font-size:27px;font-weight:800;color:#dc2626">{risk_pct}%</div>
        </div>
      </div>
      <div style="background:#f8fafc;border:1px solid #cbd5e1;border-radius:10px;padding:11px 14px;margin-bottom:12px;font-size:14px">
        <div><b>Salary vs Role/Level Peer Median:</b> ${income:,.0f}/mo vs ${peer_med:,.0f}/mo (<b>{sign_p}{peer_gap}%</b>)</div>
        <div style="margin-top:4px"><b>Regression Expected Pay ({_html.escape(res['income_model_used'])}):</b> ${exp_sal:,.0f}/mo (<b>{sign_e}{exp_gap}%</b>)</div>
      </div>
      <div style="font-weight:800;font-size:15px;margin:10px 0 6px;color:#0f172a">Key Attrition Risk Drivers</div>
      {drivers}
      <div style="font-weight:800;font-size:15px;margin:12px 0 6px;color:#0f172a">Protective Anchors</div>
      {prot}
      <div style="font-weight:800;font-size:15px;margin:12px 0 6px;color:#0f172a">Recommended Retention Actions</div>
      <ul style="margin:0;padding-left:18px;color:#0f172a">{actions}</ul>
    </div>
    """
