"""Workforce retention prediction and explainable reason engine."""

from typing import Any

import numpy as np
import pandas as pd

from .constants import ALL_MODEL_FEATURES, ORDINAL_LABELS


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(val):
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    return int(round(_safe_float(val, float(default))))


def prepare_feature_frame(
    records: list[dict[str, Any]],
    defaults: dict[str, Any],
    feature_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Build a clean DataFrame aligned strictly to feature_cols (defaults to ALL_MODEL_FEATURES)."""
    cols = list(ALL_MODEL_FEATURES if feature_cols is None else feature_cols)
    rows = []
    for rec in records:
        row = {}
        for feat in cols:
            val = rec.get(feat, defaults.get(feat))
            if val is None or (isinstance(val, float) and np.isnan(val)) or val == "":
                val = defaults.get(feat)
            row[feat] = val
        rows.append(row)
    return pd.DataFrame(rows, columns=cols)


def analyze_reasons(
    record: dict[str, Any],
    benchmarks: dict[str, Any],
    attrition_prob: float,
    predicted_expected_income: float | None = None,
    decision_threshold: float = 0.40,
) -> dict[str, Any]:
    """Generate explainable attrition risk drivers, protective factors, and HR actions."""
    risk_reasons: list[dict[str, str]] = []
    protective_factors: list[dict[str, str]] = []
    actions: list[str] = []

    job_role = str(record.get("JobRole", ""))
    job_level = _safe_int(record.get("JobLevel", 1), 1)
    edu_level = _safe_int(record.get("Education", 3), 3)
    income = _safe_float(record.get("MonthlyIncome", 0.0))
    distance = _safe_float(record.get("DistanceFromHome", 0.0))
    overtime = str(record.get("OverTime", "No"))
    env_sat = _safe_int(record.get("EnvironmentSatisfaction", 3), 3)
    job_sat = _safe_int(record.get("JobSatisfaction", 3), 3)
    wlb = _safe_int(record.get("WorkLifeBalance", 3), 3)
    rel_sat = _safe_int(record.get("RelationshipSatisfaction", 3), 3)
    job_inv = _safe_int(record.get("JobInvolvement", 3), 3)
    years_co = _safe_float(record.get("YearsAtCompany", 0.0))
    years_promo = _safe_float(record.get("YearsSinceLastPromotion", 0.0))
    years_mgr = _safe_float(record.get("YearsWithCurrManager", 0.0))
    num_companies = _safe_int(record.get("NumCompaniesWorked", 1), 1)
    hike = _safe_float(record.get("PercentSalaryHike", 14.0))
    stock = _safe_int(record.get("StockOptionLevel", 0), 0)
    travel = str(record.get("BusinessTravel", "Travel_Rarely"))
    age = _safe_int(record.get("Age", 30), 30)

    role_level_key = f"{job_role}|{job_level}"
    peer_median = benchmarks.get("role_level_median_income", {}).get(
        role_level_key,
        benchmarks.get("role_median_income", {}).get(
            job_role, benchmarks.get("overall_median_income", 4919.0)
        ),
    )
    edu_median = benchmarks.get("education_median_income", {}).get(
        str(edu_level), benchmarks.get("overall_median_income", 4919.0)
    )
    income_gap_pct = ((income - peer_median) / peer_median * 100.0) if peer_median > 0 else 0.0

    # Policy, Environment & Commute Drivers
    if overtime == "Yes":
        risk_reasons.append(
            {
                "category": "Workload & Hours",
                "severity": "High",
                "title": "Frequent Overtime",
                "detail": "Regular extra hours push burnout up fast and drive early exits.",
            }
        )
        actions.append("Trim recurring overtime or add comp time off after heavy sprints.")
    else:
        protective_factors.append(
            {
                "category": "Workload & Hours",
                "title": "Standard Hours (No Overtime)",
                "detail": "Steady work hours help keep weekly stress in check.",
            }
        )

    if distance >= 18:
        risk_reasons.append(
            {
                "category": "Commute",
                "severity": "High",
                "title": f"Long Commute ({int(distance)} km)",
                "detail": f"Travelling {int(distance)} km each way wears people down over a normal week.",
            }
        )
        actions.append("Offer hybrid days or travel support to cut down commute fatigue.")
    elif distance >= 10:
        risk_reasons.append(
            {
                "category": "Commute",
                "severity": "Medium",
                "title": f"Moderate Commute ({int(distance)} km)",
                "detail": "A mid-to-long commute adds daily friction, especially alongside overtime.",
            }
        )
    elif distance <= 5:
        protective_factors.append(
            {
                "category": "Commute",
                "title": f"Short Commute ({int(distance)} km)",
                "detail": "Living close to the office removes daily travel drain.",
            }
        )

    if env_sat <= 2:
        label = ORDINAL_LABELS["EnvironmentSatisfaction"].get(env_sat, str(env_sat))
        risk_reasons.append(
            {
                "category": "Workplace",
                "severity": "High" if env_sat == 1 else "Medium",
                "title": f"Low Environment Rating ({env_sat} - {label})",
                "detail": "Frustration with day-to-day setup, policies, or culture makes people look elsewhere.",
            }
        )
        actions.append("Run a candid 1-on-1 check-in to fix workspace or policy blockers.")

    if job_sat <= 2:
        label = ORDINAL_LABELS["JobSatisfaction"].get(job_sat, str(job_sat))
        risk_reasons.append(
            {
                "category": "Day-to-Day Work",
                "severity": "High" if job_sat == 1 else "Medium",
                "title": f"Low Job Satisfaction ({job_sat} - {label})",
                "detail": "Low fulfillment usually points to a mismatch with actual tasks or growth.",
            }
        )
        actions.append("Shift project scope toward work that fits their core skills.")

    if wlb <= 2:
        label = ORDINAL_LABELS["WorkLifeBalance"].get(wlb, str(wlb))
        risk_reasons.append(
            {
                "category": "Work-Life Balance",
                "severity": "High" if wlb == 1 else "Medium",
                "title": f"Tight Work-Life Balance ({wlb} - {label})",
                "detail": "Little downtime left outside work speeds up turnover within the first couple of years.",
            }
        )
        actions.append("Set clearer after-hours boundaries and flexible scheduling.")

    if job_inv <= 2:
        label = ORDINAL_LABELS["JobInvolvement"].get(job_inv, str(job_inv))
        risk_reasons.append(
            {
                "category": "Engagement",
                "severity": "Medium",
                "title": f"Low Job Involvement ({job_inv} - {label})",
                "detail": "Feeling disconnected from project ownership makes leaving mid-project much easier.",
            }
        )

    if rel_sat <= 2:
        label = ORDINAL_LABELS["RelationshipSatisfaction"].get(rel_sat, str(rel_sat))
        risk_reasons.append(
            {
                "category": "Team Rapport",
                "severity": "Medium",
                "title": f"Low Team Satisfaction ({rel_sat} - {label})",
                "detail": "Weak support from peers or managers lowers day-to-day motivation to stay.",
            }
        )

    if travel == "Travel_Frequently":
        risk_reasons.append(
            {
                "category": "Travel",
                "severity": "Medium",
                "title": "Frequent Work Travel",
                "detail": "Constant business trips disrupt personal routines and add burnout risk.",
            }
        )

    # Compensation vs Skills & Career Growth Drivers
    if income_gap_pct <= -15:
        risk_reasons.append(
            {
                "category": "Pay vs. Peers",
                "severity": "High",
                "title": f"Underpaid vs. Peers ({abs(income_gap_pct):.1f}% below median)",
                "detail": f"${income:,.0f}/mo trails the Level {job_level} {job_role or 'peer'} median (${peer_median:,.0f}).",
            }
        )
        actions.append(
            f"Adjust pay closer to the Level {job_level} peer median (${peer_median:,.0f}/mo)."
        )
    elif income_gap_pct >= 10:
        protective_factors.append(
            {
                "category": "Pay vs. Peers",
                "title": f"Competitive Pay (+{income_gap_pct:.1f}% above peers)",
                "detail": f"${income:,.0f}/mo sits cleanly ahead of the ${peer_median:,.0f} peer median.",
            }
        )

    if hike <= 12 and income_gap_pct < 0:
        risk_reasons.append(
            {
                "category": "Pay Growth",
                "severity": "Medium",
                "title": f"Small Annual Raise ({hike:.0f}%)",
                "detail": "Below-median pay paired with a modest raise makes outside offers hard to ignore.",
            }
        )

    if stock == 0:
        risk_reasons.append(
            {
                "category": "Long-Term Upside",
                "severity": "Medium",
                "title": "No Stock Options (Level 0)",
                "detail": "Without equity vesting over time, there is less financial reason to stay through a full cycle.",
            }
        )
        actions.append("Add a 12-to-24-month retention bonus or equity grant.")
    elif stock >= 1:
        protective_factors.append(
            {
                "category": "Long-Term Upside",
                "title": f"Active Stock Options (Level {stock})",
                "detail": "Vesting equity gives a tangible reason to stick around longer.",
            }
        )

    # Tenure & Early-Career Window (1-2 Year IT Turnover)
    if years_co <= 2:
        risk_reasons.append(
            {
                "category": "Early Tenure",
                "severity": "High" if years_co <= 1 else "Medium",
                "title": f"0–2 Year Turnover Window ({years_co:.0f} yrs here)",
                "detail": "The first two years carry the highest exit rate before habits and trust settle in.",
            }
        )
        actions.append("Pair with a mentor and set clear 90-day growth milestones.")
    elif years_co >= 6:
        protective_factors.append(
            {
                "category": "Tenure",
                "title": f"Established Tenure ({years_co:.0f} yrs)",
                "detail": "Longer time at the company generally goes hand-in-hand with lower exit risk.",
            }
        )

    if years_promo >= 4 and years_co >= 4:
        risk_reasons.append(
            {
                "category": "Growth Path",
                "severity": "Medium",
                "title": f"{years_promo:.0f} Years Since Last Promotion",
                "detail": "Going years without role growth pushes experienced staff to look outside.",
            }
        )
        actions.append("Map out a concrete next-level skill or promotion timeline.")

    if num_companies >= 4:
        risk_reasons.append(
            {
                "category": "Job History",
                "severity": "Medium",
                "title": f"Frequent Past Moves ({num_companies} companies)",
                "detail": "Switching teams often in the past usually signals comfort changing jobs again.",
            }
        )

    if years_mgr == 0 and years_co >= 1:
        risk_reasons.append(
            {
                "category": "Manager Change",
                "severity": "Low",
                "title": "New Manager (< 1 yr together)",
                "detail": "Recent manager shifts can create uncertainty around expectations.",
            }
        )

    if age <= 26 and years_co <= 2:
        risk_reasons.append(
            {
                "category": "Early-Career Retention",
                "severity": "Low",
                "title": f"Early-Tenure Mobility Window (Age {age}, {years_co:.0f} yr)",
                "detail": "Early-career professionals in their first 2 years are sensitive to pay and growth benchmarks.",
            }
        )

    # Ensure at least one summary message even for low-risk profiles
    if not risk_reasons:
        risk_reasons.append(
            {
                "category": "Overall Check",
                "severity": "Low",
                "title": "Low Turnover Signals",
                "detail": "Pay, hours, commute, and satisfaction sit in a healthy range right now.",
            }
        )

    if not actions:
        actions.append("Keep pay aligned with peers and check in regularly on career goals.")

    retention_pct = round((1.0 - attrition_prob) * 100.0, 2)
    risk_pct = round(attrition_prob * 100.0, 2)
    high_cut = max(20.0, round(float(decision_threshold) * 100.0, 2))
    mod_cut = max(12.0, round(high_cut * 0.55, 2))
    if risk_pct >= high_cut:
        tier = "High Risk"
    elif risk_pct >= mod_cut:
        tier = "Moderate Risk"
    else:
        tier = "Low Risk"

    expected_sal = (
        round(float(predicted_expected_income), 2)
        if predicted_expected_income is not None and predicted_expected_income > 0
        else round(float(peer_median), 2)
    )
    expected_gap_pct = (
        round(((income - expected_sal) / expected_sal) * 100.0, 2)
        if expected_sal > 0
        else round(float(income_gap_pct), 2)
    )

    return {
        "attrition_risk_pct": risk_pct,
        "retention_pct": retention_pct,
        "risk_tier": tier,
        "decision_threshold_pct": high_cut,
        "peer_median_income": round(float(peer_median), 2),
        "predicted_expected_income": expected_sal,
        "income_vs_expected_pct": expected_gap_pct,
        "education_median_income": round(float(edu_median), 2),
        "income_vs_peer_pct": round(float(income_gap_pct), 2),
        "risk_reasons": risk_reasons[:6],
        "protective_factors": protective_factors[:4],
        "recommended_actions": actions[:4],
    }
