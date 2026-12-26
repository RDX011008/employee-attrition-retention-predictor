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


def prepare_feature_frame(records: list[dict[str, Any]], defaults: dict[str, Any]) -> pd.DataFrame:
    """Build a clean DataFrame aligned strictly to ALL_MODEL_FEATURES."""
    rows = []
    for rec in records:
        row = {}
        for feat in ALL_MODEL_FEATURES:
            val = rec.get(feat, defaults.get(feat))
            if val is None or (isinstance(val, float) and np.isnan(val)) or val == "":
                val = defaults.get(feat)
            row[feat] = val
        rows.append(row)
    return pd.DataFrame(rows, columns=ALL_MODEL_FEATURES)


def analyze_reasons(
    record: dict[str, Any],
    benchmarks: dict[str, Any],
    attrition_prob: float,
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
    marital = str(record.get("MaritalStatus", "Married"))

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
                "category": "Policy & Workload",
                "severity": "High",
                "title": "Frequent Overtime Burden",
                "detail": "Working overtime is one of the strongest predictors of burnout and short-tenure attrition in this organization.",
            }
        )
        actions.append("Audit workload distribution and reduce mandatory overtime or offer compensatory time off.")
    else:
        protective_factors.append(
            {
                "category": "Policy & Workload",
                "title": "Balanced Overtime Load",
                "detail": "No overtime requirement helps maintain sustainable daily workload.",
            }
        )

    if distance >= 18:
        risk_reasons.append(
            {
                "category": "Commute Struggle",
                "severity": "High",
                "title": f"Long Commute ({int(distance)} km from home)",
                "detail": "Employees travelling 18+ units face high daily commute fatigue, directly correlating with elevated turnover.",
            }
        )
        actions.append("Offer hybrid/remote flexibility or commuter transport allowance to offset travel strain.")
    elif distance >= 10:
        risk_reasons.append(
            {
                "category": "Commute Struggle",
                "severity": "Medium",
                "title": f"Moderate Commute ({int(distance)} km from home)",
                "detail": "Above-average travel distance adds daily friction when combined with overtime or low satisfaction.",
            }
        )
    elif distance <= 5:
        protective_factors.append(
            {
                "category": "Commute",
                "title": f"Short Commute ({int(distance)} km)",
                "detail": "Close proximity to workplace minimizes commute stress.",
            }
        )

    if env_sat <= 2:
        label = ORDINAL_LABELS["EnvironmentSatisfaction"].get(env_sat, str(env_sat))
        risk_reasons.append(
            {
                "category": "Work Environment",
                "severity": "High" if env_sat == 1 else "Medium",
                "title": f"Low Environment Satisfaction ({env_sat} - {label})",
                "detail": "Dissatisfaction with workplace culture, policies, or physical/team environment increases exit intent.",
            }
        )
        actions.append("Conduct a 1-on-1 culture & workspace check-in to address immediate environment pain points.")

    if job_sat <= 2:
        label = ORDINAL_LABELS["JobSatisfaction"].get(job_sat, str(job_sat))
        risk_reasons.append(
            {
                "category": "Role Satisfaction",
                "severity": "High" if job_sat == 1 else "Medium",
                "title": f"Low Job Satisfaction ({job_sat} - {label})",
                "detail": "Low day-to-day role fulfillment signals mismatch between responsibilities and expectations.",
            }
        )
        actions.append("Realign project assignments with employee skill strengths and career goals.")

    if wlb <= 2:
        label = ORDINAL_LABELS["WorkLifeBalance"].get(wlb, str(wlb))
        risk_reasons.append(
            {
                "category": "Work-Life Balance",
                "severity": "High" if wlb == 1 else "Medium",
                "title": f"Strained Work-Life Balance ({wlb} - {label})",
                "detail": "Poor work-life balance accelerates early attrition, especially alongside overtime or frequent travel.",
            }
        )
        actions.append("Establish protected off-hours and flexible scheduling boundaries.")

    if job_inv <= 2:
        label = ORDINAL_LABELS["JobInvolvement"].get(job_inv, str(job_inv))
        risk_reasons.append(
            {
                "category": "Engagement",
                "severity": "Medium",
                "title": f"Low Job Involvement ({job_inv} - {label})",
                "detail": "Disengagement from core project ownership increases likelihood of leaving mid-project.",
            }
        )

    if rel_sat <= 2:
        label = ORDINAL_LABELS["RelationshipSatisfaction"].get(rel_sat, str(rel_sat))
        risk_reasons.append(
            {
                "category": "Team Dynamics",
                "severity": "Medium",
                "title": f"Low Relationship Satisfaction ({rel_sat} - {label})",
                "detail": "Weak peer or manager rapport reduces organizational stickiness.",
            }
        )

    if travel == "Travel_Frequently":
        risk_reasons.append(
            {
                "category": "Policy & Travel",
                "severity": "Medium",
                "title": "Frequent Business Travel",
                "detail": "Frequent travel disrupts personal routines and raises attrition probability.",
            }
        )

    # Compensation vs Skills & Career Growth Drivers
    if income_gap_pct <= -15:
        risk_reasons.append(
            {
                "category": "Salary vs. Skills",
                "severity": "High",
                "title": f"Underpaid vs. Peers ({abs(income_gap_pct):.1f}% below median)",
                "detail": f"Monthly income (${income:,.0f}) trails the Level {job_level} {job_role or 'peer'} median (${peer_median:,.0f}).",
            }
        )
        actions.append(
            f"Review compensation toward the Level {job_level} peer median (${peer_median:,.0f}/month) to retain skills."
        )
    elif income_gap_pct >= 10:
        protective_factors.append(
            {
                "category": "Salary vs. Skills",
                "title": f"Competitive Compensation (+{income_gap_pct:.1f}% above peer median)",
                "detail": f"Monthly income (${income:,.0f}) compares favorably against peer median (${peer_median:,.0f}).",
            }
        )

    if hike <= 12 and income_gap_pct < 0:
        risk_reasons.append(
            {
                "category": "Compensation Growth",
                "severity": "Medium",
                "title": f"Modest Salary Hike ({hike:.0f}%)",
                "detail": "Below-median pay paired with a modest annual hike creates strong external-offer sensitivity.",
            }
        )

    if stock == 0:
        risk_reasons.append(
            {
                "category": "Retention Incentives",
                "severity": "Medium",
                "title": "Zero Stock Option Level (Level 0)",
                "detail": "Lack of equity/long-term vesting incentives lowers switching cost for external recruiters.",
            }
        )
        actions.append("Consider retention bonus or stock option grant tied to 12–24 month project milestones.")
    elif stock >= 1:
        protective_factors.append(
            {
                "category": "Retention Incentives",
                "title": f"Active Stock Options (Level {stock})",
                "detail": "Equity participation strengthens medium-term retention.",
            }
        )

    # Tenure & Early-Career Window (1-2 Year IT Turnover)
    if years_co <= 2:
        risk_reasons.append(
            {
                "category": "Early Tenure Window",
                "severity": "High" if years_co <= 1 else "Medium",
                "title": f"Critical 0–2 Year Tenure Window ({years_co:.0f} yrs at company)",
                "detail": "Employees within their first 1–2 years exhibit the highest exit velocity before projects mature.",
            }
        )
        actions.append("Assign a dedicated mentor and conduct 90-day career path check-ins.")
    elif years_co >= 6:
        protective_factors.append(
            {
                "category": "Tenure Stability",
                "title": f"Established Company Tenure ({years_co:.0f} yrs)",
                "detail": "Longer organizational tenure strongly lowers immediate attrition probability.",
            }
        )

    if years_promo >= 4 and years_co >= 4:
        risk_reasons.append(
            {
                "category": "Career Progression",
                "severity": "Medium",
                "title": f"Promotion Stagnation ({years_promo:.0f} yrs since last promotion)",
                "detail": "Extended time without role advancement can trigger departure despite tenure.",
            }
        )
        actions.append("Define a clear promotion or skill-tier progression roadmap within the next review cycle.")

    if num_companies >= 4:
        risk_reasons.append(
            {
                "category": "Career Mobility",
                "severity": "Medium",
                "title": f"High Past Job Mobility ({num_companies} prior companies)",
                "detail": "History of frequent employer changes indicates higher willingness to switch roles.",
            }
        )

    if years_mgr == 0 and years_co >= 1:
        risk_reasons.append(
            {
                "category": "Management Stability",
                "severity": "Low",
                "title": "New Manager Transition (< 1 yr with current manager)",
                "detail": "Recent manager changes can destabilize expectations during ongoing projects.",
            }
        )

    if age <= 26 and marital == "Single":
        risk_reasons.append(
            {
                "category": "Demographic Mobility",
                "severity": "Low",
                "title": f"Early-Career Mobility Profile (Age {age}, Single)",
                "detail": "Younger single professionals statistically explore external opportunities more readily.",
            }
        )

    # Ensure at least one summary message even for ultra-low-risk profiles
    if not risk_reasons:
        risk_reasons.append(
            {
                "category": "Overall Profile",
                "severity": "Low",
                "title": "No Major Risk Red Flags Detected",
                "detail": "Compensation, satisfaction, commute, and tenure indicators align well with retained employees.",
            }
        )

    if not actions:
        actions.append("Maintain current compensation competitiveness and periodic career growth check-ins.")

    retention_pct = round((1.0 - attrition_prob) * 100.0, 2)
    risk_pct = round(attrition_prob * 100.0, 2)
    if risk_pct >= 55:
        tier = "High Risk"
    elif risk_pct >= 30:
        tier = "Moderate Risk"
    else:
        tier = "Low Risk"

    return {
        "attrition_risk_pct": risk_pct,
        "retention_pct": retention_pct,
        "risk_tier": tier,
        "peer_median_income": round(float(peer_median), 2),
        "education_median_income": round(float(edu_median), 2),
        "income_vs_peer_pct": round(float(income_gap_pct), 2),
        "risk_reasons": risk_reasons[:6],
        "protective_factors": protective_factors[:4],
        "recommended_actions": actions[:4],
    }
