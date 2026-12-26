"""Exploratory Data Analysis (EDA) and Data Info computation helpers."""

from typing import Any

import numpy as np
import pandas as pd

from .constants import CONSTANT_COLS, ORDINAL_LABELS, TARGET_COL


def compute_data_info(df: pd.DataFrame) -> dict[str, Any]:
    """Return structural summary and per-column metadata for a DataFrame."""
    attrition_counts = (
        df[TARGET_COL].value_counts().to_dict() if TARGET_COL in df.columns else {}
    )
    yes_count = int(attrition_counts.get("Yes", 0))
    no_count = int(attrition_counts.get("No", 0))
    total = int(len(df))

    columns_info = []
    for col in df.columns:
        series = df[col]
        is_num = pd.api.types.is_numeric_dtype(series)
        mean_or_mode = (
            round(float(series.mean()), 2)
            if is_num and series.notna().any()
            else (str(series.mode().iloc[0]) if series.mode().size > 0 else "N/A")
        )
        columns_info.append(
            {
                "column": col,
                "dtype": str(series.dtype),
                "non_null": int(series.notna().sum()),
                "null_count": int(series.isna().sum()),
                "unique": int(series.nunique()),
                "mean_or_mode": mean_or_mode,
                "is_constant": col in CONSTANT_COLS or int(series.nunique()) <= 1,
            }
        )

    return {
        "rows": total,
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_columns": int(df.select_dtypes(include=[np.number]).shape[1]),
        "categorical_columns": int(df.select_dtypes(exclude=[np.number]).shape[1]),
        "attrition_yes": yes_count,
        "attrition_no": no_count,
        "attrition_rate_pct": round((yes_count / total) * 100, 2) if total and TARGET_COL in df.columns else 0.0,
        "retention_rate_pct": round((no_count / total) * 100, 2) if total and TARGET_COL in df.columns else 0.0,
        "has_attrition_col": TARGET_COL in df.columns,
        "constant_columns": [c for c in CONSTANT_COLS if c in df.columns],
        "columns_info": columns_info,
    }


def _rate_by_category(df: pd.DataFrame, col: str, label_map: dict[int, str] | None = None) -> dict[str, Any]:
    """Compute headcount, attrition count, and attrition rate % grouped by a column."""
    if col not in df.columns:
        return {"labels": [], "total": [], "attrited": [], "retained": [], "attrition_rate": []}

    work = df[[col, TARGET_COL]].dropna(subset=[col]).copy()
    work["_attr"] = (work[TARGET_COL] == "Yes").astype(int)
    grouped = (
        work.groupby(col, observed=False)
        .agg(total=("_attr", "count"), attrited=("_attr", "sum"))
        .reset_index()
    )
    grouped["retained"] = grouped["total"] - grouped["attrited"]
    grouped["attrition_rate"] = np.where(
        grouped["total"] > 0, (grouped["attrited"] / grouped["total"] * 100).round(2), 0.0
    )

    if label_map:
        grouped["label"] = grouped[col].map(lambda x: f"{int(x)} - {label_map.get(int(x), str(x))}")
    else:
        grouped["label"] = grouped[col].astype(str)

    return {
        "labels": grouped["label"].tolist(),
        "total": grouped["total"].astype(int).tolist(),
        "attrited": grouped["attrited"].astype(int).tolist(),
        "retained": grouped["retained"].astype(int).tolist(),
        "attrition_rate": grouped["attrition_rate"].astype(float).tolist(),
    }


def compute_eda_payload(df: pd.DataFrame) -> dict[str, Any]:
    """Compute visual database representation and 8 essential attribute chart payloads."""
    work = df.copy()
    work["_attr"] = (work[TARGET_COL] == "Yes").astype(int)

    dept_stats = _rate_by_category(work, "Department")

    if "JobRole" in work.columns:
        role_grouped = (
            work.groupby("JobRole")
            .agg(total=("_attr", "count"), attrited=("_attr", "sum"))
            .reset_index()
            .sort_values("attrited", ascending=True)
        )
        role_grouped["retained"] = role_grouped["total"] - role_grouped["attrited"]
        role_grouped["attrition_rate"] = (role_grouped["attrited"] / role_grouped["total"] * 100).round(2)
        jobrole_breakdown = {
            "labels": role_grouped["JobRole"].tolist(),
            "retained": role_grouped["retained"].astype(int).tolist(),
            "attrited": role_grouped["attrited"].astype(int).tolist(),
            "attrition_rate": role_grouped["attrition_rate"].astype(float).tolist(),
        }
    else:
        jobrole_breakdown = {"labels": [], "retained": [], "attrited": [], "attrition_rate": []}

    num_cols = [
        c
        for c in work.select_dtypes(include=[np.number]).columns
        if c not in CONSTANT_COLS + ["EmployeeNumber", "_attr"]
    ]
    corr_series = work[num_cols].corrwith(work["_attr"]).dropna().sort_values()
    corr_top = pd.concat([corr_series.head(6), corr_series.tail(6)]).drop_duplicates()

    # 1. DistanceFromHome by JobRole and Attrition
    if "JobRole" in work.columns and "DistanceFromHome" in work.columns:
        dist_role = (
            work.groupby(["JobRole", TARGET_COL])["DistanceFromHome"]
            .mean()
            .unstack(fill_value=0)
            .round(2)
        )
        if "Yes" in dist_role.columns:
            dist_role = dist_role.sort_values("Yes", ascending=False)
        dist_payload = {
            "roles": dist_role.index.tolist(),
            "yes_avg_distance": dist_role["Yes"].tolist() if "Yes" in dist_role.columns else [0.0] * len(dist_role),
            "no_avg_distance": dist_role["No"].tolist() if "No" in dist_role.columns else [0.0] * len(dist_role),
        }
    else:
        dist_payload = {"roles": [], "yes_avg_distance": [], "no_avg_distance": []}

    # 2. Average MonthlyIncome by Education and Attrition
    if "Education" in work.columns and "MonthlyIncome" in work.columns:
        inc_edu = (
            work.groupby(["Education", TARGET_COL])["MonthlyIncome"]
            .mean()
            .unstack(fill_value=0)
            .round(2)
        )
        edu_labels = [
            f"{int(lvl)} - {ORDINAL_LABELS['Education'].get(int(lvl), str(lvl))}"
            for lvl in inc_edu.index
        ]
        inc_payload = {
            "education_levels": edu_labels,
            "yes_avg_income": inc_edu["Yes"].tolist() if "Yes" in inc_edu.columns else [0.0] * len(inc_edu),
            "no_avg_income": inc_edu["No"].tolist() if "No" in inc_edu.columns else [0.0] * len(inc_edu),
        }
    else:
        inc_payload = {"education_levels": [], "yes_avg_income": [], "no_avg_income": []}

    overtime_stats = _rate_by_category(work, "OverTime")
    job_sat_stats = _rate_by_category(work, "JobSatisfaction", ORDINAL_LABELS["JobSatisfaction"])
    env_sat_stats = _rate_by_category(work, "EnvironmentSatisfaction", ORDINAL_LABELS["EnvironmentSatisfaction"])
    wlb_stats = _rate_by_category(work, "WorkLifeBalance", ORDINAL_LABELS["WorkLifeBalance"])

    if "YearsAtCompany" in work.columns:
        bins = [-0.1, 1, 2, 5, 10, 100]
        labels = ["0-1 yr", "2 yrs", "3-5 yrs", "6-10 yrs", "10+ yrs"]
        work["TenureBucket"] = pd.cut(work["YearsAtCompany"], bins=bins, labels=labels)
        tenure_stats = _rate_by_category(work, "TenureBucket")
    else:
        tenure_stats = {"labels": [], "total": [], "attrited": [], "retained": [], "attrition_rate": []}

    if "Age" in work.columns:
        age_bins = [17, 25, 32, 40, 48, 100]
        age_labels = ["18-25", "26-32", "33-40", "41-48", "49-60+"]
        work["AgeBucket"] = pd.cut(work["Age"], bins=age_bins, labels=age_labels)
        age_stats = _rate_by_category(work, "AgeBucket")
    else:
        age_stats = {"labels": [], "total": [], "attrited": [], "retained": [], "attrition_rate": []}

    return {
        "database_overview": {
            "attrition_split": {
                "Retained (No)": int((work[TARGET_COL] == "No").sum()),
                "Attrited (Yes)": int((work[TARGET_COL] == "Yes").sum()),
            },
            "department_breakdown": dept_stats,
            "jobrole_breakdown": jobrole_breakdown,
            "correlations_with_attrition": {
                "features": corr_top.index.tolist(),
                "values": corr_top.round(4).tolist(),
            },
        },
        "essential_8": {
            "distance_by_role_attrition": dist_payload,
            "income_by_education_attrition": inc_payload,
            "overtime": overtime_stats,
            "job_satisfaction": job_sat_stats,
            "environment_satisfaction": env_sat_stats,
            "work_life_balance": wlb_stats,
            "years_at_company": tenure_stats,
            "age_distribution": age_stats,
        },
    }
