"""Exploratory Data Analysis (EDA) and Data Info computation helpers (1M+ row ready)."""

from typing import Any

import numpy as np
import pandas as pd

from .constants import CONSTANT_COLS, ORDINAL_LABELS, TARGET_COL


def compute_data_info(df: pd.DataFrame) -> dict[str, Any]:
    """Return structural summary and per-column metadata without copying the DataFrame."""
    total = int(len(df))
    has_attr = TARGET_COL in df.columns
    if has_attr and total:
        vc = df[TARGET_COL].value_counts()
        yes_count = int(vc.get("Yes", 0))
        no_count = int(vc.get("No", 0))
    else:
        yes_count = 0
        no_count = 0

    if total > 0:
        row_hashes = pd.util.hash_pandas_object(df, index=False)
        duplicate_rows = int(row_hashes.duplicated().sum())
    else:
        duplicate_rows = 0

    columns_info = []
    missing_total = 0
    num_cols_count = 0
    cat_cols_count = 0

    for col in df.columns:
        series = df[col]
        null_cnt = int(series.isna().sum())
        non_null = total - null_cnt
        missing_total += null_cnt
        is_num = pd.api.types.is_numeric_dtype(series)
        if is_num:
            num_cols_count += 1
        else:
            cat_cols_count += 1
        uniq = int(series.nunique(dropna=True))

        if is_num and non_null > 0:
            mean_or_mode: Any = round(float(series.mean()), 2)
        elif non_null > 0:
            sample_s = series if total <= 100_000 else series.iloc[:: max(1, total // 100_000)]
            m = sample_s.mode()
            mean_or_mode = str(m.iloc[0]) if len(m) > 0 else "N/A"
        else:
            mean_or_mode = "N/A"

        columns_info.append(
            {
                "column": col,
                "dtype": str(series.dtype),
                "non_null": non_null,
                "null_count": null_cnt,
                "unique": uniq,
                "mean_or_mode": mean_or_mode,
                "is_constant": col in CONSTANT_COLS or uniq <= 1,
            }
        )

    return {
        "rows": total,
        "columns": int(df.shape[1]),
        "missing_values": int(missing_total),
        "duplicate_rows": duplicate_rows,
        "numeric_columns": num_cols_count,
        "categorical_columns": cat_cols_count,
        "attrition_yes": yes_count,
        "attrition_no": no_count,
        "attrition_rate_pct": round((yes_count / total) * 100, 2) if total and has_attr else 0.0,
        "retention_rate_pct": round((no_count / total) * 100, 2) if total and has_attr else 0.0,
        "has_attrition_col": has_attr,
        "constant_columns": [c for c in CONSTANT_COLS if c in df.columns],
        "columns_info": columns_info,
    }


def _rate_by_series(
    series: pd.Series,
    attr_vec: np.ndarray,
    label_map: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Compute headcount, attrition count, and attrition rate % grouped by a Series."""
    mask = series.notna().to_numpy()
    work = pd.DataFrame({"val": series[mask], "_attr": attr_vec[mask]})
    grouped = (
        work.groupby("val", observed=False)
        .agg(total=("_attr", "count"), attrited=("_attr", "sum"))
        .reset_index()
    )
    grouped["retained"] = grouped["total"] - grouped["attrited"]
    grouped["attrition_rate"] = np.where(
        grouped["total"] > 0, (grouped["attrited"] / grouped["total"] * 100).round(2), 0.0
    )

    if label_map:
        labels = [f"{int(x)} - {label_map.get(int(x), str(x))}" for x in grouped["val"]]
    else:
        labels = grouped["val"].astype(str).tolist()

    return {
        "labels": labels,
        "total": grouped["total"].astype(int).tolist(),
        "attrited": grouped["attrited"].astype(int).tolist(),
        "retained": grouped["retained"].astype(int).tolist(),
        "attrition_rate": grouped["attrition_rate"].astype(float).tolist(),
    }


def compute_eda_payload(df: pd.DataFrame, target_override: np.ndarray | None = None) -> dict[str, Any]:
    """Compute visual database representation and 8 essential attributes across 1M+ rows cleanly."""
    if target_override is not None:
        attr_vec = target_override.astype(np.uint8, copy=False)
        target_labels = pd.Series(np.where(attr_vec == 1, "Yes", "No"), index=df.index)
    else:
        target_labels = df[TARGET_COL]
        attr_vec = (target_labels == "Yes").to_numpy(dtype=np.uint8)

    yes_total = int(attr_vec.sum())
    no_total = int(len(attr_vec) - yes_total)

    dept_stats = (
        _rate_by_series(df["Department"], attr_vec)
        if "Department" in df.columns
        else {"labels": [], "total": [], "attrited": [], "retained": [], "attrition_rate": []}
    )

    if "JobRole" in df.columns:
        role_df = pd.DataFrame({"JobRole": df["JobRole"], "_attr": attr_vec})
        role_grouped = (
            role_df.groupby("JobRole", observed=False)
            .agg(total=("_attr", "count"), attrited=("_attr", "sum"))
            .reset_index()
            .sort_values("attrited", ascending=True)
        )
        role_grouped["retained"] = role_grouped["total"] - role_grouped["attrited"]
        role_grouped["attrition_rate"] = (role_grouped["attrited"] / role_grouped["total"] * 100).round(2)
        jobrole_breakdown = {
            "labels": role_grouped["JobRole"].astype(str).tolist(),
            "retained": role_grouped["retained"].astype(int).tolist(),
            "attrited": role_grouped["attrited"].astype(int).tolist(),
            "attrition_rate": role_grouped["attrition_rate"].astype(float).tolist(),
        }
    else:
        jobrole_breakdown = {"labels": [], "retained": [], "attrited": [], "attrition_rate": []}

    num_cols = [
        c
        for c in df.select_dtypes(include=[np.number]).columns
        if c not in CONSTANT_COLS + ["EmployeeNumber"]
    ]
    attr_series = pd.Series(attr_vec.astype(np.float32), index=df.index)
    corr_dict = {}
    for col in num_cols:
        c_val = df[col].corr(attr_series)
        if pd.notna(c_val):
            corr_dict[col] = float(c_val)
    corr_series = pd.Series(corr_dict).sort_values() if corr_dict else pd.Series(dtype=float)
    corr_top = pd.concat([corr_series.head(6), corr_series.tail(6)]).drop_duplicates()

    # 1. DistanceFromHome by JobRole and Attrition
    if "JobRole" in df.columns and "DistanceFromHome" in df.columns:
        dist_df = pd.DataFrame(
            {"JobRole": df["JobRole"], "_t": target_labels, "DistanceFromHome": df["DistanceFromHome"]}
        )
        dist_role = (
            dist_df.groupby(["JobRole", "_t"], observed=False)["DistanceFromHome"]
            .mean()
            .unstack(fill_value=0)
            .round(2)
        )
        if "Yes" in dist_role.columns:
            dist_role = dist_role.sort_values("Yes", ascending=False)
        dist_payload = {
            "roles": dist_role.index.astype(str).tolist(),
            "yes_avg_distance": dist_role["Yes"].tolist() if "Yes" in dist_role.columns else [0.0] * len(dist_role),
            "no_avg_distance": dist_role["No"].tolist() if "No" in dist_role.columns else [0.0] * len(dist_role),
        }
    else:
        dist_payload = {"roles": [], "yes_avg_distance": [], "no_avg_distance": []}

    # 2. Average MonthlyIncome by Education and Attrition
    if "Education" in df.columns and "MonthlyIncome" in df.columns:
        inc_df = pd.DataFrame(
            {"Education": df["Education"], "_t": target_labels, "MonthlyIncome": df["MonthlyIncome"]}
        )
        inc_edu = (
            inc_df.groupby(["Education", "_t"], observed=False)["MonthlyIncome"]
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

    empty_stats = {"labels": [], "total": [], "attrited": [], "retained": [], "attrition_rate": []}
    overtime_stats = _rate_by_series(df["OverTime"], attr_vec) if "OverTime" in df.columns else empty_stats
    job_sat_stats = _rate_by_series(df["JobSatisfaction"], attr_vec, ORDINAL_LABELS["JobSatisfaction"]) if "JobSatisfaction" in df.columns else empty_stats
    env_sat_stats = _rate_by_series(df["EnvironmentSatisfaction"], attr_vec, ORDINAL_LABELS["EnvironmentSatisfaction"]) if "EnvironmentSatisfaction" in df.columns else empty_stats
    wlb_stats = _rate_by_series(df["WorkLifeBalance"], attr_vec, ORDINAL_LABELS["WorkLifeBalance"]) if "WorkLifeBalance" in df.columns else empty_stats

    if "YearsAtCompany" in df.columns:
        tenure_bucket = pd.cut(
            df["YearsAtCompany"],
            bins=[-0.1, 1, 2, 5, 10, 100],
            labels=["0-1 yr", "2 yrs", "3-5 yrs", "6-10 yrs", "10+ yrs"],
        )
        tenure_stats = _rate_by_series(tenure_bucket, attr_vec)
    else:
        tenure_stats = empty_stats

    if "Age" in df.columns:
        age_bucket = pd.cut(
            df["Age"],
            bins=[17, 25, 32, 40, 48, 100],
            labels=["18-25", "26-32", "33-40", "41-48", "49-60+"],
        )
        age_stats = _rate_by_series(age_bucket, attr_vec)
    else:
        age_stats = empty_stats

    return {
        "database_overview": {
            "attrition_split": {
                "Retained (No)": no_total,
                "Attrited (Yes)": yes_total,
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
