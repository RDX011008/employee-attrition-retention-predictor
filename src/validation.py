"""Strict Pandera-based schema and integrity validation for uploaded HR datasets."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pandera.pandas as pa

from src.constants import (
    ALL_MODEL_FEATURES,
    DEFAULT_CSV_PATH,
    ID_COL,
    NUMERIC_FEATURES,
    TARGET_COL,
)


MIN_UPLOAD_ROWS = 10

REQUIRED_CORE_COLUMNS = [
    "Age",
    "Department",
    "DistanceFromHome",
    "Education",
    "EnvironmentSatisfaction",
    "JobLevel",
    "JobRole",
    "JobSatisfaction",
    "MonthlyIncome",
    "OverTime",
    "TotalWorkingYears",
    "WorkLifeBalance",
    "YearsAtCompany",
]

VALID_ATTRITION_VALUES = {"Yes", "No", "1", "0", "True", "False", "true", "false", "yes", "no"}
VALID_OVERTIME_VALUES = {"Yes", "No", "1", "0", "True", "False", "true", "false", "yes", "no"}


class DatasetValidationError(ValueError):
    """Raised when an uploaded spreadsheet violates TalentGuard schema or quality checks."""


def _normalize_yes_no_series(series: pd.Series, field_name: str) -> pd.Series:
    """Normalize Yes/No variants cleanly while rejecting arbitrary invalid labels."""
    if series.isna().any():
        bad_count = int(series.isna().sum())
        raise DatasetValidationError(
            f"Column '{field_name}' contains {bad_count} missing value(s); expected 'Yes' or 'No'."
        )

    cleaned = series.astype(str).str.strip()
    lowered = cleaned.str.lower()
    mapping = {
        "yes": "Yes",
        "1": "Yes",
        "1.0": "Yes",
        "true": "Yes",
        "no": "No",
        "0": "No",
        "0.0": "No",
        "false": "No",
    }
    normalized = lowered.map(mapping)
    invalid_mask = normalized.isna()
    if invalid_mask.any():
        samples = cleaned[invalid_mask].unique()[:5].tolist()
        raise DatasetValidationError(
            f"Column '{field_name}' contains invalid value(s) {samples}; expected only 'Yes' or 'No'."
        )
    return normalized


def _validate_numeric_column(df: pd.DataFrame, col: str) -> None:
    """Verify every non-missing value parses cleanly as a finite number."""
    series = df[col]
    if pd.api.types.is_numeric_dtype(series):
        if series.isna().any():
            raise DatasetValidationError(
                f"Numeric column '{col}' contains {int(series.isna().sum())} missing/NaN value(s)."
            )
        vals = series.to_numpy(dtype=float)
        if not np.all(np.isfinite(vals)):
            raise DatasetValidationError(f"Numeric column '{col}' contains infinite (Inf/-Inf) values.")
        return

    raw_str = series.astype(str).str.strip()
    missing_mask = series.isna() | (raw_str == "") | raw_str.str.lower().isin({"nan", "none", "null"})
    if missing_mask.any():
        raise DatasetValidationError(
            f"Numeric column '{col}' contains {int(missing_mask.sum())} blank or missing value(s)."
        )

    parsed = pd.to_numeric(raw_str, errors="coerce")
    bad_mask = parsed.isna() | ~np.isfinite(parsed.fillna(0.0))
    if bad_mask.any():
        samples = raw_str[bad_mask].unique()[:5].tolist()
        raise DatasetValidationError(
            f"Numeric column '{col}' contains non-numeric text {samples}."
        )
    df[col] = parsed


def _build_pandera_schema(present_cols: set[str]) -> pa.DataFrameSchema:
    """Build a dynamic Pandera DataFrameSchema covering all present HR columns."""
    columns: dict[str, pa.Column] = {}

    bounds_spec: dict[str, tuple[float, float, str]] = {
        "Age": (18, 75, "Age must be between 18 and 75."),
        "MonthlyIncome": (1e-6, 1_000_000, "MonthlyIncome must be strictly positive (> 0)."),
        "DistanceFromHome": (0, 250, "DistanceFromHome must be non-negative (0-250 km)."),
        "DailyRate": (1, 100_000, "DailyRate must be positive."),
        "HourlyRate": (1, 10_000, "HourlyRate must be positive."),
        "MonthlyRate": (1, 1_000_000, "MonthlyRate must be positive."),
        "Education": (1, 5, "Education must be between 1 and 5."),
        "EnvironmentSatisfaction": (1, 4, "EnvironmentSatisfaction must be between 1 and 4."),
        "JobInvolvement": (1, 4, "JobInvolvement must be between 1 and 4."),
        "JobLevel": (1, 5, "JobLevel must be between 1 and 5."),
        "JobSatisfaction": (1, 4, "JobSatisfaction must be between 1 and 4."),
        "PerformanceRating": (1, 4, "PerformanceRating must be between 1 and 4."),
        "RelationshipSatisfaction": (1, 4, "RelationshipSatisfaction must be between 1 and 4."),
        "WorkLifeBalance": (1, 4, "WorkLifeBalance must be between 1 and 4."),
        "NumCompaniesWorked": (0, 60, "NumCompaniesWorked must be non-negative."),
        "PercentSalaryHike": (0, 100, "PercentSalaryHike must be between 0 and 100."),
        "StockOptionLevel": (0, 5, "StockOptionLevel must be between 0 and 5."),
        "TotalWorkingYears": (0, 65, "TotalWorkingYears must be non-negative (0-65)."),
        "TrainingTimesLastYear": (0, 50, "TrainingTimesLastYear must be between 0 and 50."),
        "YearsAtCompany": (0, 65, "YearsAtCompany must be non-negative."),
        "YearsInCurrentRole": (0, 65, "YearsInCurrentRole must be non-negative."),
        "YearsSinceLastPromotion": (0, 65, "YearsSinceLastPromotion must be non-negative."),
        "YearsWithCurrManager": (0, 65, "YearsWithCurrManager must be non-negative."),
    }

    for col, (lo, hi, msg) in bounds_spec.items():
        if col in present_cols:
            checks = [
                pa.Check.ge(lo, error=msg) if col != "MonthlyIncome" else pa.Check.gt(0, error=msg),
                pa.Check.le(hi, error=msg),
            ]
            columns[col] = pa.Column(float, checks=checks, nullable=False, coerce=True)

    for col in ("Department", "JobRole", "BusinessTravel", "EducationField"):
        if col in present_cols:
            columns[col] = pa.Column(
                str,
                checks=[pa.Check(lambda s: s.str.strip().str.len() > 0, error=f"'{col}' cannot contain empty labels.")],
                nullable=False,
                coerce=True,
            )

    if "OverTime" in present_cols:
        columns["OverTime"] = pa.Column(
            str,
            checks=[pa.Check.isin(["Yes", "No"], error="OverTime must contain only 'Yes' or 'No'.")],
            nullable=False,
            coerce=True,
        )

    if TARGET_COL in present_cols:
        columns[TARGET_COL] = pa.Column(
            str,
            checks=[pa.Check.isin(["Yes", "No"], error="Attrition must contain only 'Yes' or 'No'.")],
            nullable=False,
            coerce=True,
        )

    return pa.DataFrameSchema(columns, strict=False, coerce=True)


def validate_hr_dataframe(
    df_raw: pd.DataFrame,
    require_target: bool = False,
    min_rows: int = MIN_UPLOAD_ROWS,
) -> pd.DataFrame:
    """Validate uploaded HR spreadsheet structure, dtypes, and domain constraints via Pandera.

    Raises DatasetValidationError with a readable explanation on invalid uploads.
    """
    if df_raw is None or not isinstance(df_raw, pd.DataFrame):
        raise DatasetValidationError("No tabular spreadsheet data was provided.")

    if df_raw.empty or len(df_raw.columns) == 0:
        raise DatasetValidationError("Uploaded spreadsheet is empty (0 rows or 0 columns).")

    df = df_raw.copy()
    df.columns = [str(c).strip() for c in df.columns]

    if len(df) < min_rows:
        raise DatasetValidationError(
            f"Uploaded spreadsheet has only {len(df)} row(s); at least {min_rows} employee rows are required."
        )

    missing_required = [c for c in REQUIRED_CORE_COLUMNS if c not in df.columns]
    if missing_required:
        raise DatasetValidationError(
            "Uploaded file is missing required HR attribute column(s): "
            + ", ".join(missing_required)
        )

    if require_target and TARGET_COL not in df.columns:
        raise DatasetValidationError(
            f"Required target column '{TARGET_COL}' ('Yes'/'No') was not found in uploaded spreadsheet."
        )

    if "OverTime" in df.columns:
        df["OverTime"] = _normalize_yes_no_series(df["OverTime"], "OverTime")

    if TARGET_COL in df.columns:
        df[TARGET_COL] = _normalize_yes_no_series(df[TARGET_COL], TARGET_COL)
        distinct_classes = set(df[TARGET_COL].unique())
        if len(distinct_classes) < 2:
            raise DatasetValidationError(
                f"Target column '{TARGET_COL}' must include both 'Yes' and 'No' classes to train models "
                f"(found only {sorted(distinct_classes)})."
            )
        class_counts = df[TARGET_COL].value_counts()
        if int(class_counts.min()) < 3:
            raise DatasetValidationError(
                f"Both 'Yes' and 'No' classes in '{TARGET_COL}' need at least 3 rows for cross-validation "
                f"(minimum class count found: {int(class_counts.min())})."
            )

    present_cols = set(df.columns)
    orig_int_cols = {
        col for col in NUMERIC_FEATURES if col in present_cols and pd.api.types.is_integer_dtype(df[col])
    }
    for col in NUMERIC_FEATURES:
        if col in present_cols and not pd.api.types.is_numeric_dtype(df[col]):
            _validate_numeric_column(df, col)
        elif col in present_cols:
            _validate_numeric_column(df, col)

    schema = _build_pandera_schema(present_cols)
    try:
        validated = schema.validate(df, lazy=False)
    except pa.errors.SchemaError as exc:
        failure_msg = str(exc.failure_cases) if hasattr(exc, "failure_cases") else str(exc)
        reason = getattr(exc, "check", None) or str(exc)
        raise DatasetValidationError(f"Schema validation failed: {exc}") from exc

    # Preserve readable integer dtypes cleanly (avoid heavy full-column float conversion checks on native int cols)
    for col in NUMERIC_FEATURES:
        if col in validated.columns:
            series = validated[col]
            if col in orig_int_cols:
                validated[col] = series.astype(np.int64)
            else:
                arr = series.to_numpy(dtype=float)
                if np.all(arr == np.floor(arr)):
                    validated[col] = series.astype(np.int64)

    return validated


def clean_schema_and_align(
    df_raw: pd.DataFrame,
    fallback_defaults: dict[str, Any] | None = None,
    require_target: bool = False,
) -> tuple[pd.DataFrame, bool]:
    """Validate uploaded HR DataFrame, synthesize EmployeeNumber if missing, and align optional features."""
    validated = validate_hr_dataframe(df_raw, require_target=require_target)
    has_target = TARGET_COL in validated.columns

    df = validated.copy()
    if ID_COL not in df.columns:
        df[ID_COL] = np.arange(1, len(df) + 1)

    if fallback_defaults is None:
        base_df = pd.read_csv(DEFAULT_CSV_PATH)
        fallback_defaults = {
            c: (
                int(round(base_df[c].median()))
                if c in NUMERIC_FEATURES
                else str(base_df[c].mode().iloc[0])
            )
            for c in ALL_MODEL_FEATURES
            if c in base_df.columns
        }

    for col in ALL_MODEL_FEATURES:
        if col not in df.columns:
            df[col] = fallback_defaults[col]

    return df, has_target
