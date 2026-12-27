"""Tests for strict Pandera schema validation and malformed upload rejection."""

from __future__ import annotations

import pandas as pd
import pytest

from src.service import parse_uploaded_bytes
from src.validation import DatasetValidationError, validate_hr_dataframe
from tests.conftest import df_to_xlsx_bytes, make_valid_hr_df


def test_valid_hr_dataframe_passes(valid_hr_df: pd.DataFrame) -> None:
    cleaned = validate_hr_dataframe(valid_hr_df, require_target=True)
    assert len(cleaned) == len(valid_hr_df)
    assert set(cleaned["Attrition"].unique()) == {"Yes", "No"}


def test_empty_dataframe_raises() -> None:
    with pytest.raises(DatasetValidationError, match="empty"):
        validate_hr_dataframe(pd.DataFrame())


def test_empty_xlsx_bytes_raises() -> None:
    empty_xlsx = df_to_xlsx_bytes(pd.DataFrame())
    df_empty = parse_uploaded_bytes("empty.xlsx", empty_xlsx)
    with pytest.raises(DatasetValidationError, match="empty"):
        validate_hr_dataframe(df_empty)


def test_fewer_than_10_rows_raises() -> None:
    small_df = make_valid_hr_df(n_rows=20).head(7)
    with pytest.raises(DatasetValidationError, match="at least 10"):
        validate_hr_dataframe(small_df)


def test_missing_required_columns_raises(valid_hr_df: pd.DataFrame) -> None:
    broken = valid_hr_df.drop(columns=["MonthlyIncome", "OverTime"])
    with pytest.raises(DatasetValidationError, match="MonthlyIncome"):
        validate_hr_dataframe(broken)


def test_text_in_age_raises(valid_hr_df: pd.DataFrame) -> None:
    broken = valid_hr_df.copy()
    broken["Age"] = broken["Age"].astype(object)
    broken.loc[0, "Age"] = "thirty-five"
    with pytest.raises(DatasetValidationError, match="Age"):
        validate_hr_dataframe(broken)


def test_negative_or_zero_salary_raises(valid_hr_df: pd.DataFrame) -> None:
    broken_neg = valid_hr_df.copy()
    broken_neg.loc[1, "MonthlyIncome"] = -2500
    with pytest.raises(DatasetValidationError, match="MonthlyIncome"):
        validate_hr_dataframe(broken_neg)

    broken_zero = valid_hr_df.copy()
    broken_zero.loc[2, "MonthlyIncome"] = 0
    with pytest.raises(DatasetValidationError, match="MonthlyIncome"):
        validate_hr_dataframe(broken_zero)


def test_single_class_attrition_raises(valid_hr_df: pd.DataFrame) -> None:
    broken = valid_hr_df.copy()
    broken["Attrition"] = "No"
    with pytest.raises(DatasetValidationError, match="Yes.*No|classes"):
        validate_hr_dataframe(broken, require_target=True)


def test_unsupported_file_extension_raises() -> None:
    with pytest.raises(DatasetValidationError, match="Unsupported"):
        parse_uploaded_bytes("payload.json", b"{}")
