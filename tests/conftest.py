"""Shared pytest fixtures generating synthetic valid and intentionally broken HR sheets."""

from __future__ import annotations

import io
import numpy as np
import pandas as pd
import pytest


def make_valid_hr_df(n_rows: int = 40, seed: int = 7) -> pd.DataFrame:
    """Create a realistic synthetic IBM-format HR DataFrame with >= 10 balanced rows."""
    rng = np.random.default_rng(seed)
    ages = rng.integers(22, 58, size=n_rows)
    job_levels = rng.integers(1, 5, size=n_rows)
    incomes = job_levels * 2400 + rng.integers(400, 1800, size=n_rows)
    overtime = rng.choice(["Yes", "No"], size=n_rows, p=[0.35, 0.65])
    # Deterministic-ish risk signal so both Yes and No appear cleanly
    risk_score = (overtime == "Yes").astype(float) * 0.4 + (incomes < 4200).astype(float) * 0.35
    attrition = np.where(risk_score + rng.uniform(0, 0.4, size=n_rows) > 0.65, "Yes", "No")
    # Guarantee at least 6 of each class for stratified folds
    attrition[:6] = "Yes"
    attrition[6:14] = "No"

    return pd.DataFrame(
        {
            "EmployeeNumber": np.arange(1001, 1001 + n_rows),
            "Attrition": attrition,
            "Age": ages,
            "BusinessTravel": rng.choice(["Travel_Rarely", "Travel_Frequently", "Non-Travel"], size=n_rows),
            "DailyRate": rng.integers(200, 1400, size=n_rows),
            "Department": rng.choice(["Sales", "Research & Development", "Human Resources"], size=n_rows),
            "DistanceFromHome": rng.integers(1, 29, size=n_rows),
            "Education": rng.integers(1, 6, size=n_rows),
            "EducationField": rng.choice(["Life Sciences", "Medical", "Marketing", "Technical Degree"], size=n_rows),
            "EnvironmentSatisfaction": rng.integers(1, 5, size=n_rows),
            "Gender": rng.choice(["Male", "Female"], size=n_rows),
            "HourlyRate": rng.integers(35, 95, size=n_rows),
            "JobInvolvement": rng.integers(1, 5, size=n_rows),
            "JobLevel": job_levels,
            "JobRole": rng.choice(["Sales Executive", "Research Scientist", "Laboratory Technician"], size=n_rows),
            "JobSatisfaction": rng.integers(1, 5, size=n_rows),
            "MaritalStatus": rng.choice(["Single", "Married", "Divorced"], size=n_rows),
            "MonthlyIncome": incomes,
            "MonthlyRate": rng.integers(3000, 26000, size=n_rows),
            "NumCompaniesWorked": rng.integers(0, 8, size=n_rows),
            "OverTime": overtime,
            "PercentSalaryHike": rng.integers(11, 24, size=n_rows),
            "PerformanceRating": rng.choice([3, 4], size=n_rows),
            "RelationshipSatisfaction": rng.integers(1, 5, size=n_rows),
            "StockOptionLevel": rng.integers(0, 4, size=n_rows),
            "TotalWorkingYears": np.clip(ages - 21, 0, 35),
            "TrainingTimesLastYear": rng.integers(0, 6, size=n_rows),
            "WorkLifeBalance": rng.integers(1, 5, size=n_rows),
            "YearsAtCompany": np.clip(rng.integers(0, 12, size=n_rows), 0, np.maximum(0, ages - 21)),
            "YearsInCurrentRole": rng.integers(0, 8, size=n_rows),
            "YearsSinceLastPromotion": rng.integers(0, 7, size=n_rows),
            "YearsWithCurrManager": rng.integers(0, 8, size=n_rows),
        }
    )


def df_to_xlsx_bytes(df: pd.DataFrame) -> bytes:
    """Serialize any DataFrame into in-memory .xlsx bytes for upload tests."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False)
    return buf.getvalue()


@pytest.fixture()
def valid_hr_df() -> pd.DataFrame:
    return make_valid_hr_df(n_rows=45, seed=11)
