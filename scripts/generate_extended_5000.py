"""Generate a realistic, real-world 5,000-row employee dataset (.xlsx) matching the IBM HR schema."""

from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_XLSX = BASE_DIR / "data" / "extended_employees_5000.xlsx"

COLUMNS = [
    "Age",
    "Attrition",
    "BusinessTravel",
    "DailyRate",
    "Department",
    "DistanceFromHome",
    "Education",
    "EducationField",
    "EmployeeCount",
    "EmployeeNumber",
    "EnvironmentSatisfaction",
    "Gender",
    "HourlyRate",
    "JobInvolvement",
    "JobLevel",
    "JobRole",
    "JobSatisfaction",
    "MaritalStatus",
    "MonthlyIncome",
    "MonthlyRate",
    "NumCompaniesWorked",
    "Over18",
    "OverTime",
    "PercentSalaryHike",
    "PerformanceRating",
    "RelationshipSatisfaction",
    "StandardHours",
    "StockOptionLevel",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "WorkLifeBalance",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
]


def generate_5000_employees(seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 5000

    departments = rng.choice(
        ["Research & Development", "Sales", "Human Resources"],
        size=n,
        p=[0.64, 0.30, 0.06],
    )

    roles_by_dept = {
        "Research & Development": (
            [
                "Research Scientist",
                "Laboratory Technician",
                "Manufacturing Director",
                "Healthcare Representative",
                "Research Director",
                "Manager",
            ],
            [0.32, 0.28, 0.14, 0.13, 0.08, 0.05],
        ),
        "Sales": (
            ["Sales Executive", "Sales Representative", "Manager"],
            [0.70, 0.22, 0.08],
        ),
        "Human Resources": (
            ["Human Resources", "Manager"],
            [0.82, 0.18],
        ),
    }

    fields_by_dept = {
        "Research & Development": (
            ["Life Sciences", "Medical", "Technical Degree", "Other"],
            [0.45, 0.35, 0.12, 0.08],
        ),
        "Sales": (
            ["Marketing", "Life Sciences", "Medical", "Technical Degree", "Other"],
            [0.42, 0.26, 0.16, 0.09, 0.07],
        ),
        "Human Resources": (
            ["Human Resources", "Life Sciences", "Medical", "Technical Degree", "Other"],
            [0.48, 0.22, 0.15, 0.08, 0.07],
        ),
    }

    job_roles = np.empty(n, dtype=object)
    edu_fields = np.empty(n, dtype=object)
    for dept in ["Research & Development", "Sales", "Human Resources"]:
        mask = departments == dept
        cnt = int(mask.sum())
        r_choices, r_probs = roles_by_dept[dept]
        f_choices, f_probs = fields_by_dept[dept]
        job_roles[mask] = rng.choice(r_choices, size=cnt, p=r_probs)
        edu_fields[mask] = rng.choice(f_choices, size=cnt, p=f_probs)

    # Realistic age distribution (19 to 60)
    ages = np.clip(np.round(rng.normal(35.8, 8.8, size=n)), 19, 60).astype(int)

    # JobLevel aligned to JobRole and Age
    job_levels = np.ones(n, dtype=int)
    for i in range(n):
        role = job_roles[i]
        age = ages[i]
        if role in ("Manager", "Research Director"):
            base_lvl = rng.choice([3, 4, 5], p=[0.22, 0.45, 0.33])
        elif role in ("Manufacturing Director", "Healthcare Representative", "Sales Executive"):
            base_lvl = rng.choice([2, 3, 4], p=[0.55, 0.35, 0.10])
        elif role == "Sales Representative":
            base_lvl = rng.choice([1, 2], p=[0.85, 0.15])
        else:
            base_lvl = rng.choice([1, 2, 3], p=[0.66, 0.28, 0.06])
        if age < 25:
            base_lvl = min(base_lvl, 2)
        job_levels[i] = base_lvl

    education = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.11, 0.19, 0.39, 0.27, 0.04])

    # Experience & tenure consistent with Age
    max_work = np.maximum(0, ages - 18)
    total_working_years = np.array(
        [
            int(
                np.clip(
                    round(min(max_work[i], max(0, (job_levels[i] - 1) * 4 + rng.normal(4.5, 4.0)))),
                    0,
                    max_work[i],
                )
            )
            for i in range(n)
        ],
        dtype=int,
    )

    years_at_company = np.array(
        [
            int(
                np.clip(
                    round(total_working_years[i] * rng.beta(1.7, 2.2)),
                    0,
                    total_working_years[i],
                )
            )
            for i in range(n)
        ],
        dtype=int,
    )
    years_in_role = np.array(
        [int(round(years_at_company[i] * rng.uniform(0.35, 0.95))) if years_at_company[i] > 0 else 0 for i in range(n)],
        dtype=int,
    )
    years_with_mgr = np.array(
        [int(round(years_at_company[i] * rng.uniform(0.25, 0.95))) if years_at_company[i] > 0 else 0 for i in range(n)],
        dtype=int,
    )
    years_since_promo = np.array(
        [int(rng.integers(0, max(1, min(years_at_company[i] + 1, 16)))) if years_at_company[i] > 0 else 0 for i in range(n)],
        dtype=int,
    )

    # Compensation aligned to JobLevel, Education & Experience
    level_base_income = {1: 2750, 2: 5450, 3: 9400, 4: 14800, 5: 18600}
    monthly_income = np.array(
        [
            int(
                np.clip(
                    round(
                        level_base_income[job_levels[i]]
                        + education[i] * 180
                        + total_working_years[i] * 65
                        + rng.normal(0, 780)
                    ),
                    1050,
                    19995,
                )
            )
            for i in range(n)
        ],
        dtype=int,
    )

    daily_rate = rng.integers(102, 1499, size=n)
    hourly_rate = rng.integers(30, 101, size=n)
    monthly_rate = rng.integers(2094, 26999, size=n)

    business_travel = rng.choice(
        ["Travel_Rarely", "Travel_Frequently", "Non-Travel"],
        size=n,
        p=[0.69, 0.21, 0.10],
    )
    distance_from_home = np.clip(np.round(rng.gamma(shape=1.7, scale=5.6, size=n)) + 1, 1, 29).astype(int)
    gender = rng.choice(["Male", "Female"], size=n, p=[0.59, 0.41])
    marital_status = rng.choice(["Married", "Single", "Divorced"], size=n, p=[0.45, 0.33, 0.22])
    overtime = rng.choice(["No", "Yes"], size=n, p=[0.70, 0.30])

    env_sat = rng.choice([1, 2, 3, 4], size=n, p=[0.20, 0.20, 0.30, 0.30])
    job_sat = rng.choice([1, 2, 3, 4], size=n, p=[0.20, 0.20, 0.30, 0.30])
    rel_sat = rng.choice([1, 2, 3, 4], size=n, p=[0.19, 0.21, 0.31, 0.29])
    job_inv = rng.choice([1, 2, 3, 4], size=n, p=[0.07, 0.25, 0.58, 0.10])
    work_life = rng.choice([1, 2, 3, 4], size=n, p=[0.07, 0.24, 0.59, 0.10])

    perf_rating = rng.choice([3, 4], size=n, p=[0.84, 0.16])
    percent_hike = np.array(
        [
            int(rng.integers(20, 26)) if perf_rating[i] == 4 else int(rng.integers(11, 20))
            for i in range(n)
        ],
        dtype=int,
    )
    stock_option = np.where(
        marital_status == "Single",
        0,
        rng.choice([0, 1, 2, 3], size=n, p=[0.22, 0.45, 0.23, 0.10]),
    )
    num_companies = np.clip(
        np.round(rng.poisson(lam=np.where(ages > 35, 3.3, 1.8))), 0, 9
    ).astype(int)
    training_times = rng.choice([0, 1, 2, 3, 4, 5, 6], size=n, p=[0.04, 0.06, 0.37, 0.33, 0.09, 0.07, 0.04])

    # Realistic Attrition log-odds reflecting workplace policy, commute & salary vs peers
    level_medians = {lvl: np.median(monthly_income[job_levels == lvl]) for lvl in range(1, 6)}
    logit = np.full(n, -2.05, dtype=float)
    logit += np.where(overtime == "Yes", 1.35, -0.25)
    logit += np.where(distance_from_home >= 18, 0.72, np.where(distance_from_home >= 10, 0.30, -0.15))
    logit += np.where(years_at_company <= 1, 0.95, np.where(years_at_company == 2, 0.55, np.where(years_at_company >= 7, -0.55, 0.0)))
    logit += np.where(env_sat == 1, 0.85, np.where(env_sat == 2, 0.35, -0.20))
    logit += np.where(job_sat == 1, 0.80, np.where(job_sat == 2, 0.30, -0.20))
    logit += np.where(work_life == 1, 0.75, np.where(work_life == 2, 0.25, -0.10))
    logit += np.where(job_inv == 1, 0.55, 0.0)
    logit += np.where(business_travel == "Travel_Frequently", 0.58, np.where(business_travel == "Non-Travel", -0.35, 0.0))
    logit += np.where(stock_option == 0, 0.45, -0.25)
    logit += np.where(marital_status == "Single", 0.38, -0.12)
    logit += np.where(num_companies >= 5, 0.42, 0.0)
    logit += np.where(ages <= 26, 0.40, np.where(ages >= 48, -0.30, 0.0))
    logit += np.array(
        [-0.45 if monthly_income[i] >= 1.1 * level_medians[job_levels[i]] else (0.65 if monthly_income[i] < 0.85 * level_medians[job_levels[i]] else 0.0) for i in range(n)]
    )
    logit += rng.normal(0, 0.35, size=n)

    probs = 1.0 / (1.0 + np.exp(-logit))
    attrition = np.where(rng.random(n) < probs, "Yes", "No")

    df = pd.DataFrame(
        {
            "Age": ages,
            "Attrition": attrition,
            "BusinessTravel": business_travel,
            "DailyRate": daily_rate,
            "Department": departments,
            "DistanceFromHome": distance_from_home,
            "Education": education,
            "EducationField": edu_fields,
            "EmployeeCount": np.ones(n, dtype=int),
            "EmployeeNumber": np.arange(1, n + 1, dtype=int),
            "EnvironmentSatisfaction": env_sat,
            "Gender": gender,
            "HourlyRate": hourly_rate,
            "JobInvolvement": job_inv,
            "JobLevel": job_levels,
            "JobRole": job_roles,
            "JobSatisfaction": job_sat,
            "MaritalStatus": marital_status,
            "MonthlyIncome": monthly_income,
            "MonthlyRate": monthly_rate,
            "NumCompaniesWorked": num_companies,
            "Over18": np.full(n, "Y", dtype=object),
            "OverTime": overtime,
            "PercentSalaryHike": percent_hike,
            "PerformanceRating": perf_rating,
            "RelationshipSatisfaction": rel_sat,
            "StandardHours": np.full(n, 80, dtype=int),
            "StockOptionLevel": stock_option,
            "TotalWorkingYears": total_working_years,
            "TrainingTimesLastYear": training_times,
            "WorkLifeBalance": work_life,
            "YearsAtCompany": years_at_company,
            "YearsInCurrentRole": years_in_role,
            "YearsSinceLastPromotion": years_since_promo,
            "YearsWithCurrManager": years_with_mgr,
        }
    )[COLUMNS]

    OUT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(OUT_XLSX, index=False)
    yes_pct = (df["Attrition"] == "Yes").mean() * 100
    print(f"Generated {OUT_XLSX} with shape {df.shape} | Attrition Yes={int((df['Attrition']=='Yes').sum())} ({yes_pct:.2f}%)")
    return df


if __name__ == "__main__":
    generate_5000_employees()
