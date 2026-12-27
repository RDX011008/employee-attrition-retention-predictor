"""Integration tests for FastAPI routes, CORS allowlist, error handling, and Gradio session isolation."""

from __future__ import annotations

from fastapi.testclient import TestClient

import gradio_app
from app import app
from tests.conftest import df_to_xlsx_bytes, make_valid_hr_df


def test_cors_blocks_arbitrary_origin_and_allows_github_pages() -> None:
    client = TestClient(app)
    evil_resp = client.get("/api/overview", headers={"Origin": "https://evil-site.example"})
    assert evil_resp.status_code == 200
    assert "access-control-allow-origin" not in {k.lower(): v for k, v in evil_resp.headers.items()}

    ok_resp = client.get("/api/overview", headers={"Origin": "https://rdx011008.github.io"})
    assert ok_resp.status_code == 200
    headers_lower = {k.lower(): v for k, v in ok_resp.headers.items()}
    assert headers_lower.get("access-control-allow-origin") == "https://rdx011008.github.io"


def test_upload_validation_errors_return_http_400() -> None:
    client = TestClient(app)

    # Empty .xlsx upload
    empty_bytes = df_to_xlsx_bytes(make_valid_hr_df(n_rows=15).iloc[0:0])
    r_empty = client.post(
        "/api/upload-excel",
        files={"file": ("empty.xlsx", empty_bytes, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert r_empty.status_code == 400
    assert "empty" in r_empty.json()["detail"].lower()

    # Fewer than 10 rows
    tiny_bytes = df_to_xlsx_bytes(make_valid_hr_df(n_rows=15).head(5))
    r_tiny = client.post(
        "/api/upload-excel",
        files={"file": ("tiny.xlsx", tiny_bytes, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert r_tiny.status_code == 400
    assert "10" in r_tiny.json()["detail"]

    # Negative salary
    bad_sal = make_valid_hr_df(n_rows=20)
    bad_sal.loc[0, "MonthlyIncome"] = -999
    r_sal = client.post(
        "/api/upload-excel",
        files={"file": ("neg_sal.xlsx", df_to_xlsx_bytes(bad_sal), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert r_sal.status_code == 400
    assert "MonthlyIncome" in r_sal.json()["detail"]

    # Text in Age
    bad_age = make_valid_hr_df(n_rows=20)
    bad_age["Age"] = bad_age["Age"].astype(object)
    bad_age.loc[1, "Age"] = "unknown"
    r_age = client.post(
        "/api/upload-excel",
        files={"file": ("bad_age.xlsx", df_to_xlsx_bytes(bad_age), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert r_age.status_code == 400
    assert "Age" in r_age.json()["detail"]


def test_api_upload_predict_and_dataframe_lifecycle() -> None:
    client = TestClient(app)
    valid_bytes = df_to_xlsx_bytes(make_valid_hr_df(n_rows=55, seed=29))
    resp = client.post(
        "/api/upload-excel",
        files={"file": ("custom_team.xlsx", valid_bytes, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["retrained"] is True
    assert payload["excluded_attrited_count"] > 0
    assert len(payload["models_report"]["models"]) == 10
    assert len(payload["models_report"]["regression_models"]) == 3
    assert all(e["actual_attrition"] != "Yes" for e in payload["top_10"])

    # Pagination endpoint aligns with UI JS caller
    df_resp = client.get("/api/dataframe?page=1&page_size=10&search=&attrition=All")
    assert df_resp.status_code == 200
    df_json = df_resp.json()
    assert len(df_json["rows"]) == 10
    assert df_json["page"] == 1
    assert df_json["total"] == 55

    # Live predict endpoint ignores sensitive attributes
    pred_a = client.post(
        "/api/predict",
        json={"attributes": {"Age": 28, "MonthlyIncome": 2800, "OverTime": "Yes", "Gender": "Female", "MaritalStatus": "Single"}},
    )
    pred_b = client.post(
        "/api/predict",
        json={"attributes": {"Age": 28, "MonthlyIncome": 2800, "OverTime": "Yes", "Gender": "Male", "MaritalStatus": "Married"}},
    )
    assert pred_a.status_code == 200
    assert pred_a.json()["attrition_risk_pct"] == pred_b.json()["attrition_risk_pct"]
    assert pred_a.json()["calibrated"] is True

    # Restore server baseline after mutation test
    reset_resp = client.post("/api/reset-baseline")
    assert reset_resp.status_code == 200
    assert "employee_attrition.csv" in reset_resp.json()["dataset_name"]


def test_gradio_sessions_are_strictly_isolated() -> None:
    assert not hasattr(gradio_app, "_LAST_ACTIVE_STATE")
    assert not hasattr(gradio_app, "get_latest_active_state")

    sid_user_a, state_a = gradio_app.get_or_create_session(None)
    sid_user_b, state_b = gradio_app.get_or_create_session(None)
    assert sid_user_a != sid_user_b

    # Simulate User A uploading private corporate sheet
    private_state = {**state_a, "dataset_name": "secret_acme_payroll.xlsx", "retrained": True}
    gradio_app.set_session_state(sid_user_a, private_state)

    # User B and any newly arriving User C must see ONLY baseline, never User A's upload
    _, fetched_b = gradio_app.get_or_create_session(sid_user_b)
    sid_user_c, fetched_c = gradio_app.get_or_create_session(None)
    assert sid_user_c != sid_user_a
    assert fetched_b["dataset_name"] != "secret_acme_payroll.xlsx"
    assert fetched_c["dataset_name"] != "secret_acme_payroll.xlsx"
    assert "employee_attrition.csv" in fetched_b["dataset_name"]
    assert "employee_attrition.csv" in fetched_c["dataset_name"]
