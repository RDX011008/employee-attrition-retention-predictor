"""Generate a streamlined Google Colab notebook with pinned Gradio 6.34.0 and zero UI bloat."""

from pathlib import Path
import nbformat as nbf


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["colab"] = {"provenance": []}

    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# TalentGuard — Employee Attrition & Retention Intelligence (Gradio 6.34.0 + Python Engine)

In IT teams, early attrition (within years **1–2**) disrupts project delivery and increases replacement hiring costs. This notebook launches the single authoritative **TalentGuard** Python engine using **Gradio `6.34.0`** (`share=True`).

### Architecture Highlights
- **Single Calibrated Attrition Engine:** Fits **10 classification models** on binary `Attrition` (never mixing regression models into binary labels), tunes F1 decision thresholds via out-of-fold cross-validation on `X_train`, and wraps the champion in `CalibratedClassifierCV(method='sigmoid')`.
- **Salary Valuation Task:** Separates **3 regression models** (`Linear`, `Ridge`, `Random Forest`) onto continuous `MonthlyIncome` to benchmark fair compensation for skills, level, and experience.
- **Fairness & Validation:** Strict **Pandera** schema validation on every upload; excludes sensitive attributes (`Gender`, `MaritalStatus`) from training and predictions; excludes already-departed rows (`Attrition = Yes`) from active Top-10 intervention ranking using out-of-fold probabilities.
- **Session Isolation & Share Links:** Each browser connection receives its own isolated `gr.State` session so uploaded HR spreadsheets never leak across users. Public `gradio.live` share links remain active for **up to 1 week** (or until the Colab runtime disconnects).
- *Note:* The bundled `5,000`-row Excel sheet (`extended_employees_5000.xlsx`) and extended benchmarks use synthetic data modeled after the IBM HR dataset."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# ONE-CELL LAUNCHER: Install pinned Gradio 6.34.0 & deps, sync repo, and launch session-isolated UI
import inspect
import os
import subprocess
import sys
from pathlib import Path

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "gradio==6.34.0", "plotly>=5.24.0", "xgboost>=2.1.0",
    "openpyxl>=3.1.2", "pandas>=2.2.0", "numpy>=1.26.0",
    "scikit-learn>=1.5.0", "joblib>=1.4.0", "pandera>=0.20.0",
])

REPO_URL = "https://github.com/RDX011008/employee-attrition-retention-predictor.git"
COLAB_DIR = Path("/content/employee-attrition-retention-predictor")

cwd = Path.cwd().resolve()
if (cwd / "gradio_app.py").exists() and (cwd / "src" / "train_models.py").exists():
    PROJECT_ROOT = cwd
elif (cwd.parent / "gradio_app.py").exists() and (cwd.parent / "src" / "train_models.py").exists():
    PROJECT_ROOT = cwd.parent
else:
    if not COLAB_DIR.exists():
        print(f"Cloning TalentGuard into {COLAB_DIR}...")
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(COLAB_DIR)], check=True)
    else:
        print(f"Updating TalentGuard checkout in {COLAB_DIR}...")
        subprocess.run(["git", "-C", str(COLAB_DIR), "pull", "--ff-only"], check=False)
    PROJECT_ROOT = COLAB_DIR

os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

models_ready = all(
    (PROJECT_ROOT / "models" / fname).exists()
    for fname in ("best_model.joblib", "all_models_metrics.json", "benchmarks.json", "eda_summary.json")
)
if not models_ready:
    print("First-time setup: training calibrated baseline models...")
    from src.train_models import main as train_baseline_main
    train_baseline_main()

from gradio_app import build_gradio_app

if "_TG_GRADIO_DEMO" in globals() and _TG_GRADIO_DEMO is not None:
    try:
        _TG_GRADIO_DEMO.close()
    except Exception:
        pass

_TG_GRADIO_DEMO, launch_kwargs = build_gradio_app()
if "prevent_thread_lock" in inspect.signature(_TG_GRADIO_DEMO.launch).parameters:
    launch_kwargs["prevent_thread_lock"] = True

_TG_GRADIO_DEMO.queue().launch(share=True, debug=False, **launch_kwargs)
print("\\nGradio 6.34.0 UI launched cleanly (share link remains active up to 1 week while Colab is running).")"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 2. Optional Headless Verification: Schema Validation & Calibrated Benchmark Audit
Run this cell to inspect the baseline dataset (`employee_attrition.csv`) or `sample_employees.xlsx` programmatically through `src.validation` and `src.train_models`—displaying the **10-Classifier Attrition Scoreboard** (`ROC-AUC`, `PR-AUC`, `Brier Score`, `Tuned F1 @ Threshold`, `Precision@10`) and **3-Regressor Salary Valuation Scoreboard**."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Headless verification using the shared authoritative Python service
import pandas as pd
from IPython.display import display

from src.constants import DATA_PATH, SAMPLE_EXCEL_PATH
from src.service import load_baseline_state, process_uploaded_dataframe
from src.validation import validate_hr_dataframe

TARGET_FILE = SAMPLE_EXCEL_PATH  # Or swap to DATA_PATH for baseline evaluation
df_checked = validate_hr_dataframe(pd.read_excel(TARGET_FILE) if str(TARGET_FILE).endswith(".xlsx") else pd.read_csv(TARGET_FILE))
print(f"Pandera validated {len(df_checked):,} rows cleanly.")

baseline = load_baseline_state()
state, note = process_uploaded_dataframe(df_checked, Path(TARGET_FILE).name, baseline)
print(note)

cls_df = pd.DataFrame(state["models_report"]["models"])[
    ["model_name", "calibrated", "roc_auc", "pr_auc", "brier_score", "f1_score", "threshold", "precision_at_10", "accuracy", "precision", "recall", "specificity"]
]
print("\\n--- Attrition Classifiers (10 Models) ---")
display(cls_df)

reg_df = pd.DataFrame(state["models_report"]["regression_models"])[
    ["model_name", "target_task", "r2_score", "mae", "rmse", "mape_pct"]
]
print("\\n--- Salary Valuation Regressors (MonthlyIncome) ---")
display(reg_df)

top10_df = pd.DataFrame(state["top_10"])[
    ["rank", "employee_number", "department", "job_role", "monthly_income", "expected_income", "attrition_risk_pct", "retention_pct", "actual_attrition"]
]
print(f"\\n--- Top 10 Active Retained Staff at Risk (Excluded {state['excluded_attrited_count']} Attrition=Yes rows) ---")
display(top10_df)"""
        )
    )

    nb["cells"] = cells
    return nb


def main() -> None:
    out_path = (
        Path(__file__).resolve().parent.parent
        / "notebooks"
        / "Employee_Attrition_Classification_Regression.ipynb"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Generated Colab notebook at {out_path} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
