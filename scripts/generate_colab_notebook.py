"""Generate the upgraded Google Colab notebook for TalentGuard (Live Web App + Interactive ML Workbench)."""

from pathlib import Path
import nbformat as nbf


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["colab"] = {"provenance": []}

    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# TalentGuard — Employee Attrition & Workforce Retention (Gradio Web App + Colab Workbench)

In IT teams, losing talent within the first **1 to 2 years** stalls delivery and drives up replacement hiring costs. This notebook brings the complete **TalentGuard** dashboard straight into Google Colab using **Gradio** (smooth, responsive, zero iframe lag) across all 35 attributes:

1. **Workplace Policies, Environment & Commute Friction** (`DistanceFromHome`, `OverTime`, `EnvironmentSatisfaction`, `WorkLifeBalance`, `JobSatisfaction`)
2. **Pay Alignment Relative to Skills, Education & Peers** (`MonthlyIncome`, `JobLevel`, `Education`, `PercentSalaryHike`, `YearsAtCompany`)

### How to Run
- **Step 1 — Run Section 1 (`Gradio Launcher`):** Installs dependencies, syncs the latest repository, and starts the fast **Gradio Web Dashboard** (`share=True`) in non-blocking mode so Sections **2–6** stay unlocked below it.
- **Step 2 — Upload Your Spreadsheet in Section 1's Gradio UI:** All KPIs, Top 10 cards, Schema Health, Interactive EDA, 13 Models, and the Live Tab 2 Simulator update strictly to your uploaded file.
- **Step 3 — *(Optional)* Refresh Sections 2–6:** If you run Sections **2–6** below after uploading in Gradio, Section 2 automatically pulls **only your uploaded dataset & trained models from Gradio** (never falling back to the 1,470-row baseline)."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# ONE-CELL LAUNCHER: Install packages, sync TalentGuard repo & start Gradio UI with share=True
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "gradio>=5.0.0", "plotly>=5.24.0", "xgboost>=2.1.0",
    "openpyxl>=3.1.2", "pandas>=2.2.0", "numpy>=1.26.0",
    "scikit-learn>=1.5.0", "joblib>=1.4.0", "ipywidgets>=8.1.0",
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
    for fname in ("best_model.joblib", "calibrated_lr.joblib", "all_models_metrics.json", "benchmarks.json", "eda_summary.json")
)
if not models_ready:
    print("First-time setup: training baseline 13-model artifacts...")
    from src.train_models import main as train_baseline_main
    train_baseline_main()

import inspect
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
print("\\nGradio is running live! Upload your Excel/CSV file in Tab 1 above (or via the public gradio.live URL).")
print("After uploading in Gradio, run Sections 2–6 below (Runtime -> Run after) to view ONLY your uploaded dataset in the notebook cells.")"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 2. Dataset Loader, Gradio Upload Sync & Schema Health Check (1M+ Row Safe)
By default `DATASET_MODE = "auto"`, which **automatically uses whatever file you uploaded inside Section 1's Gradio UI** along with its freshly retrained 13 models, EDA, and Top 10 predictions.

Other optional modes:
- `"auto"` *(Default)* — Uses your active dataset & models uploaded in **Section 1 Gradio UI** (or falls back to baseline preview if nothing has been uploaded in Gradio yet)
- `"colab_upload"` — Upload directly from this cell using Google Colab's file picker
- `"sample_excel"` — Bundled labeled test sheet (`450` rows)
- `"extended_5000"` — Realistic `5,000`-row synthetic Excel sheet
- `"custom_path"` — Point `CUSTOM_FILE_PATH` directly to a large CSV (including **1,000,000+ row** Google Drive files)
- `"baseline"` — Force the original `1,470`-row company dataset"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Configure dataset source & sync with Section 1 Gradio upload
import html as _html
import json
import joblib
import numpy as np
import pandas as pd
from IPython.display import HTML, display

from src.constants import ALL_MODEL_FEATURES, DATA_PATH, ID_COL, MODELS_DIR, ORDINAL_LABELS, SAMPLE_EXCEL_PATH, TARGET_COL
from src.eda_utils import compute_data_info, compute_eda_payload
from src.reason_engine import analyze_reasons, prepare_feature_frame
from src.train_models import (
    align_model_dataframe,
    compute_benchmarks_and_defaults,
    normalize_attrition_series,
    train_and_evaluate_dataset,
)

DATASET_MODE = "auto"       # Recommended: "auto" syncs straight from Section 1 Gradio UI upload
CUSTOM_FILE_PATH = ""       # Used only when DATASET_MODE == "custom_path"

_base_best = joblib.load(MODELS_DIR / "best_model.joblib")
_base_lr = joblib.load(MODELS_DIR / "calibrated_lr.joblib")
_base_metrics = json.loads((MODELS_DIR / "all_models_metrics.json").read_text(encoding="utf-8"))
_base_bench = json.loads((MODELS_DIR / "benchmarks.json").read_text(encoding="utf-8"))
_base_eda_json = json.loads((MODELS_DIR / "eda_summary.json").read_text(encoding="utf-8"))

def score_df_chunked(df_src: pd.DataFrame, defaults: dict, best_pipe, lr_pipe) -> np.ndarray:
    \"\"\"Memory-safe chunked inference (tested up to 1,000,000+ rows).\"\"\"
    n = len(df_src)
    if n == 0:
        return np.empty(0, dtype=np.float32)
    out = np.empty(n, dtype=np.float32)
    batch = 50_000
    for start in range(0, n, batch):
        end = min(start + batch, n)
        chunk_aligned, _ = align_model_dataframe(df_src.iloc[start:end], defaults)
        X_chunk = chunk_aligned[ALL_MODEL_FEATURES]
        p_best = best_pipe.predict_proba(X_chunk)[:, 1]
        p_lr = lr_pipe.predict_proba(X_chunk)[:, 1]
        out[start:end] = np.clip(0.55 * p_best + 0.45 * p_lr, 0.01, 0.99)
    return out

_gradio_state = None
if DATASET_MODE == "auto":
    try:
        from gradio_app import get_latest_active_state
        _gradio_state = get_latest_active_state()
    except Exception:
        _gradio_state = None

if _gradio_state is not None:
    ACTIVE_DF = _gradio_state["active_df"]
    ACTIVE_DATASET_NAME = _gradio_state["dataset_name"]
    ACTIVE_RETRAINED = _gradio_state["retrained"]
    ACTIVE_MODEL_NAME = _gradio_state["best_model_name"]
    ACTIVE_BEST_PIPE = _gradio_state["best_pipeline"]
    ACTIVE_LR_PIPE = _gradio_state["lr_pipeline"]
    ACTIVE_METRICS = _gradio_state["metrics_data"]
    ACTIVE_BENCHMARKS = _gradio_state["benchmarks"]
    ACTIVE_INFO = _gradio_state["data_info"]
    ACTIVE_EDA = _gradio_state["eda"]
    ACTIVE_TOP_100 = list(_gradio_state.get("top_100", []))
    STATUS_MSG = f"Synced strictly from your Section 1 Gradio upload: '{ACTIVE_DATASET_NAME}'. Zero 1,470 baseline rows mixed."
    _BANNER_STYLE = "background:#ecfdf5;border:1px solid #a7f3d0;color:#065f46"
else:
    ACTIVE_TOP_100 = None
    if DATASET_MODE == "colab_upload":
        from google.colab import files  # type: ignore
        uploaded = files.upload()
        fname = next(iter(uploaded.keys()))
        df_loaded = pd.read_excel(fname) if fname.lower().endswith((".xlsx", ".xls")) else pd.read_csv(fname, low_memory=False)
        ACTIVE_DATASET_NAME = fname
    elif DATASET_MODE == "sample_excel":
        df_loaded = pd.read_excel(SAMPLE_EXCEL_PATH)
        ACTIVE_DATASET_NAME = "sample_employees.xlsx"
    elif DATASET_MODE == "extended_5000":
        ext_path = PROJECT_ROOT / "data" / "extended_employees_5000.xlsx"
        df_loaded = pd.read_excel(ext_path)
        ACTIVE_DATASET_NAME = "extended_employees_5000.xlsx"
    elif DATASET_MODE == "custom_path" and CUSTOM_FILE_PATH:
        p = Path(CUSTOM_FILE_PATH)
        df_loaded = pd.read_excel(p) if p.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(p, low_memory=False)
        ACTIVE_DATASET_NAME = p.name
    else:
        df_loaded = pd.read_csv(DATA_PATH)
        ACTIVE_DATASET_NAME = "Company Baseline Dataset (employee_attrition.csv)"

    df_loaded = df_loaded.copy()
    df_loaded.columns = [str(c).strip() for c in df_loaded.columns]

    has_valid_target = False
    if TARGET_COL in df_loaded.columns:
        norm_y = normalize_attrition_series(df_loaded[TARGET_COL])
        valid_mask = norm_y.isin(["Yes", "No"])
        if valid_mask.sum() >= 20:
            vc = norm_y[valid_mask].value_counts()
            has_valid_target = (len(vc) == 2 and vc.min() >= 2)

    if DATASET_MODE in ("baseline", "auto"):
        ACTIVE_DF = df_loaded
        ACTIVE_RETRAINED = False
        ACTIVE_MODEL_NAME = _base_best["model_name"]
        ACTIVE_BEST_PIPE = _base_best["pipeline"]
        ACTIVE_LR_PIPE = _base_lr
        ACTIVE_METRICS = _base_metrics
        ACTIVE_BENCHMARKS = _base_bench
        ACTIVE_INFO = _base_eda_json["data_info"]
        ACTIVE_EDA = _base_eda_json["eda"]
        if DATASET_MODE == "auto":
            STATUS_MSG = "Previewing baseline (1,470 rows) because no file has been uploaded in Section 1 Gradio UI yet. Upload your file above and re-run Sections 2–6!"
            _BANNER_STYLE = "background:#fefce8;border:1px solid #fde68a;color:#92400e"
        else:
            STATUS_MSG = f"Loaded pre-trained baseline ({ACTIVE_INFO['rows']:,} rows)."
            _BANNER_STYLE = "background:#eff6ff;border:1px solid #bfdbfe;color:#1e3a8a"
    elif has_valid_target:
        print(f"Labeled target detected in '{ACTIVE_DATASET_NAME}' — retraining all 13 models & recomputing EDA...")
        bundle = train_and_evaluate_dataset(df_loaded, fallback_defaults=_base_bench["defaults"])
        ACTIVE_DF = bundle["cleaned_df"]
        ACTIVE_RETRAINED = True
        ACTIVE_MODEL_NAME = bundle["best_model_name"]
        ACTIVE_BEST_PIPE = bundle["best_pipeline"]
        ACTIVE_LR_PIPE = bundle["lr_pipeline"]
        ACTIVE_METRICS = bundle["metrics_data"]
        ACTIVE_BENCHMARKS = bundle["benchmarks"]
        ACTIVE_INFO = bundle["data_info"]
        ACTIVE_EDA = bundle["eda"]
        STATUS_MSG = f"Retrained all 13 models live on '{ACTIVE_DATASET_NAME}'. Winning model: {ACTIVE_MODEL_NAME}."
        _BANNER_STYLE = "background:#ecfdf5;border:1px solid #a7f3d0;color:#065f46"
    else:
        print(f"Unlabeled sheet detected in '{ACTIVE_DATASET_NAME}' — running chunked scoring & predicted EDA...")
        ACTIVE_DF = df_loaded
        ACTIVE_RETRAINED = False
        ACTIVE_MODEL_NAME = _base_best["model_name"]
        ACTIVE_BEST_PIPE = _base_best["pipeline"]
        ACTIVE_LR_PIPE = _base_lr
        ACTIVE_METRICS = _base_metrics
        preview_probs = score_df_chunked(ACTIVE_DF, _base_bench["defaults"], ACTIVE_BEST_PIPE, ACTIVE_LR_PIPE)
        pred_vec = (preview_probs >= 0.50).astype(np.uint8)
        ACTIVE_INFO = compute_data_info(ACTIVE_DF)
        ACTIVE_EDA = compute_eda_payload(ACTIVE_DF, target_override=pred_vec)
        sample_slice = ACTIVE_DF if len(ACTIVE_DF) <= 100_000 else ACTIVE_DF.iloc[:: max(1, len(ACTIVE_DF) // 100_000)]
        ACTIVE_BENCHMARKS = compute_benchmarks_and_defaults(
            align_model_dataframe(sample_slice, _base_bench["defaults"])[0],
            _base_bench["defaults"],
        )
        STATUS_MSG = f"Scored '{ACTIVE_DATASET_NAME}' without Attrition labels using {ACTIVE_MODEL_NAME}; EDA reflects predicted >=50% risk."
        _BANNER_STYLE = "background:#eff6ff;border:1px solid #bfdbfe;color:#1e3a8a"

# Render KPI Banner & 4-Tile Schema Health Scorecard
total_cells = max(1, ACTIVE_INFO["rows"] * ACTIVE_INFO["columns"])
completeness = round(100 - (ACTIVE_INFO["missing_values"] / total_cells) * 100, 2)
dup_free_pct = round(100 - (ACTIVE_INFO["duplicate_rows"] / max(1, ACTIVE_INFO["rows"])) * 100, 2)
num_pct = round((ACTIVE_INFO["numeric_columns"] / max(1, ACTIVE_INFO["columns"])) * 100)
const_cnt = len(ACTIVE_INFO.get("constant_columns", []))

if ACTIVE_INFO["has_attrition_col"]:
    attr_rate = ACTIVE_INFO["attrition_rate_pct"]
    attr_sub = f"{ACTIVE_INFO['attrition_yes']:,} Left vs {ACTIVE_INFO['attrition_no']:,} Retained"
else:
    split = ACTIVE_EDA["database_overview"]["attrition_split"]
    yes_p = split.get("Attrited (Yes)", 0)
    no_p = split.get("Retained (No)", 0)
    attr_rate = round((yes_p / max(1, ACTIVE_INFO["rows"])) * 100, 2)
    attr_sub = f"{yes_p:,} High-Risk vs {no_p:,} Retained (Predicted)"

best_row = ACTIVE_METRICS["models"][0]
display(
    HTML(
        f'''
        <div style="font-family:Inter,Arial,sans-serif;margin:8px 0;color:#0f172a">
          <div style="{_BANNER_STYLE};padding:12px 16px;border-radius:10px;
                      font-size:14px;font-weight:500;margin-bottom:14px">
            <strong>Active Dataset:</strong> {_html.escape(ACTIVE_DATASET_NAME)} &mdash; {_html.escape(STATUS_MSG)}
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin-bottom:14px">
            <div style="background:#fff;color:#0f172a;border:1px solid #e2e8f0;border-radius:12px;padding:14px 16px">
              <div style="font-size:12px;font-weight:700;text-transform:uppercase;color:#334155">Rows &amp; Columns</div>
              <div style="font-size:22px;font-weight:800;color:#0f172a;margin-top:4px">{ACTIVE_INFO['rows']:,} Employees</div>
              <div style="font-size:13.5px;color:#1e293b;margin-top:3px">{ACTIVE_INFO['columns']} attributes ({num_pct}% numeric)</div>
            </div>
            <div style="background:#fff;color:#0f172a;border:1px solid #e2e8f0;border-radius:12px;padding:14px 16px">
              <div style="font-size:12px;font-weight:700;text-transform:uppercase;color:#334155">Attrition Rate</div>
              <div style="font-size:22px;font-weight:800;color:#dc2626;margin-top:4px">{attr_rate}%</div>
              <div style="font-size:13.5px;color:#1e293b;margin-top:3px">{attr_sub}</div>
            </div>
            <div style="background:#fff;color:#0f172a;border:1px solid #e2e8f0;border-radius:12px;padding:14px 16px">
              <div style="font-size:12px;font-weight:700;text-transform:uppercase;color:#334155">Schema Health</div>
              <div style="font-size:22px;font-weight:800;color:#059669;margin-top:4px">{completeness}% Clean</div>
              <div style="font-size:13.5px;color:#1e293b;margin-top:3px">{dup_free_pct}% unique rows &middot; {const_cnt} constant cols</div>
            </div>
            <div style="background:#fff;color:#0f172a;border:1px solid #e2e8f0;border-radius:12px;padding:14px 16px">
              <div style="font-size:12px;font-weight:700;text-transform:uppercase;color:#334155">Top Model (ROC-AUC)</div>
              <div style="font-size:19px;font-weight:800;color:#2563eb;margin-top:6px">{_html.escape(best_row['model'])}</div>
              <div style="font-size:13.5px;color:#1e293b;margin-top:3px">ROC-AUC {best_row['roc_auc']:.4f} &middot; F1 {best_row['f1_score']:.4f}</div>
            </div>
          </div>
        </div>
        '''
    )
)

schema_df = pd.DataFrame(ACTIVE_INFO["columns_info"]).rename(
    columns={"column": "Column", "dtype": "Type", "non_null": "Non-Null", "null_count": "Nulls", "unique": "Unique", "mean_or_mode": "Mean / Mode", "is_constant": "Constant"}
)
display(schema_df)
ACTIVE_DF.head(8)"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 3. Interactive Exploratory Data Analysis (Cursor Hover + Live Stories)
Hover your cursor across any bar, slice, or line below to inspect exact numbers, headcounts, and turnover ratios. Each visual also prints live findings computed straight from your active spreadsheet."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Part A: Visual Representation of the Database (Interactive Plotly 2x2 Grid + Auto Insights)
import html as _html
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from IPython.display import HTML, display

db = ACTIVE_EDA["database_overview"]
e8 = ACTIVE_EDA["essential_8"]

fig_db = make_subplots(
    rows=2,
    cols=2,
    specs=[[{"type": "domain"}, {"type": "xy"}], [{"type": "xy"}, {"type": "xy"}]],
    subplot_titles=(
        "Overall Workforce Attrition Split",
        "Department Headcount vs Attrition",
        "Job Role Retention vs Attrition",
        "Top Numerical Drivers Correlated with Attrition",
    ),
    vertical_spacing=0.22,
    horizontal_spacing=0.14,
)

# 1. Attrition Donut
split_labels = list(db["attrition_split"].keys())
split_vals = list(db["attrition_split"].values())
fig_db.add_trace(
    go.Pie(
        labels=split_labels,
        values=split_vals,
        hole=0.56,
        marker=dict(colors=["#059669", "#dc2626"]),
        hovertemplate="<b>%{label}</b><br>Employees: %{value:,} (%{percent})<extra></extra>",
        showlegend=False,
    ),
    row=1, col=1,
)

# 2. Department Stacked Bars
dept = db["department_breakdown"]
fig_db.add_trace(
    go.Bar(name="Retained", x=dept["labels"], y=dept["retained"], marker_color="#10b981",
           hovertemplate="<b>%{x}</b><br>Retained: %{y:,}<extra></extra>"),
    row=1, col=2,
)
fig_db.add_trace(
    go.Bar(name="Attrited", x=dept["labels"], y=dept["attrited"], marker_color="#ef4444",
           customdata=dept["attrition_rate"],
           hovertemplate="<b>%{x}</b><br>Attrited: %{y:,}<br>Rate: %{customdata:.2f}%<extra></extra>"),
    row=1, col=2,
)

# 3. JobRole Horizontal Stacked Bars
jr = db["jobrole_breakdown"]
fig_db.add_trace(
    go.Bar(name="Retained", y=jr["labels"], x=jr["retained"], orientation="h", marker_color="#2563eb",
           showlegend=False, hovertemplate="<b>%{y}</b><br>Retained: %{x:,}<extra></extra>"),
    row=2, col=1,
)
fig_db.add_trace(
    go.Bar(name="Attrited", y=jr["labels"], x=jr["attrited"], orientation="h", marker_color="#dc2626",
           showlegend=False, customdata=jr["attrition_rate"],
           hovertemplate="<b>%{y}</b><br>Attrited: %{x:,}<br>Attrition Rate: %{customdata:.2f}%<extra></extra>"),
    row=2, col=1,
)

# 4. Top Correlations
corrs = db["correlations_with_attrition"]
corr_colors = ["#2563eb" if v < 0 else "#dc2626" for v in corrs["values"]]
fig_db.add_trace(
    go.Bar(y=corrs["features"], x=corrs["values"], orientation="h", marker_color=corr_colors, showlegend=False,
           hovertemplate="<b>%{y}</b><br>Correlation with Attrition: %{x:+.4f}<extra></extra>"),
    row=2, col=2,
)

fig_db.update_layout(
    barmode="stack",
    height=780,
    template="plotly_white",
    font=dict(family="Inter, Arial, sans-serif", size=13),
    title=dict(text=f"Database Overview — {_html.escape(ACTIVE_DATASET_NAME)}", font=dict(size=18)),
    margin=dict(t=85, b=50, l=150, r=30),
    legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
)
fig_db.update_xaxes(title_text="Correlation Coefficient (r)", row=2, col=2)
fig_db.show()

# Compute Database Story Bullets
db_stories = []
if dept["labels"]:
    top_idx = max(range(len(dept["labels"])), key=lambda i: dept["attrition_rate"][i])
    low_idx = min(range(len(dept["labels"])), key=lambda i: dept["attrition_rate"][i])
    db_stories.append(
        f"<strong>Department Spotlight:</strong> {dept['labels'][top_idx]} shows the highest attrition at "
        f"<b>{dept['attrition_rate'][top_idx]}%</b> ({dept['attrited'][top_idx]:,} exits), vs "
        f"<b>{dept['attrition_rate'][low_idx]}%</b> in {dept['labels'][low_idx]}."
    )
if jr["labels"]:
    jr_top = max(range(len(jr["labels"])), key=lambda i: jr["attrition_rate"][i])
    db_stories.append(
        f"<strong>Highest-Risk Role:</strong> {jr['labels'][jr_top]} loses "
        f"<b>{jr['attrition_rate'][jr_top]}%</b> of employees ({jr['attrited'][jr_top]:,} exits)."
    )
if corrs["features"]:
    db_stories.append(
        f"<strong>Correlation Anchors:</strong> <b>{corrs['features'][0]}</b> ({corrs['values'][0]:+.3f}) most strongly "
        f"protects retention, whereas <b>{corrs['features'][-1]}</b> ({corrs['values'][-1]:+.3f}) pulls exit risk up."
    )

display(
    HTML(
        "<div style='font-family:Inter,Arial,sans-serif;background:#f8fafc;border:1px solid #e2e8f0;"
        "border-left:4px solid #2563eb;border-radius:10px;padding:14px 18px;font-size:14.5px;line-height:1.6'>"
        "<div style='font-weight:800;color:#0f172a;margin-bottom:6px'>Database Takeaways</div>"
        "<ul style='margin:0;padding-left:18px;color:#334155'>"
        + "".join(f"<li>{line}</li>" for line in db_stories)
        + "</ul></div>"
    )
)"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Part B: All 8 Essential Attributes (Interactive Plotly Grids + Auto Storytelling Summary)
e8 = ACTIVE_EDA["essential_8"]

def _extremes(stat_block: dict) -> tuple[str, float, str, float]:
    labels = stat_block.get("labels", [])
    rates = stat_block.get("attrition_rate", [])
    if not labels:
        return ("N/A", 0.0, "N/A", 0.0)
    hi = max(range(len(rates)), key=lambda i: rates[i])
    lo = min(range(len(rates)), key=lambda i: rates[i])
    return (labels[hi], rates[hi], labels[lo], rates[lo])

# Grid 1: Commute, Compensation, OverTime & Job Satisfaction
fig_e1 = make_subplots(
    rows=2, cols=2,
    subplot_titles=(
        "1. Avg Commute Distance by Job Role & Attrition",
        "2. Avg Monthly Income by Education & Attrition",
        "3. OverTime vs Attrition Rate (%)",
        "4. Job Satisfaction vs Attrition Rate (%)",
    ),
    vertical_spacing=0.24,
    horizontal_spacing=0.12,
)

d1 = e8["distance_by_role_attrition"]
fig_e1.add_trace(
    go.Bar(name="Retained (No)", x=d1["roles"], y=d1["no_avg_distance"], marker_color="#2563eb",
           hovertemplate="<b>%{x}</b><br>Stayers Avg Distance: %{y:.1f} km<extra></extra>"),
    row=1, col=1,
)
fig_e1.add_trace(
    go.Bar(name="Attrited (Yes)", x=d1["roles"], y=d1["yes_avg_distance"], marker_color="#dc2626",
           hovertemplate="<b>%{x}</b><br>Leavers Avg Distance: %{y:.1f} km<extra></extra>"),
    row=1, col=1,
)

d2 = e8["income_by_education_attrition"]
fig_e1.add_trace(
    go.Bar(name="Retained Income", x=d2["education_levels"], y=d2["no_avg_income"], marker_color="#059669",
           hovertemplate="<b>%{x}</b><br>Stayers Avg Pay: $%{y:,.0f}/mo<extra></extra>"),
    row=1, col=2,
)
fig_e1.add_trace(
    go.Bar(name="Attrited Income", x=d2["education_levels"], y=d2["yes_avg_income"], marker_color="#f97316",
           hovertemplate="<b>%{x}</b><br>Leavers Avg Pay: $%{y:,.0f}/mo<extra></extra>"),
    row=1, col=2,
)

d3 = e8["overtime"]
fig_e1.add_trace(
    go.Bar(x=d3["labels"], y=d3["attrition_rate"], marker_color=["#2563eb", "#dc2626"], showlegend=False,
           customdata=list(zip(d3["attrited"], d3["total"])),
           hovertemplate="<b>OverTime: %{x}</b><br>Attrition: %{y:.2f}% (%{customdata[0]:,} of %{customdata[1]:,})<extra></extra>"),
    row=2, col=1,
)

d4 = e8["job_satisfaction"]
fig_e1.add_trace(
    go.Bar(x=d4["labels"], y=d4["attrition_rate"], marker_color="#f59e0b", showlegend=False,
           customdata=list(zip(d4["attrited"], d4["total"])),
           hovertemplate="<b>%{x}</b><br>Attrition: %{y:.2f}% (%{customdata[0]:,} of %{customdata[1]:,})<extra></extra>"),
    row=2, col=2,
)

fig_e1.update_layout(
    barmode="group", height=780, template="plotly_white",
    font=dict(family="Inter, Arial, sans-serif", size=13),
    title=dict(text="Essential Attributes (1–4): Commute, Pay, Overtime & Job Satisfaction", font=dict(size=18)),
    margin=dict(t=85, b=95, l=60, r=30),
    legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
)
fig_e1.update_xaxes(tickangle=-25, row=1, col=1)
fig_e1.update_xaxes(tickangle=-15, row=1, col=2)
fig_e1.update_yaxes(title_text="Distance (km)", row=1, col=1)
fig_e1.update_yaxes(title_text="Monthly Pay ($)", row=1, col=2)
fig_e1.update_yaxes(title_text="Attrition Rate (%)", row=2, col=1)
fig_e1.update_yaxes(title_text="Attrition Rate (%)", row=2, col=2)
fig_e1.show()

# Grid 2: Environment, Work-Life Balance, Tenure Window & Age Groups
fig_e2 = make_subplots(
    rows=2, cols=2,
    subplot_titles=(
        "5. Environment Satisfaction vs Attrition Rate (%)",
        "6. Work-Life Balance vs Attrition Rate (%)",
        "7. Years At Company (1–2 Yr Critical Window)",
        "8. Age Groups vs Attrition Rate (%)",
    ),
    vertical_spacing=0.22,
    horizontal_spacing=0.12,
)

for trace_cfg, r, c in [
    ((e8["environment_satisfaction"], "#8b5cf6"), 1, 1),
    ((e8["work_life_balance"], "#06b6d4"), 1, 2),
    ((e8["years_at_company"], "#ef4444"), 2, 1),
    ((e8["age_distribution"], "#3b82f6"), 2, 2),
]:
    blk, color = trace_cfg
    fig_e2.add_trace(
        go.Bar(x=blk["labels"], y=blk["attrition_rate"], marker_color=color, showlegend=False,
               customdata=list(zip(blk["attrited"], blk["total"])),
               hovertemplate="<b>%{x}</b><br>Attrition: %{y:.2f}% (%{customdata[0]:,} of %{customdata[1]:,})<extra></extra>"),
        row=r, col=c,
    )
    fig_e2.update_yaxes(title_text="Attrition Rate (%)", row=r, col=c)

fig_e2.update_layout(
    height=740, template="plotly_white",
    font=dict(family="Inter, Arial, sans-serif", size=13),
    title=dict(text="Essential Attributes (5–8): Workplace Climate, Balance, Tenure & Age", font=dict(size=18)),
    margin=dict(t=85, b=60, l=60, r=30),
)
fig_e2.show()

# Dynamic 8-Point Storytelling Takeaways
insights = []
if d1["roles"]:
    insights.append(f"<li><b>Commute Pressure:</b> Highest average exit commute appears in <b>{d1['roles'][0]}</b> ({d1['yes_avg_distance'][0]} km vs {d1['no_avg_distance'][0]} km for stayers).</li>")
if d2["education_levels"]:
    gaps = [(d2["education_levels"][i], d2["no_avg_income"][i] - d2["yes_avg_income"][i]) for i in range(len(d2["education_levels"]))]
    top_gap = max(gaps, key=lambda t: t[1])
    if top_gap[1] > 0:
        insights.append(f"<li><b>Education Pay Gap:</b> Largest compensation shortfall sits in <b>{top_gap[0]}</b>, where leavers averaged <b>${top_gap[1]:,.0f}/mo less</b> than peers.</li>")
if d3["labels"]:
    ot_map = dict(zip(d3["labels"], d3["attrition_rate"]))
    y_rate, n_rate = ot_map.get("Yes", 0.0), ot_map.get("No", 0.0)
    mult = round(y_rate / n_rate, 1) if n_rate > 0 else 0.0
    insights.append(f"<li><b>OverTime Multiplier:</b> Employees working overtime turn over at <b>{y_rate}%</b> vs <b>{n_rate}%</b> without overtime ({mult}x rate).</li>")
js_hi, js_hr, js_lo, js_lr = _extremes(d4)
es_hi, es_hr, es_lo, es_lr = _extremes(e8["environment_satisfaction"])
wb_hi, wb_hr, wb_lo, wb_lr = _extremes(e8["work_life_balance"])
tn_hi, tn_hr, _, _ = _extremes(e8["years_at_company"])
ag_hi, ag_hr, ag_lo, ag_lr = _extremes(e8["age_distribution"])
insights.extend([
    f"<li><b>Job Satisfaction:</b> Peak exit risk at <b>{js_hi}</b> ({js_hr}% vs {js_lr}% in {js_lo}).</li>",
    f"<li><b>Workplace Climate:</b> Friction in <b>{es_hi}</b> raises exits to <b>{es_hr}%</b> vs {es_lr}% in {es_lo}.</li>",
    f"<li><b>Work-Life Balance:</b> <b>{wb_hi}</b> leads balance exits at <b>{wb_hr}%</b> vs {wb_lr}% in {wb_lo}.</li>",
    f"<li><b>Critical Tenure Window:</b> Highest turnover falls inside <b>{tn_hi}</b> ({tn_hr}% exit rate).</li>",
    f"<li><b>Age Risk Cohort:</b> Ages <b>{ag_hi}</b> exit fastest at <b>{ag_hr}%</b>, dropping to {ag_lr}% in {ag_lo}.</li>",
])

display(
    HTML(
        "<div style='font-family:Inter,Arial,sans-serif;background:#f8fafc;border:1px solid #e2e8f0;"
        "border-left:4px solid #059669;border-radius:10px;padding:16px 20px;font-size:14.5px;line-height:1.65'>"
        "<div style='font-weight:800;color:#0f172a;margin-bottom:6px'>8 Essential Attribute Insights (Generated Live from Active Data)</div>"
        f"<ol style='margin:0;padding-left:20px;color:#334155'>{''.join(insights)}</ol></div>"
    )
)"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 4. All 13 Classification & Regression Models — Champion Arena & Scorecard
Evaluated side-by-side on the exact same stratified 80/20 split with **Accuracy, Precision, Recall, Specificity, F1 Score, ROC-AUC, R², MAE, and RMSE** in one unified view."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Render Champion Arena cards, Interactive ROC + Metrics Plots & Unified 13-Model Table
import html as _html
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from IPython.display import HTML, display

models_list = ACTIVE_METRICS["models"]
winner_auc = max(models_list, key=lambda m: m["roc_auc"])
winner_f1 = max(models_list, key=lambda m: m["f1_score"])
reg_models = [m for m in models_list if m["type"] == "Regression"]
winner_reg = max(reg_models, key=lambda m: m["r2_score"]) if reg_models else models_list[0]

display(
    HTML(
        f'''
        <div style="font-family:Inter,Arial,sans-serif;display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin:8px 0 16px">
          <div style="background:linear-gradient(135deg,#eff6ff,#ffffff);border:1px solid #bfdbfe;border-radius:12px;padding:16px">
            <div style="font-size:12px;font-weight:700;text-transform:uppercase;color:#1d4ed8">Top ROC-AUC Champion</div>
            <div style="font-size:18px;font-weight:800;color:#0f172a;margin-top:4px">{_html.escape(winner_auc['model'])}</div>
            <div style="font-size:14px;color:#475569;margin-top:4px">ROC-AUC <b>{winner_auc['roc_auc']:.4f}</b> &middot; Acc {winner_auc['accuracy']:.4f}</div>
          </div>
          <div style="background:linear-gradient(135deg,#ecfdf5,#ffffff);border:1px solid #a7f3d0;border-radius:12px;padding:16px">
            <div style="font-size:12px;font-weight:700;text-transform:uppercase;color:#047857">Best Precision / Recall Balance</div>
            <div style="font-size:18px;font-weight:800;color:#0f172a;margin-top:4px">{_html.escape(winner_f1['model'])}</div>
            <div style="font-size:14px;color:#475569;margin-top:4px">F1 Score <b>{winner_f1['f1_score']:.4f}</b> &middot; Recall {winner_f1['recall']:.4f}</div>
          </div>
          <div style="background:linear-gradient(135deg,#fefce8,#ffffff);border:1px solid #fde68a;border-radius:12px;padding:16px">
            <div style="font-size:12px;font-weight:700;text-transform:uppercase;color:#b45309">Best Regression Model</div>
            <div style="font-size:18px;font-weight:800;color:#0f172a;margin-top:4px">{_html.escape(winner_reg['model'])}</div>
            <div style="font-size:14px;color:#475569;margin-top:4px">R&sup2; <b>{winner_reg['r2_score']:.4f}</b> &middot; RMSE {winner_reg['rmse']:.4f}</div>
          </div>
        </div>
        '''
    )
)

fig_m = make_subplots(
    rows=1, cols=2,
    subplot_titles=("ROC Curves (Top 6 Models)", "13-Model Benchmark Comparison"),
    horizontal_spacing=0.12,
)

for m in models_list[:6]:
    roc = m.get("roc_curve", {"fpr": [0, 1], "tpr": [0, 1]})
    fig_m.add_trace(
        go.Scatter(
            x=roc["fpr"], y=roc["tpr"], mode="lines",
            name=f"{m['model']} ({m['roc_auc']:.3f})",
            hovertemplate=f"<b>{m['model']}</b><br>FPR: %{{x:.2f}} | TPR: %{{y:.2f}}<extra></extra>",
        ),
        row=1, col=1,
    )
fig_m.add_trace(
    go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline", line=dict(dash="dash", color="#94a3b8")),
    row=1, col=1,
)

short_names = [m["model"].replace(" Classifier", "").replace(" Regressor", " Reg") for m in models_list]
fig_m.add_trace(
    go.Bar(name="ROC-AUC", x=short_names, y=[m["roc_auc"] for m in models_list], marker_color="#2563eb", showlegend=False,
           hovertemplate="<b>%{x}</b><br>ROC-AUC: %{y:.4f}<extra></extra>"),
    row=1, col=2,
)
fig_m.add_trace(
    go.Bar(name="F1 Score", x=short_names, y=[m["f1_score"] for m in models_list], marker_color="#059669", showlegend=False,
           hovertemplate="<b>%{x}</b><br>F1 Score: %{y:.4f}<extra></extra>"),
    row=1, col=2,
)
fig_m.add_trace(
    go.Bar(name="Accuracy", x=short_names, y=[m["accuracy"] for m in models_list], marker_color="#94a3b8", showlegend=False,
           hovertemplate="<b>%{x}</b><br>Accuracy: %{y:.4f}<extra></extra>"),
    row=1, col=2,
)

fig_m.update_layout(
    barmode="group", height=480, template="plotly_white",
    font=dict(family="Inter, Arial, sans-serif", size=12.5),
    margin=dict(t=60, b=110, l=55, r=25),
    legend=dict(font=dict(size=11)),
)
fig_m.update_xaxes(title_text="False Positive Rate", row=1, col=1)
fig_m.update_yaxes(title_text="True Positive Rate", row=1, col=1)
fig_m.update_xaxes(tickangle=-35, row=1, col=2)
fig_m.update_yaxes(title_text="Score (0–1)", range=[0, 1.05], row=1, col=2)
fig_m.show()

model_rows_html = []
for idx, m in enumerate(models_list):
    is_top = idx == 0
    row_bg = "#eff6ff" if is_top else "#ffffff"
    type_pill = (
        "<span style='background:#dbeafe;color:#1e40af;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:700'>Classification</span>"
        if m["type"] == "Classification"
        else "<span style='background:#fef3c7;color:#b45309;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:700'>Regression</span>"
    )
    crown = " <span style='background:#2563eb;color:#fff;padding:2px 7px;border-radius:999px;font-size:11px;font-weight:700'>WINNER</span>" if is_top else ""
    model_rows_html.append(
        f'''
        <tr style="background:{row_bg};border-bottom:1px solid #e2e8f0;color:#0f172a">
          <td style="padding:10px;font-weight:800;color:#0f172a">#{idx + 1}</td>
          <td style="padding:10px;color:#0f172a"><b style="color:#0f172a">{_html.escape(m['model'])}</b>{crown}</td>
          <td style="padding:10px;color:#0f172a">{type_pill}</td>
          <td style="padding:10px;color:#0f172a">{m['accuracy']:.4f}</td>
          <td style="padding:10px;color:#0f172a">{m['precision']:.4f}</td>
          <td style="padding:10px;color:#0f172a">{m['recall']:.4f}</td>
          <td style="padding:10px;color:#0f172a">{m['specificity']:.4f}</td>
          <td style="padding:10px;font-weight:700;color:#059669">{m['f1_score']:.4f}</td>
          <td style="padding:10px;font-weight:800;color:#2563eb">{m['roc_auc']:.4f}</td>
          <td style="padding:10px;color:#0f172a">{m['r2_score']:.4f}</td>
          <td style="padding:10px;color:#0f172a">{m['mae']:.4f}</td>
          <td style="padding:10px;color:#0f172a">{m['rmse']:.4f}</td>
        </tr>
        '''
    )

display(
    HTML(
        f'''
        <div style="font-family:Inter,Arial,sans-serif;background:#fff;color:#0f172a;border:1px solid #e2e8f0;border-radius:14px;overflow-x:auto;margin-top:8px">
          <table style="width:100%;border-collapse:collapse;font-size:14px;text-align:left;color:#0f172a">
            <thead>
              <tr style="background:#f8fafc;border-bottom:1px solid #e2e8f0;font-size:13px;color:#1e293b">
                <th style="padding:10px;color:#1e293b">Rank</th>
                <th style="padding:10px;color:#1e293b">Model</th>
                <th style="padding:10px;color:#1e293b">Category</th>
                <th style="padding:10px;color:#1e293b">Accuracy</th>
                <th style="padding:10px;color:#1e293b">Precision</th>
                <th style="padding:10px;color:#1e293b">Recall</th>
                <th style="padding:10px;color:#1e293b">Specificity</th>
                <th style="padding:10px;color:#1e293b">F1 Score</th>
                <th style="padding:10px;color:#1e293b">ROC-AUC</th>
                <th style="padding:10px;color:#1e293b">R&sup2; Score</th>
                <th style="padding:10px;color:#1e293b">MAE</th>
                <th style="padding:10px;color:#1e293b">RMSE</th>
              </tr>
            </thead>
            <tbody>{''.join(model_rows_html)}</tbody>
          </table>
        </div>
        '''
    )
)"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 5. Top 10 Employees at Highest Flight Risk (Podium + Risk Meter Table)
Scores every employee across the active spreadsheet (`50,000`-row memory-safe batches up to **1M+ rows**), extracts the **Top 10**, and attaches plain-English retention drivers."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Compute full dataset attrition risk & render Top 3 Podium + Top 10 Risk Meter Table
import html as _html
import numpy as np
from IPython.display import HTML, display

if isinstance(ACTIVE_TOP_100, list) and len(ACTIVE_TOP_100) > 0:
    print(f"Using scored Top 10 from active dataset '{ACTIVE_DATASET_NAME}' ({len(ACTIVE_DF):,} employees).")
else:
    ACTIVE_PROBS = score_df_chunked(ACTIVE_DF, ACTIVE_BENCHMARKS["defaults"], ACTIVE_BEST_PIPE, ACTIVE_LR_PIPE)
    top_indices = np.argsort(-ACTIVE_PROBS)[:100]

    ACTIVE_TOP_100 = []
    defaults = ACTIVE_BENCHMARKS["defaults"]
    for rank_idx, orig_idx in enumerate(top_indices, start=1):
        rec = ACTIVE_DF.iloc[int(orig_idx)].to_dict()
        prob_f = float(ACTIVE_PROBS[int(orig_idx)])
        analysis = analyze_reasons(rec, ACTIVE_BENCHMARKS, prob_f)
        raw_id = rec.get(ID_COL, int(orig_idx) + 1)
        try:
            emp_id = int(float(raw_id))
        except (TypeError, ValueError):
            emp_id = str(raw_id)

        attrs = {
            feat: (defaults[feat] if (rec.get(feat) is None or pd.isna(rec.get(feat))) else rec.get(feat))
            for feat in ALL_MODEL_FEATURES
        }
        ACTIVE_TOP_100.append({
            "rank": rank_idx,
            "employee_number": emp_id,
            "department": str(rec.get("Department", defaults["Department"])),
            "job_role": str(rec.get("JobRole", defaults["JobRole"])),
            "monthly_income": float(rec.get("MonthlyIncome", defaults["MonthlyIncome"])),
            "distance_from_home": float(rec.get("DistanceFromHome", defaults["DistanceFromHome"])),
            "over_time": str(rec.get("OverTime", defaults["OverTime"])),
            "years_at_company": float(rec.get("YearsAtCompany", defaults["YearsAtCompany"])),
            "attrition_risk_pct": analysis["attrition_risk_pct"],
            "retention_pct": analysis["retention_pct"],
            "risk_tier": analysis["risk_tier"],
            "top_reasons": [r["title"] for r in analysis["risk_reasons"][:3]],
            "attributes": attrs,
            "analysis": analysis,
        })

top_10 = ACTIVE_TOP_100[:10]
podium_cards = []
for i, emp in enumerate(top_10[:3]):
    tag = "URGENT PRIORITY" if i == 0 else "HIGH FLIGHT RISK"
    chips = "".join(
        f"<span style='background:#f1f5f9;border:1px solid #e2e8f0;color:#334155;font-size:12.5px;"
        f"padding:3px 9px;border-radius:999px'>{_html.escape(r)}</span>"
        for r in (emp["top_reasons"] or ["Multiple Drivers"])
    )
    podium_cards.append(
        f'''
        <div style="background:#fff;color:#0f172a;border:1px solid #e2e8f0;border-top:4px solid #dc2626;border-radius:14px;padding:16px">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px">
            <div>
              <span style="font-size:11.5px;font-weight:700;background:#fee2e2;color:#b91c1c;padding:3px 9px;border-radius:999px">
                #{emp['rank']} {tag}
              </span>
              <div style="font-size:16px;font-weight:800;color:#0f172a;margin-top:8px">
                Emp #{emp['employee_number']} &middot; {_html.escape(emp['job_role'])}
              </div>
              <div style="font-size:14px;color:#334155">{_html.escape(emp['department'])}</div>
            </div>
            <div style="text-align:right">
              <div style="font-size:22px;font-weight:800;color:#dc2626">{emp['attrition_risk_pct']}%</div>
              <div style="font-size:12px;color:#334155">Leave Risk</div>
            </div>
          </div>
          <div style="height:7px;background:#f1f5f9;border-radius:999px;margin:10px 0;overflow:hidden">
            <div style="height:100%;width:{emp['attrition_risk_pct']}%;background:linear-gradient(90deg,#f59e0b,#dc2626)"></div>
          </div>
          <div style="font-size:13.5px;color:#1e293b;margin-bottom:8px">
            <b style="color:#0f172a">${emp['monthly_income']:,.0f}/mo</b> &middot; {emp['distance_from_home']:.0f} km &middot;
            OT: {_html.escape(emp['over_time'])} &middot; {emp['years_at_company']:.0f} yrs
          </div>
          <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px">{chips}</div>
          <div style="font-size:13px;font-weight:700;color:#059669">Retention Odds: {emp['retention_pct']}%</div>
        </div>
        '''
    )

rows_html = []
for emp in top_10:
    badge_bg, badge_fg = (
        ("#fee2e2", "#b91c1c") if emp["risk_tier"] == "High Risk" else ("#fef3c7", "#b45309")
    )
    chips = "".join(
        f"<span style='background:#f8fafc;border:1px solid #cbd5e1;color:#334155;font-size:12.5px;"
        f"padding:2px 8px;border-radius:999px;display:inline-block;margin:2px'>{_html.escape(r)}</span>"
        for r in (emp["top_reasons"] or ["Low Risk Margin"])
    )
    rows_html.append(
        f'''
        <tr style="border-bottom:1px solid #e2e8f0;color:#0f172a">
          <td style="padding:10px;font-weight:800;color:#0f172a">#{emp['rank']}</td>
          <td style="padding:10px;color:#0f172a"><b style="color:#0f172a">Emp #{emp['employee_number']}</b><br>
              <span style="font-size:13.5px;color:#334155">{_html.escape(emp['job_role'])} ({_html.escape(emp['department'])})</span></td>
          <td style="padding:10px;color:#0f172a"><b style="color:#0f172a">${emp['monthly_income']:,.0f}/mo</b><br>
              <span style="font-size:13.5px;color:#334155">{emp['distance_from_home']:.0f} km travel</span></td>
          <td style="padding:10px;color:#0f172a"><span style="font-size:12.5px;font-weight:700;background:#f1f5f9;color:#0f172a;padding:2px 8px;border-radius:999px">OT: {_html.escape(emp['over_time'])}</span><br>
              <span style="font-size:13.5px;color:#334155">{emp['years_at_company']:.0f} yrs tenure</span></td>
          <td style="padding:10px;min-width:150px">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
              <b style="color:#dc2626">{emp['attrition_risk_pct']}%</b>
              <span style="font-size:12px;font-weight:700;background:{badge_bg};color:{badge_fg};padding:2px 8px;border-radius:999px">{emp['risk_tier']}</span>
            </div>
            <div style="height:6px;background:#f1f5f9;border-radius:999px;overflow:hidden">
              <div style="height:100%;width:{emp['attrition_risk_pct']}%;background:linear-gradient(90deg,#f59e0b,#dc2626)"></div>
            </div>
          </td>
          <td style="padding:10px;font-weight:800;color:#059669">{emp['retention_pct']}%</td>
          <td style="padding:10px">{chips}</td>
        </tr>
        '''
    )

display(
    HTML(
        f'''
        <div style="font-family:Inter,Arial,sans-serif;color:#0f172a">
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:14px;margin-bottom:18px">
            {''.join(podium_cards)}
          </div>
          <div style="background:#fff;color:#0f172a;border:1px solid #e2e8f0;border-radius:14px;overflow-x:auto">
            <table style="width:100%;border-collapse:collapse;font-size:14.5px;text-align:left;color:#0f172a">
              <thead>
                <tr style="background:#f8fafc;border-bottom:1px solid #e2e8f0;font-size:13px;color:#1e293b">
                  <th style="padding:10px;color:#1e293b">Rank</th>
                  <th style="padding:10px;color:#1e293b">Employee</th>
                  <th style="padding:10px;color:#1e293b">Pay &amp; Commute</th>
                  <th style="padding:10px;color:#1e293b">OT &amp; Tenure</th>
                  <th style="padding:10px;color:#1e293b">Leave Risk Meter</th>
                  <th style="padding:10px;color:#1e293b">Retention %</th>
                  <th style="padding:10px;color:#1e293b">Possible Reasons</th>
                </tr>
              </thead>
              <tbody>{''.join(rows_html)}</tbody>
            </table>
          </div>
        </div>
        '''
    )
)"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 6. Real-Time Employee Retention Simulator (`Tab 2` Live in Colab)
Load any **Top 10** employee or choose a quick preset archetype, then move sliders or dropdowns below. Every change immediately updates the **Retention Forecast Gauge**, **Peer Salary Benchmark**, **Possible Reasons**, and **HR Action Plan**."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Live Tab 2 Interactive Employee Profile Simulator inside Google Colab (Instant SVG Gauge — Zero Lag!)
import html as _html
import math as _math
import ipywidgets as widgets
from IPython.display import display

cat_opts = ACTIVE_BENCHMARKS["categorical_options"]
num_ranges = ACTIVE_BENCHMARKS.get("numeric_ranges", {})
defaults = dict(ACTIVE_BENCHMARKS["defaults"])

def _choices(col: str, fallback: list[str]) -> list[str]:
    vals = list(cat_opts.get(col, [])) or list(fallback)
    d = str(defaults.get(col, vals[0]))
    if d not in vals:
        vals.append(d)
    return vals

emp_options = [("— Custom / Reset Medians —", -1)] + [
    (f"#{e['rank']} | Emp {e['employee_number']} — {e['job_role']} (Risk {e['attrition_risk_pct']}%)", idx)
    for idx, e in enumerate(ACTIVE_TOP_100[:15])
]

_lbl_style = {"description_width": "140px"}
_ctl_layout = widgets.Layout(width="450px")

w_emp_pick = widgets.Dropdown(
    options=emp_options,
    value=0 if ACTIVE_TOP_100 else -1,
    description="Quick-Load Row:",
    style=_lbl_style,
    layout=widgets.Layout(width="470px"),
)
btn_risk = widgets.Button(description="High-Risk", button_style="danger", layout=widgets.Layout(width="108px"))
btn_senior = widgets.Button(description="Stable Senior", button_style="success", layout=widgets.Layout(width="118px"))
btn_underpaid = widgets.Button(description="Underpaid+OT", button_style="warning", layout=widgets.Layout(width="118px"))
btn_reset = widgets.Button(description="Reset", layout=widgets.Layout(width="85px"))

w_dept = widgets.Dropdown(options=_choices("Department", ["Research & Development", "Sales", "Human Resources"]), value=str(defaults.get("Department", "Research & Development")), description="Department:", style=_lbl_style, layout=_ctl_layout)
w_role = widgets.Dropdown(options=_choices("JobRole", ["Sales Executive", "Research Scientist", "Laboratory Technician"]), value=str(defaults.get("JobRole", "Sales Executive")), description="Job Role:", style=_lbl_style, layout=_ctl_layout)
w_ot = widgets.ToggleButtons(options=_choices("OverTime", ["No", "Yes"]), value=str(defaults.get("OverTime", "No")), description="OverTime:", style=_lbl_style)
w_travel = widgets.Dropdown(options=_choices("BusinessTravel", ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]), value=str(defaults.get("BusinessTravel", "Travel_Rarely")), description="Business Travel:", style=_lbl_style, layout=_ctl_layout)

def _clamp_int(val, lo: int, hi: int, fallback: int) -> int:
    try:
        return max(lo, min(hi, int(round(float(val)))))
    except (TypeError, ValueError):
        return fallback

_inc_max = max(20000, int(num_ranges.get("MonthlyIncome", {}).get("max", 20000)))
_dist_max = max(35, int(num_ranges.get("DistanceFromHome", {}).get("max", 35)))

w_income = widgets.IntSlider(value=_clamp_int(defaults.get("MonthlyIncome"), 500, _inc_max, 5000), min=500, max=_inc_max, step=100, description="Monthly Pay $:", continuous_update=False, style=_lbl_style, layout=_ctl_layout)
w_dist = widgets.IntSlider(value=_clamp_int(defaults.get("DistanceFromHome"), 1, _dist_max, 7), min=1, max=_dist_max, step=1, description="Commute (km):", continuous_update=False, style=_lbl_style, layout=_ctl_layout)
w_level = widgets.IntSlider(value=_clamp_int(defaults.get("JobLevel"), 1, 5, 2), min=1, max=5, step=1, description="Job Level:", continuous_update=False, style=_lbl_style, layout=_ctl_layout)
w_edu = widgets.Dropdown(options=[(f"{k} - {v}", k) for k, v in ORDINAL_LABELS["Education"].items()], value=_clamp_int(defaults.get("Education"), 1, 5, 3), description="Education:", style=_lbl_style, layout=_ctl_layout)
w_hike = widgets.IntSlider(value=_clamp_int(defaults.get("PercentSalaryHike"), 10, 30, 14), min=10, max=30, step=1, description="Salary Hike %:", continuous_update=False, style=_lbl_style, layout=_ctl_layout)
w_stock = widgets.IntSlider(value=_clamp_int(defaults.get("StockOptionLevel"), 0, 3, 1), min=0, max=3, step=1, description="Stock Options:", continuous_update=False, style=_lbl_style, layout=_ctl_layout)

w_jobsat = widgets.Dropdown(options=[(f"{k} - {v}", k) for k, v in ORDINAL_LABELS["JobSatisfaction"].items()], value=_clamp_int(defaults.get("JobSatisfaction"), 1, 4, 3), description="Job Satisfaction:", style=_lbl_style, layout=_ctl_layout)
w_envsat = widgets.Dropdown(options=[(f"{k} - {v}", k) for k, v in ORDINAL_LABELS["EnvironmentSatisfaction"].items()], value=_clamp_int(defaults.get("EnvironmentSatisfaction"), 1, 4, 3), description="Env Satisfaction:", style=_lbl_style, layout=_ctl_layout)
w_wlb = widgets.Dropdown(options=[(f"{k} - {v}", k) for k, v in ORDINAL_LABELS["WorkLifeBalance"].items()], value=_clamp_int(defaults.get("WorkLifeBalance"), 1, 4, 3), description="Work-Life Balance:", style=_lbl_style, layout=_ctl_layout)
w_jobinv = widgets.Dropdown(options=[(f"{k} - {v}", k) for k, v in ORDINAL_LABELS["JobInvolvement"].items()], value=_clamp_int(defaults.get("JobInvolvement"), 1, 4, 3), description="Job Involvement:", style=_lbl_style, layout=_ctl_layout)

w_tenure = widgets.IntSlider(value=_clamp_int(defaults.get("YearsAtCompany"), 0, 40, 5), min=0, max=40, step=1, description="Yrs At Company:", continuous_update=False, style=_lbl_style, layout=_ctl_layout)
w_promo = widgets.IntSlider(value=_clamp_int(defaults.get("YearsSinceLastPromotion"), 0, 20, 1), min=0, max=20, step=1, description="Yrs Last Promo:", continuous_update=False, style=_lbl_style, layout=_ctl_layout)
w_age = widgets.IntSlider(value=_clamp_int(defaults.get("Age"), 18, 65, 34), min=18, max=65, step=1, description="Age (Years):", continuous_update=False, style=_lbl_style, layout=_ctl_layout)

out_forecast = widgets.HTML(value="<div>Loading live forecast...</div>", layout=widgets.Layout(width="540px"))
_SILENT = [False]

def _collect_profile() -> dict:
    prof = dict(defaults)
    prof.update({
        "Department": w_dept.value,
        "JobRole": w_role.value,
        "OverTime": w_ot.value,
        "BusinessTravel": w_travel.value,
        "MonthlyIncome": int(w_income.value),
        "DistanceFromHome": int(w_dist.value),
        "JobLevel": int(w_level.value),
        "Education": int(w_edu.value),
        "PercentSalaryHike": int(w_hike.value),
        "StockOptionLevel": int(w_stock.value),
        "JobSatisfaction": int(w_jobsat.value),
        "EnvironmentSatisfaction": int(w_envsat.value),
        "WorkLifeBalance": int(w_wlb.value),
        "JobInvolvement": int(w_jobinv.value),
        "YearsAtCompany": int(w_tenure.value),
        "YearsSinceLastPromotion": int(w_promo.value),
        "Age": int(w_age.value),
    })
    return prof

def _apply_profile(src: dict) -> None:
    _SILENT[0] = True
    try:
        for dd, key in [(w_dept, "Department"), (w_role, "JobRole"), (w_ot, "OverTime"), (w_travel, "BusinessTravel")]:
            val = str(src.get(key, defaults.get(key, dd.options[0])))
            if val not in dd.options:
                dd.options = tuple(list(dd.options) + [val])
            dd.value = val
        w_income.value = _clamp_int(src.get("MonthlyIncome"), 500, _inc_max, int(defaults.get("MonthlyIncome", 5000)))
        w_dist.value = _clamp_int(src.get("DistanceFromHome"), 1, _dist_max, int(defaults.get("DistanceFromHome", 7)))
        w_level.value = _clamp_int(src.get("JobLevel"), 1, 5, int(defaults.get("JobLevel", 2)))
        w_edu.value = _clamp_int(src.get("Education"), 1, 5, int(defaults.get("Education", 3)))
        w_hike.value = _clamp_int(src.get("PercentSalaryHike"), 10, 30, int(defaults.get("PercentSalaryHike", 14)))
        w_stock.value = _clamp_int(src.get("StockOptionLevel"), 0, 3, int(defaults.get("StockOptionLevel", 1)))
        w_jobsat.value = _clamp_int(src.get("JobSatisfaction"), 1, 4, int(defaults.get("JobSatisfaction", 3)))
        w_envsat.value = _clamp_int(src.get("EnvironmentSatisfaction"), 1, 4, int(defaults.get("EnvironmentSatisfaction", 3)))
        w_wlb.value = _clamp_int(src.get("WorkLifeBalance"), 1, 4, int(defaults.get("WorkLifeBalance", 3)))
        w_jobinv.value = _clamp_int(src.get("JobInvolvement"), 1, 4, int(defaults.get("JobInvolvement", 3)))
        w_tenure.value = _clamp_int(src.get("YearsAtCompany"), 0, 40, int(defaults.get("YearsAtCompany", 5)))
        w_promo.value = _clamp_int(src.get("YearsSinceLastPromotion"), 0, 20, int(defaults.get("YearsSinceLastPromotion", 1)))
        w_age.value = _clamp_int(src.get("Age"), 18, 65, int(defaults.get("Age", 34)))
    finally:
        _SILENT[0] = False
    _refresh_simulator()

def predict_employee(profile_dict: dict) -> dict:
    \"\"\"Reusable live prediction helper returning retention %, risk %, peer gap, and reasons.\"\"\"
    frame = prepare_feature_frame([profile_dict], defaults)
    p = float(np.clip(0.55 * ACTIVE_BEST_PIPE.predict_proba(frame)[:, 1][0] + 0.45 * ACTIVE_LR_PIPE.predict_proba(frame)[:, 1][0], 0.01, 0.99))
    res = analyze_reasons(profile_dict, ACTIVE_BENCHMARKS, p)
    res["model_used"] = ACTIVE_MODEL_NAME
    return res

def _svg_gauge(ret_pct: float, risk_pct: float, model_name: str, ds_name: str) -> str:
    clamped = max(0.0, min(100.0, float(ret_pct)))
    theta = _math.pi * (1.0 - clamped / 100.0)
    cx, cy, r = 140.0, 134.0, 98.0
    ex, ey = cx + r * _math.cos(theta), cy - r * _math.sin(theta)
    nx, ny = cx + 74.0 * _math.cos(theta), cy - 74.0 * _math.sin(theta)
    bar_color = "#dc2626" if risk_pct >= 55 else "#f59e0b" if risk_pct >= 30 else "#059669"
    p45_x, p45_y = cx + r * _math.cos(_math.pi * 0.55), cy - r * _math.sin(_math.pi * 0.55)
    p70_x, p70_y = cx + r * _math.cos(_math.pi * 0.30), cy - r * _math.sin(_math.pi * 0.30)
    return (
        f"<div style='text-align:center;margin-bottom:10px'>"
        f"<div style='font-size:13px;font-weight:700;color:#334155'>Trained on: <span style='color:#0f172a'>{_html.escape(ds_name)}</span></div>"
        f"<div style='font-size:13px;font-weight:700;color:#1d4ed8;margin-bottom:4px'>Active Model: {_html.escape(model_name)}</div>"
        f"<svg viewBox='0 0 280 156' style='width:100%;max-width:270px;height:auto;display:block;margin:0 auto'>"
        f"<path d='M 42 134 A 98 98 0 0 1 {p45_x:.1f} {p45_y:.1f}' fill='none' stroke='#fecaca' stroke-width='18'/>"
        f"<path d='M {p45_x:.1f} {p45_y:.1f} A 98 98 0 0 1 {p70_x:.1f} {p70_y:.1f}' fill='none' stroke='#fde68a' stroke-width='18'/>"
        f"<path d='M {p70_x:.1f} {p70_y:.1f} A 98 98 0 0 1 238 134' fill='none' stroke='#bbf7d0' stroke-width='18'/>"
        f"<path d='M 42 134 A 98 98 0 0 1 {ex:.1f} {ey:.1f}' fill='none' stroke='{bar_color}' stroke-width='10' stroke-linecap='round'/>"
        f"<line x1='140' y1='134' x2='{nx:.1f}' y2='{ny:.1f}' stroke='#0f172a' stroke-width='3.5' stroke-linecap='round'/>"
        f"<circle cx='140' cy='134' r='6' fill='#0f172a'/>"
        f"<text x='20' y='139' font-size='11.5' font-weight='700' fill='#334155'>0%</text>"
        f"<text x='131' y='20' font-size='11.5' font-weight='700' fill='#334155'>50%</text>"
        f"<text x='244' y='139' font-size='11.5' font-weight='700' fill='#334155'>100%</text>"
        f"</svg></div>"
    )

def _refresh_simulator(_change=None) -> None:
    if _SILENT[0]:
        return
    prof = _collect_profile()
    res = predict_employee(prof)
    ret_pct = res["retention_pct"]
    risk_pct = res["attrition_risk_pct"]
    tier = res["risk_tier"]
    gauge_svg = _svg_gauge(ret_pct, risk_pct, ACTIVE_MODEL_NAME, ACTIVE_DATASET_NAME)

    input_income = float(prof.get("MonthlyIncome", defaults.get("MonthlyIncome", 0)))
    peer_med = float(res.get("peer_median_income", 0))
    peer_gap_pct = float(res.get("income_vs_peer_pct", 0))
    diff_sign = "+" if peer_gap_pct >= 0 else ""
    drivers_html = "".join(
        f"<div style='padding:8px 12px;border-left:3px solid #dc2626;background:#fef2f2;color:#1e293b;border-radius:6px;margin-bottom:6px;font-size:13.5px'>"
        f"<b style='color:#991b1b'>{_html.escape(r['title'])}</b> ({_html.escape(r['severity'])}): {_html.escape(r['detail'])}</div>"
        for r in res["risk_reasons"]
    ) or "<div style='padding:8px 12px;background:#ecfdf5;border-radius:6px;font-size:13.5px;color:#047857'>No major risk red flags triggered.</div>"

    prot_html = "".join(
        f"<div style='padding:8px 12px;border-left:3px solid #059669;background:#ecfdf5;color:#1e293b;border-radius:6px;margin-bottom:6px;font-size:13.5px'>"
        f"<b style='color:#065f46'>{_html.escape(r['title'])}</b>: {_html.escape(r['detail'])}</div>"
        for r in res["protective_factors"]
    )
    actions_html = "".join(f"<li style='color:#1e293b;margin-bottom:4px'>{_html.escape(a)}</li>" for a in res["recommended_actions"])

    out_forecast.value = f'''
    <div style="font-family:Inter,Arial,sans-serif;background:#ffffff;color:#0f172a;border:1px solid #e2e8f0;border-radius:14px;padding:16px">
      {gauge_svg}
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:0 0 12px">
        <div style="background:#ecfdf5;color:#065f46;border-radius:10px;padding:12px;text-align:center">
          <div style="font-size:12.5px;color:#047857;font-weight:700">Retention Likelihood</div>
          <div style="font-size:26px;font-weight:800;color:#059669">{ret_pct}%</div>
        </div>
        <div style="background:#fef2f2;color:#991b1b;border-radius:10px;padding:12px;text-align:center">
          <div style="font-size:12.5px;color:#b91c1c;font-weight:700">Attrition Risk ({_html.escape(tier)})</div>
          <div style="font-size:26px;font-weight:800;color:#dc2626">{risk_pct}%</div>
        </div>
      </div>
      <div style="background:#f8fafc;color:#1e293b;border:1px solid #e2e8f0;border-radius:10px;padding:10px 14px;font-size:13.5px;margin-bottom:12px">
        <b style="color:#0f172a">Salary vs Peer Median:</b> ${input_income:,.0f}/mo vs ${peer_med:,.0f}/mo
        (<b style="color:#0f172a">{diff_sign}{peer_gap_pct}%</b> vs same level/role peers)
      </div>
      <div style="font-weight:800;font-size:14px;color:#0f172a;margin:8px 0 6px">Possible Reasons (Risk Drivers)</div>
      {drivers_html}
      <div style="font-weight:800;font-size:14px;color:#0f172a;margin:10px 0 6px">Protective Factors</div>
      {prot_html}
      <div style="font-weight:800;font-size:14px;color:#0f172a;margin:10px 0 4px">Suggested Next Steps</div>
      <ul style="margin:0;padding-left:18px;font-size:13.5px;color:#1e293b">{actions_html}</ul>
    </div>
    '''

def _on_emp_select(change) -> None:
    idx = change["new"]
    if idx is not None and 0 <= idx < len(ACTIVE_TOP_100):
        _apply_profile(ACTIVE_TOP_100[idx]["attributes"])
    elif idx == -1:
        _apply_profile(defaults)

w_emp_pick.observe(_on_emp_select, names="value")
btn_risk.on_click(lambda _: _apply_profile({
    **defaults, "MonthlyIncome": 2300, "JobLevel": 1, "DistanceFromHome": 24, "OverTime": "Yes",
    "EnvironmentSatisfaction": 1, "JobSatisfaction": 1, "WorkLifeBalance": 1, "YearsAtCompany": 1, "Age": 24
}))
btn_senior.on_click(lambda _: _apply_profile({
    **defaults, "MonthlyIncome": 12500, "JobLevel": 4, "DistanceFromHome": 3, "OverTime": "No",
    "EnvironmentSatisfaction": 4, "JobSatisfaction": 4, "WorkLifeBalance": 3, "YearsAtCompany": 10, "StockOptionLevel": 2, "Age": 41
}))
btn_underpaid.on_click(lambda _: _apply_profile({
    **defaults, "MonthlyIncome": 2600, "JobLevel": 2, "OverTime": "Yes", "YearsSinceLastPromotion": 6,
    "PercentSalaryHike": 11, "JobSatisfaction": 2
}))
btn_reset.on_click(lambda _: _apply_profile(defaults))

for ctl in (w_dept, w_role, w_ot, w_travel, w_income, w_dist, w_level, w_edu, w_hike, w_stock, w_jobsat, w_envsat, w_wlb, w_jobinv, w_tenure, w_promo, w_age):
    ctl.observe(_refresh_simulator, names="value")

controls_box = widgets.VBox([
    widgets.HBox([w_emp_pick]),
    widgets.HBox([btn_risk, btn_senior, btn_underpaid, btn_reset], layout=widgets.Layout(gap="6px", margin="4px 0 8px")),
    widgets.HTML("<hr style='margin:6px 0'><b style='font-size:14px'>Role, Commute &amp; Workload</b>"),
    w_dept, w_role, w_ot, w_travel, w_dist, w_tenure, w_promo,
    widgets.HTML("<hr style='margin:8px 0'><b style='font-size:14px'>Compensation, Education &amp; Ratings</b>"),
    w_income, w_level, w_edu, w_hike, w_stock, w_jobsat, w_envsat, w_wlb, w_jobinv, w_age,
], layout=widgets.Layout(width="500px", padding="12px", border="1px solid #cbd5e1"))

if ACTIVE_TOP_100:
    _apply_profile(ACTIVE_TOP_100[0]["attributes"])
else:
    _refresh_simulator()

display(widgets.HBox([controls_box, out_forecast], layout=widgets.Layout(align_items="flex-start", gap="18px")))"""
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
