"""Build self-contained GitHub Pages static bundle in docs/."""

import json
import shutil
import sys
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.constants import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    MODELS_DIR,
    NUMERIC_FEATURES,
    ORDINAL_LABELS,
    SAMPLE_EXCEL_PATH,
)

DOCS_DIR = BASE_DIR / "docs"
STATIC_DIR = BASE_DIR / "static"


def build_pages_bundle() -> None:
    if DOCS_DIR.exists():
        shutil.rmtree(DOCS_DIR)
    (DOCS_DIR / "static_data").mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / "data").mkdir(parents=True, exist_ok=True)

    # 1. Copy CSS and JS assets directly
    for asset in ("styles.css", "app.js", "client_engine.js"):
        shutil.copy2(STATIC_DIR / asset, DOCS_DIR / asset)

    # 2. Rewrite paths in index.html for GitHub Pages relative serving
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    html = (
        html.replace('href="/static/styles.css"', 'href="styles.css"')
        .replace('src="/static/client_engine.js"', 'src="client_engine.js"')
        .replace('src="/static/app.js"', 'src="app.js"')
        .replace('href="/api/sample-excel"', 'href="data/sample_employees.xlsx"')
        .replace('href="/api/extended-5000-excel"', 'href="data/extended_employees_5000.xlsx"')
    )
    (DOCS_DIR / "index.html").write_text(html, encoding="utf-8")
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")

    # 3. Copy downloadable Excel datasets into docs/data/
    for fname in ("sample_employees.xlsx", "extended_employees_5000.xlsx"):
        src_path = DATA_PATH.parent / fname
        if src_path.exists():
            shutil.copy2(src_path, DOCS_DIR / "data" / fname)

    # 4. Export baseline JSON snapshot + LR parameters from baseline artifacts
    best_bundle = joblib.load(MODELS_DIR / "best_model.joblib")
    lr_pipeline = joblib.load(MODELS_DIR / "calibrated_lr.joblib")
    metrics_data = json.loads((MODELS_DIR / "all_models_metrics.json").read_text(encoding="utf-8"))
    benchmarks = json.loads((MODELS_DIR / "benchmarks.json").read_text(encoding="utf-8"))
    eda_summary = json.loads((MODELS_DIR / "eda_summary.json").read_text(encoding="utf-8"))
    df = pd.read_csv(DATA_PATH)

    pre = lr_pipeline.named_steps["preprocessor"]
    scaler = pre.named_transformers_["num"]
    ohe = pre.named_transformers_["cat"]
    lr_clf = lr_pipeline.named_steps["model"]

    cat_vocabs = {
        col: [str(v) for v in cats]
        for col, cats in zip(CATEGORICAL_FEATURES, ohe.categories_)
    }

    payload = {
        "overview": {
            "dataset_name": "Company Baseline Dataset (employee_attrition.csv)",
            "retrained": False,
            "best_model_name": best_bundle["model_name"],
            "data_info": eda_summary["data_info"],
            "eda": eda_summary["eda"],
            "models_report": metrics_data,
            "benchmarks": benchmarks,
            "ordinal_labels": ORDINAL_LABELS,
        },
        "rows": df.to_dict(orient="records"),
        "modelParams": {
            "encoder": {
                "numeric_features": list(NUMERIC_FEATURES),
                "categorical_features": list(CATEGORICAL_FEATURES),
                "num_means": [float(x) for x in scaler.mean_],
                "num_stds": [float(x) if x != 0 else 1.0 for x in scaler.scale_],
                "cat_vocabs": cat_vocabs,
            },
            "weights": [float(x) for x in lr_clf.coef_[0]],
            "intercept": float(lr_clf.intercept_[0]),
        },
    }

    out_json = DOCS_DIR / "static_data" / "baseline.json"
    out_json.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(
        f"Built GitHub Pages bundle at {DOCS_DIR} | baseline.json size="
        f"{out_json.stat().st_size / 1024:.1f} KB"
    )


if __name__ == "__main__":
    build_pages_bundle()
