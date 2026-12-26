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
)

DOCS_DIR = BASE_DIR / "docs"
STATIC_DIR = BASE_DIR / "static"


def _serialize_sklearn_tree(tree_) -> dict:
    """Compact array serialization of a fitted sklearn DecisionTree for JS inference."""
    vals = []
    for i in range(tree_.node_count):
        if tree_.children_left[i] == -1:
            row = tree_.value[i][0]
            total = float(row.sum())
            prob = float(row[1] / total) if len(row) > 1 and total > 0 else float(row[0])
            vals.append(round(prob, 4))
        else:
            vals.append(0.0)
    return {
        "f": [int(x) for x in tree_.feature],
        "t": [round(float(x), 5) for x in tree_.threshold],
        "l": [int(x) for x in tree_.children_left],
        "r": [int(x) for x in tree_.children_right],
        "v": vals,
    }


def _export_best_model(best_pipeline) -> dict | None:
    est = best_pipeline.named_steps["model"]
    if hasattr(est, "estimators_"):
        # ExtraTreesClassifier / RandomForestClassifier (export up to 48 trees to stay lightweight)
        trees = [_serialize_sklearn_tree(t.tree_) for t in est.estimators_[:48]]
        return {"kind": "forest", "trees": trees}
    if hasattr(est, "tree_"):
        return {"kind": "forest", "trees": [_serialize_sklearn_tree(est.tree_)]}
    if hasattr(est, "coef_"):
        kind = "logistic" if hasattr(est, "predict_proba") else "linear"
        return {
            "kind": kind,
            "weights": [round(float(x), 6) for x in est.coef_.ravel()],
            "intercept": round(float(est.intercept_.ravel()[0]), 6),
        }
    return None


def build_pages_bundle() -> None:
    if DOCS_DIR.exists():
        shutil.rmtree(DOCS_DIR)
    (DOCS_DIR / "static_data").mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / "data").mkdir(parents=True, exist_ok=True)

    # 1. Copy CSS and JS assets directly
    for asset in ("styles.css", "app.js", "client_engine.js", "ml_worker.js"):
        shutil.copy2(STATIC_DIR / asset, DOCS_DIR / asset)

    # 2. Rewrite paths in index.html for GitHub Pages relative serving
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    html = (
        html.replace('href="/static/styles.css"', 'href="styles.css"')
        .replace('href="static/styles.css"', 'href="styles.css"')
        .replace('src="/static/client_engine.js"', 'src="client_engine.js"')
        .replace('src="static/client_engine.js"', 'src="client_engine.js"')
        .replace('src="/static/app.js"', 'src="app.js"')
        .replace('src="static/app.js"', 'src="app.js"')
        .replace('href="/api/sample-excel"', 'href="data/sample_employees.xlsx"')
        .replace('href="api/sample-excel"', 'href="data/sample_employees.xlsx"')
    )
    (DOCS_DIR / "index.html").write_text(html, encoding="utf-8")
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")

    # 3. Copy bundled downloadable sample dataset into docs/data/
    sample_src = DATA_PATH.parent / "sample_employees.xlsx"
    if sample_src.exists():
        shutil.copy2(sample_src, DOCS_DIR / "data" / "sample_employees.xlsx")

    # 4. Export baseline JSON snapshot + serialized best model + balanced LR parameters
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

    best_exported = _export_best_model(best_bundle["pipeline"])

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
                "num_means": [round(float(x), 6) for x in scaler.mean_],
                "num_stds": [round(float(x), 6) if x != 0 else 1.0 for x in scaler.scale_],
                "cat_vocabs": cat_vocabs,
            },
            "weights": [round(float(x), 6) for x in lr_clf.coef_[0]],
            "intercept": round(float(lr_clf.intercept_[0]), 6),
            "bestModel": best_exported,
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
