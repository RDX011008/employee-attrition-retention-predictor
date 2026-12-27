"""Build self-contained GitHub Pages static bundle in docs/."""

import json
import math
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.constants import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    INCOME_NUMERIC_FEATURES,
    MODELS_DIR,
    NUMERIC_FEATURES,
    ORDINAL_LABELS,
    SENSITIVE_EXCLUDED_COLS,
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
            if len(row) > 1 and total > 0:
                vals.append(round(float(row[1] / total), 5))
            else:
                vals.append(round(float(row[0]), 5))
        else:
            vals.append(0.0)
    return {
        "f": [int(x) for x in tree_.feature],
        "t": [round(float(x), 5) for x in tree_.threshold],
        "l": [int(x) for x in tree_.children_left],
        "r": [int(x) for x in tree_.children_right],
        "v": vals,
    }


def _export_single_estimator(est) -> dict | None:
    """Serialize any fitted sklearn base classifier/regressor into compact JSON."""
    cls_name = type(est).__name__
    if cls_name == "GradientBoostingClassifier" and hasattr(est, "estimators_"):
        prior = float(est.init_.class_prior_[1])
        prior = min(max(prior, 1e-6), 1.0 - 1e-6)
        base_score = round(math.log(prior / (1.0 - prior)), 6)
        trees = [_serialize_sklearn_tree(t[0].tree_) for t in est.estimators_]
        return {
            "kind": "gbdt_raw",
            "usesDecision": True,
            "baseScore": base_score,
            "learningRate": round(float(est.learning_rate), 6),
            "trees": trees,
        }
    if hasattr(est, "estimators_"):
        is_reg = cls_name.endswith("Regressor")
        trees = [_serialize_sklearn_tree(t.tree_) for t in est.estimators_[:36]]
        return {"kind": "forest", "usesDecision": False, "isReg": is_reg, "trees": trees}
    if hasattr(est, "tree_"):
        return {"kind": "forest", "usesDecision": False, "trees": [_serialize_sklearn_tree(est.tree_)]}
    if hasattr(est, "coef_"):
        is_clf = hasattr(est, "predict_proba")
        return {
            "kind": "logistic_raw" if is_clf else "linear",
            "usesDecision": is_clf,
            "weights": [round(float(x), 6) for x in np.asarray(est.coef_).ravel()],
            "intercept": round(float(np.asarray(est.intercept_).ravel()[0]), 6),
        }
    return None


def _extract_preprocessor_params(pre, num_cols: list[str], cat_cols: list[str]) -> dict:
    scaler = pre.named_transformers_["num"]
    ohe = pre.named_transformers_["cat"]
    cat_vocabs = {col: [str(v) for v in cats] for col, cats in zip(cat_cols, ohe.categories_)}
    return {
        "numeric_features": list(num_cols),
        "categorical_features": list(cat_cols),
        "num_means": [round(float(x), 6) for x in scaler.mean_],
        "num_stds": [round(float(x), 6) if x != 0 else 1.0 for x in scaler.scale_],
        "cat_vocabs": cat_vocabs,
    }


def _export_calibrated_model(pipeline_or_cal) -> tuple[dict, dict | None]:
    """Export encoder params plus CalibratedClassifierCV folds or single Pipeline."""
    if hasattr(pipeline_or_cal, "calibrated_classifiers_"):
        folds = []
        base_encoder = None
        for cc in pipeline_or_cal.calibrated_classifiers_:
            sub_pipe = cc.estimator
            pre = sub_pipe.named_steps["preprocessor"]
            enc = _extract_preprocessor_params(pre, list(NUMERIC_FEATURES), list(CATEGORICAL_FEATURES))
            if base_encoder is None:
                base_encoder = enc
            est = sub_pipe.named_steps["model"]
            sig = cc.calibrators[0]
            exported_est = _export_single_estimator(est)
            folds.append(
                {
                    "num_means": enc["num_means"],
                    "num_stds": enc["num_stds"],
                    "cat_vocabs": enc["cat_vocabs"],
                    "a": round(float(sig.a_), 6),
                    "b": round(float(sig.b_), 6),
                    "estimator": exported_est,
                }
            )
        return base_encoder, {"kind": "calibrated_cv", "folds": folds}

    pre = pipeline_or_cal.named_steps["preprocessor"]
    enc = _extract_preprocessor_params(pre, list(NUMERIC_FEATURES), list(CATEGORICAL_FEATURES))
    return enc, _export_single_estimator(pipeline_or_cal.named_steps["model"])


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

    # 4. Export baseline JSON snapshot + serialized CalibratedClassifierCV folds + income regressor
    best_bundle = joblib.load(MODELS_DIR / "best_model.joblib")
    metrics_data = json.loads((MODELS_DIR / "all_models_metrics.json").read_text(encoding="utf-8"))
    benchmarks = json.loads((MODELS_DIR / "benchmarks.json").read_text(encoding="utf-8"))
    eda_summary = json.loads((MODELS_DIR / "eda_summary.json").read_text(encoding="utf-8"))
    df = pd.read_csv(DATA_PATH)
    # Strip excluded sensitive attributes cleanly from static JSON payload
    export_df = df.drop(columns=[c for c in SENSITIVE_EXCLUDED_COLS if c in df.columns], errors="ignore")

    encoder, best_exported = _export_calibrated_model(best_bundle["pipeline"])
    inc_pipe = best_bundle.get("income_pipeline")
    income_model_exported = None
    if inc_pipe is not None:
        inc_enc = _extract_preprocessor_params(
            inc_pipe.named_steps["preprocessor"],
            list(INCOME_NUMERIC_FEATURES),
            list(CATEGORICAL_FEATURES),
        )
        income_model_exported = {
            "encoder": inc_enc,
            "model": _export_single_estimator(inc_pipe.named_steps["model"]),
        }

    payload = {
        "overview": {
            "dataset_name": "Company Baseline Dataset (employee_attrition.csv)",
            "retrained": False,
            "engine_label": "Client-Side JS Engine (Fast Browser Approximation)",
            "calibrated": True,
            "sensitive_excluded": list(SENSITIVE_EXCLUDED_COLS),
            "best_model_name": best_bundle["model_name"],
            "decision_threshold": float(best_bundle.get("decision_threshold", 0.30)),
            "best_income_model_name": best_bundle.get("income_model_name", "Random Forest Regressor"),
            "data_info": eda_summary["data_info"],
            "eda": eda_summary["eda"],
            "models_report": metrics_data,
            "benchmarks": benchmarks,
            "ordinal_labels": ORDINAL_LABELS,
        },
        "rows": export_df.to_dict(orient="records"),
        "modelParams": {
            "encoder": encoder,
            "decisionThreshold": float(best_bundle.get("decision_threshold", 0.30)),
            "bestModel": best_exported,
            "incomeModel": income_model_exported,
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
