"""Interactive Plotly EDA charts and calibrated model comparison builders for Gradio."""

from __future__ import annotations

import html as _html
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def build_eda_figures_and_stories(
    state: dict[str, Any],
) -> tuple[go.Figure, str, go.Figure, str, go.Figure, str]:
    """Build Database Overview + Essential 8 Part A & B Plotly grids with data-driven stories."""
    eda = state["eda_summary"]["eda"]
    db = eda["database_overview"]
    e8 = eda["essential_8"]

    # 1. Database Overview 2x2 Figure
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
        row=1,
        col=1,
    )

    dept = db["department_breakdown"]
    fig_db.add_trace(
        go.Bar(
            name="Retained",
            x=dept["labels"],
            y=dept["retained"],
            marker_color="#10b981",
            hovertemplate="<b>%{x}</b><br>Retained: %{y:,}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig_db.add_trace(
        go.Bar(
            name="Attrited",
            x=dept["labels"],
            y=dept["attrited"],
            marker_color="#ef4444",
            customdata=dept["attrition_rate"],
            hovertemplate="<b>%{x}</b><br>Attrited: %{y:,}<br>Rate: %{customdata:.2f}%<extra></extra>",
        ),
        row=1,
        col=2,
    )

    jr = db["jobrole_breakdown"]
    fig_db.add_trace(
        go.Bar(
            name="Retained",
            y=jr["labels"],
            x=jr["retained"],
            orientation="h",
            marker_color="#2563eb",
            showlegend=False,
            hovertemplate="<b>%{y}</b><br>Retained: %{x:,}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig_db.add_trace(
        go.Bar(
            name="Attrited",
            y=jr["labels"],
            x=jr["attrited"],
            orientation="h",
            marker_color="#dc2626",
            showlegend=False,
            customdata=jr["attrition_rate"],
            hovertemplate="<b>%{y}</b><br>Attrited: %{x:,}<br>Rate: %{customdata:.2f}%<extra></extra>",
        ),
        row=2,
        col=1,
    )

    corrs = db["correlations_with_attrition"]
    corr_colors = ["#2563eb" if v < 0 else "#dc2626" for v in corrs["values"]]
    fig_db.add_trace(
        go.Bar(
            y=corrs["features"],
            x=corrs["values"],
            orientation="h",
            marker_color=corr_colors,
            showlegend=False,
            hovertemplate="<b>%{y}</b><br>Correlation: %{x:+.4f}<extra></extra>",
        ),
        row=2,
        col=2,
    )
    fig_db.update_layout(
        barmode="stack",
        height=640,
        template="plotly_white",
        margin=dict(t=60, b=40, l=150, r=24),
        font=dict(family="Plus Jakarta Sans, Inter, sans-serif", size=12.5, color="#0f172a"),
        title=dict(text=f"Database Overview — {_html.escape(state['dataset_name'])}", x=0.02, font=dict(color="#0f172a", size=16)),
        legend=dict(orientation="h", y=1.06, x=0.72),
    )

    # DB Story HTML
    if dept["labels"]:
        top_dept_i = max(range(len(dept["labels"])), key=lambda i: dept["attrition_rate"][i])
        top_dept_str = f"<b>{_html.escape(dept['labels'][top_dept_i])}</b> shows the highest attrition at <b>{dept['attrition_rate'][top_dept_i]}%</b> ({dept['attrited'][top_dept_i]:,} exits)."
    else:
        top_dept_str = "Department breakdown unavailable."

    if jr["labels"]:
        top_role_i = max(range(len(jr["labels"])), key=lambda i: jr["attrition_rate"][i])
        top_role_str = f"<b>{_html.escape(jr['labels'][top_role_i])}</b> has the highest role turnover at <b>{jr['attrition_rate'][top_role_i]}%</b>."
    else:
        top_role_str = "Job role breakdown unavailable."

    if corrs["features"]:
        pos_pair = max(zip(corrs["features"], corrs["values"]), key=lambda x: x[1])
        neg_pair = min(zip(corrs["features"], corrs["values"]), key=lambda x: x[1])
        corr_str = f"<b>{_html.escape(neg_pair[0])}</b> ({neg_pair[1]:+.3f}) protects retention most strongly, while <b>{_html.escape(pos_pair[0])}</b> ({pos_pair[1]:+.3f}) raises exit risk."
    else:
        corr_str = "Correlation signals unavailable."

    db_story_html = (
        "<div class='tg-story-box'>"
        "<h4>Database Takeaways (Hover Charts Above to Inspect Exact Slices)</h4>"
        "<ul>"
        f"<li><b>Department Spotlight:</b> {top_dept_str}</li>"
        f"<li><b>Highest-Risk Role:</b> {top_role_str}</li>"
        f"<li><b>Correlation Anchors:</b> {corr_str}</li>"
        "</ul></div>"
    )

    # 2. Essential 8 Part A (1-4)
    fig_e1 = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "1. Avg Commute Distance by Job Role & Attrition",
            "2. Avg Monthly Income by Education & Attrition",
            "3. OverTime vs Attrition Rate (%)",
            "4. Job Satisfaction vs Attrition Rate (%)",
        ),
        vertical_spacing=0.26,
        horizontal_spacing=0.14,
    )
    d_role = e8["distance_by_role_attrition"]
    fig_e1.add_trace(
        go.Bar(name="Retained (No)", x=d_role["roles"], y=d_role["no_avg_distance"], marker_color="#2563eb", hovertemplate="<b>%{x}</b><br>Stayer Commute: %{y:.2f} km<extra></extra>"),
        row=1, col=1,
    )
    fig_e1.add_trace(
        go.Bar(name="Attrited (Yes)", x=d_role["roles"], y=d_role["yes_avg_distance"], marker_color="#dc2626", hovertemplate="<b>%{x}</b><br>Leaver Commute: %{y:.2f} km<extra></extra>"),
        row=1, col=1,
    )
    inc = e8["income_by_education_attrition"]
    fig_e1.add_trace(
        go.Bar(name="Retained Income", x=inc["education_levels"], y=inc["no_avg_income"], marker_color="#059669", hovertemplate="<b>%{x}</b><br>Stayer Pay: $%{y:,.0f}<extra></extra>"),
        row=1, col=2,
    )
    fig_e1.add_trace(
        go.Bar(name="Attrited Income", x=inc["education_levels"], y=inc["yes_avg_income"], marker_color="#f97316", hovertemplate="<b>%{x}</b><br>Leaver Pay: $%{y:,.0f}<extra></extra>"),
        row=1, col=2,
    )
    ot = e8["overtime"]
    fig_e1.add_trace(
        go.Bar(x=ot["labels"], y=ot["attrition_rate"], marker_color=["#2563eb", "#dc2626"], showlegend=False, hovertemplate="<b>OverTime: %{x}</b><br>Attrition Rate: %{y:.2f}%<extra></extra>"),
        row=2, col=1,
    )
    jsat = e8["job_satisfaction"]
    fig_e1.add_trace(
        go.Bar(x=jsat["labels"], y=jsat["attrition_rate"], marker_color="#f59e0b", showlegend=False, hovertemplate="<b>%{x}</b><br>Attrition Rate: %{y:.2f}%<extra></extra>"),
        row=2, col=2,
    )
    fig_e1.update_layout(
        barmode="group",
        height=620,
        template="plotly_white",
        margin=dict(t=70, b=60, l=55, r=24),
        font=dict(family="Plus Jakarta Sans, Inter, sans-serif", size=12, color="#0f172a"),
        title=dict(text="Essential Attributes (1-4): Commute, Pay, OverTime & Job Satisfaction", x=0.02, font=dict(color="#0f172a", size=15.5)),
        legend=dict(orientation="h", y=1.08, x=0.55),
    )

    # 3. Essential 8 Part B (5-8)
    fig_e2 = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "5. Environment Satisfaction vs Attrition Rate (%)",
            "6. Work-Life Balance vs Attrition Rate (%)",
            "7. Years At Company (1-2 Yr Critical Window)",
            "8. Age Groups vs Attrition Rate (%)",
        ),
        vertical_spacing=0.25,
        horizontal_spacing=0.14,
    )
    for (r, c), key, color, label in [
        ((1, 1), "environment_satisfaction", "#8b5cf6", "Environment"),
        ((1, 2), "work_life_balance", "#06b6d4", "Work-Life Balance"),
        ((2, 1), "years_at_company", "#ef4444", "Tenure Window"),
        ((2, 2), "age_distribution", "#3b82f6", "Age Group"),
    ]:
        blk = e8[key]
        fig_e2.add_trace(
            go.Bar(
                x=blk["labels"],
                y=blk["attrition_rate"],
                marker_color=color,
                showlegend=False,
                hovertemplate=f"<b>{label}: %{{x}}</b><br>Attrition Rate: %{{y:.2f}}%<extra></extra>",
            ),
            row=r,
            col=c,
        )
    fig_e2.update_layout(
        height=600,
        template="plotly_white",
        margin=dict(t=65, b=50, l=55, r=24),
        font=dict(family="Plus Jakarta Sans, Inter, sans-serif", size=12, color="#0f172a"),
        title=dict(text="Essential Attributes (5-8): Workplace Climate, Balance, Tenure & Age", x=0.02, font=dict(color="#0f172a", size=15.5)),
    )

    # Stories for 1-4 and 5-8
    insights_a = []
    if d_role["roles"]:
        di = max(range(len(d_role["roles"])), key=lambda i: d_role["yes_avg_distance"][i])
        insights_a.append(
            f"<li><b>Commute Pressure:</b> Highest exit commute in <b>{_html.escape(d_role['roles'][di])}</b> "
            f"({d_role['yes_avg_distance'][di]} km leavers vs {d_role['no_avg_distance'][di]} km stayers).</li>"
        )
    if inc["education_levels"]:
        ii = max(range(len(inc["education_levels"])), key=lambda i: inc["no_avg_income"][i] - inc["yes_avg_income"][i])
        gap = inc["no_avg_income"][ii] - inc["yes_avg_income"][ii]
        insights_a.append(
            f"<li><b>Education Pay Gap:</b> Largest shortfall sits in <b>{_html.escape(inc['education_levels'][ii])}</b> "
            f"(leavers averaged ${gap:,.0f}/mo less than stayers).</li>"
        )
    if len(ot["attrition_rate"]) >= 2:
        no_r, yes_r = ot["attrition_rate"][0], ot["attrition_rate"][1]
        mult = f" ({yes_r / no_r:.1f}x)" if no_r > 0 else ""
        insights_a.append(
            f"<li><b>OverTime Multiplier:</b> OverTime=Yes exits at <b>{yes_r}%</b> vs <b>{no_r}%</b> without overtime{mult}.</li>"
        )
    if jsat["attrition_rate"]:
        ji = max(range(len(jsat["attrition_rate"])), key=lambda i: jsat["attrition_rate"][i])
        insights_a.append(
            f"<li><b>Job Satisfaction:</b> Peak exit rate at <b>{_html.escape(jsat['labels'][ji])}</b> ({jsat['attrition_rate'][ji]}%).</li>"
        )
    e1_story_html = "<div class='tg-story-box'><h4>Key Insights (Attributes 1-4)</h4><ul>" + "".join(insights_a) + "</ul></div>"

    insights_b = []
    for key, title in [
        ("environment_satisfaction", "Workplace Climate"),
        ("work_life_balance", "Work-Life Balance"),
        ("years_at_company", "Tenure Window"),
        ("age_distribution", "Age Risk Cohort"),
    ]:
        blk = e8[key]
        if blk["attrition_rate"]:
            bi = max(range(len(blk["attrition_rate"])), key=lambda i: blk["attrition_rate"][i])
            insights_b.append(
                f"<li><b>{title}:</b> Highest turnover at <b>{_html.escape(blk['labels'][bi])}</b> ({blk['attrition_rate'][bi]}% rate).</li>"
            )
    e2_story_html = "<div class='tg-story-box'><h4>Key Insights (Attributes 5-8)</h4><ul>" + "".join(insights_b) + "</ul></div>"

    return fig_db, db_story_html, fig_e1, e1_story_html, fig_e2, e2_story_html


def build_models_df_and_plot(
    state: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, go.Figure]:
    """Return 10-classifier DataFrame, 3-regressor salary valuation DataFrame, and comparison Plotly figure."""
    report = state["models_report"]
    cls_models = report["models"]
    reg_models = report.get("regression_models", [])

    cls_rows = []
    for idx, m in enumerate(cls_models, start=1):
        status = "CALIBRATED CHAMPION" if idx == 1 else ("Raw Benchmark" if not m.get("calibrated") else "Calibrated")
        cls_rows.append(
            {
                "Rank": f"#{idx}",
                "Model": m["model_name"],
                "Calibration": status,
                "ROC-AUC": m["roc_auc"],
                "PR-AUC": m.get("pr_auc", 0.0),
                "Brier Score": m.get("brier_score", 0.0),
                "F1 Score": m["f1_score"],
                "Threshold": m.get("threshold", 0.50),
                "Precision@10": m.get("precision_at_10", 0.0),
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "Specificity": m["specificity"],
            }
        )

    reg_rows = []
    for idx, r in enumerate(reg_models, start=1):
        reg_rows.append(
            {
                "Rank": f"#{idx}",
                "Model": r["model_name"],
                "Target": r.get("target_task", "MonthlyIncome ($)"),
                "R2 Score": r["r2_score"],
                "MAE ($/mo)": r["mae"],
                "RMSE ($/mo)": r["rmse"],
                "MAPE (%)": r.get("mape_pct", 0.0),
            }
        )

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("ROC Curves (Top 6 Classifiers)", "Classifier Discrimination & Calibration"),
        horizontal_spacing=0.12,
    )
    palette = ["#2563eb", "#dc2626", "#059669", "#7c3aed", "#ea580c", "#0891b2"]
    for i, m in enumerate(cls_models[:6]):
        rc = m.get("roc_curve", {"fpr": [0, 1], "tpr": [0, 1]})
        fig.add_trace(
            go.Scatter(
                x=rc["fpr"],
                y=rc["tpr"],
                mode="lines",
                name=f"{m['model_name']} ({m['roc_auc']:.3f})",
                line=dict(color=palette[i % len(palette)], width=2.4),
            ),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(color="#94a3b8", dash="dash")),
        row=1,
        col=1,
    )

    short_names = [m["model_name"].replace(" Classifier", "") for m in cls_models]
    fig.add_trace(
        go.Bar(name="ROC-AUC", x=short_names, y=[m["roc_auc"] for m in cls_models], marker_color="#2563eb"),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(name="PR-AUC", x=short_names, y=[m.get("pr_auc", 0) for m in cls_models], marker_color="#059669"),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(name="Tuned F1", x=short_names, y=[m["f1_score"] for m in cls_models], marker_color="#d97706"),
        row=1,
        col=2,
    )
    fig.update_layout(
        height=430,
        template="plotly_white",
        barmode="group",
        margin=dict(t=50, b=90, l=50, r=20),
        font=dict(family="Plus Jakarta Sans, Inter, sans-serif", size=12, color="#0f172a"),
        legend=dict(orientation="h", y=-0.26, x=0.02),
    )

    return pd.DataFrame(cls_rows), pd.DataFrame(reg_rows), fig
