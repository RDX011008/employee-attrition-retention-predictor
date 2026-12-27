"""Session-isolated Gradio web interface for TalentGuard AI (Gradio 6.34.0).

All ML inference, training, and schema validation live in src/service.py and
src/validation.py so FastAPI and Gradio always produce identical results.
Each browser session gets its own UUID key in gr.State so share=True deployments
never leak uploaded spreadsheets or models across users.
"""

from __future__ import annotations

from collections import OrderedDict
import html as _html
import inspect
import threading
import uuid
from typing import Any

import gradio as gr
import pandas as pd

from src.constants import ALL_MODEL_FEATURES, ORDINAL_LABELS, SAMPLE_EXCEL_PATH
from src.service import (
    load_baseline_state,
    parse_uploaded_bytes,
    process_uploaded_dataframe,
)
from src.validation import DatasetValidationError
from ui_gradio import (
    CUSTOM_CSS,
    build_eda_figures_and_stories,
    build_models_df_and_plot,
    format_schema_df,
    query_dataframe_page,
    render_champion_arena_html,
    render_hero_html,
    render_kpi_html,
    render_schema_health_html,
    render_simulator_outputs,
    render_top10_html,
)


MAX_SESSIONS = 24
_SESSION_LOCK = threading.Lock()
_SESSION_STORE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_BASELINE_TEMPLATE: dict[str, Any] = load_baseline_state()


def _clone_baseline_state() -> dict[str, Any]:
    """Create an isolated baseline session state pointing at immutable baseline bundles."""
    return dict(_BASELINE_TEMPLATE)


def get_or_create_session(session_id: str | None) -> tuple[str, dict[str, Any]]:
    """Return strictly per-session state for session_id, isolating every user cleanly."""
    with _SESSION_LOCK:
        if session_id and session_id in _SESSION_STORE:
            _SESSION_STORE.move_to_end(session_id)
            return session_id, _SESSION_STORE[session_id]

        new_sid = session_id if (session_id and isinstance(session_id, str) and len(session_id) >= 16) else uuid.uuid4().hex
        fresh_state = _clone_baseline_state()
        _SESSION_STORE[new_sid] = fresh_state
        while len(_SESSION_STORE) > MAX_SESSIONS:
            _SESSION_STORE.popitem(last=False)
        return new_sid, fresh_state


def set_session_state(session_id: str, new_state: dict[str, Any]) -> None:
    """Persist an updated dataset/model state strictly inside the caller's session slot."""
    with _SESSION_LOCK:
        _SESSION_STORE[session_id] = new_state
        _SESSION_STORE.move_to_end(session_id)
        while len(_SESSION_STORE) > MAX_SESSIONS:
            _SESSION_STORE.popitem(last=False)


def _top10_choices(state: dict[str, Any]) -> list[tuple[str, int]]:
    return [
        (f"#{e['rank']} | Emp #{e['employee_number']} — {e['job_role']} ({e['attrition_risk_pct']}% Risk)", e["employee_number"])
        for e in state.get("top_10", [])
    ]


def _clamp_int(val: Any, lo: int, hi: int, fallback: int) -> int:
    try:
        return max(lo, min(hi, int(round(float(val)))))
    except (TypeError, ValueError):
        return fallback


def _extract_attr_values(state: dict[str, Any], override: dict[str, Any] | None = None) -> list[Any]:
    """Build the 17 ordered Tab 2 simulator control values (sensitive Gender/MaritalStatus excluded)."""
    defaults = state["benchmarks"]["defaults"]
    src = {**defaults, **(override or {})}
    return [
        str(src.get("Department", defaults["Department"])),
        str(src.get("JobRole", defaults["JobRole"])),
        str(src.get("OverTime", defaults["OverTime"])),
        str(src.get("BusinessTravel", defaults["BusinessTravel"])),
        _clamp_int(src.get("DistanceFromHome", defaults["DistanceFromHome"]), 1, 35, 7),
        _clamp_int(src.get("YearsAtCompany", defaults["YearsAtCompany"]), 0, 40, 5),
        _clamp_int(src.get("YearsSinceLastPromotion", defaults["YearsSinceLastPromotion"]), 0, 15, 1),
        _clamp_int(src.get("MonthlyIncome", defaults["MonthlyIncome"]), 1000, 25000, 5000),
        _clamp_int(src.get("JobLevel", defaults["JobLevel"]), 1, 5, 2),
        _clamp_int(src.get("Education", defaults["Education"]), 1, 5, 3),
        _clamp_int(src.get("PercentSalaryHike", defaults["PercentSalaryHike"]), 10, 30, 14),
        _clamp_int(src.get("StockOptionLevel", defaults["StockOptionLevel"]), 0, 3, 1),
        _clamp_int(src.get("JobSatisfaction", defaults["JobSatisfaction"]), 1, 4, 3),
        _clamp_int(src.get("EnvironmentSatisfaction", defaults["EnvironmentSatisfaction"]), 1, 4, 3),
        _clamp_int(src.get("WorkLifeBalance", defaults["WorkLifeBalance"]), 1, 4, 3),
        _clamp_int(src.get("JobInvolvement", defaults["JobInvolvement"]), 1, 4, 3),
        _clamp_int(src.get("Age", defaults["Age"]), 18, 65, 34),
    ]


def _pack_profile_dict(state: dict[str, Any], attr_values: list[Any]) -> dict[str, Any]:
    keys = [
        "Department",
        "JobRole",
        "OverTime",
        "BusinessTravel",
        "DistanceFromHome",
        "YearsAtCompany",
        "YearsSinceLastPromotion",
        "MonthlyIncome",
        "JobLevel",
        "Education",
        "PercentSalaryHike",
        "StockOptionLevel",
        "JobSatisfaction",
        "EnvironmentSatisfaction",
        "WorkLifeBalance",
        "JobInvolvement",
        "Age",
    ]
    merged = {k: state["benchmarks"]["defaults"].get(k) for k in ALL_MODEL_FEATURES}
    for k, v in zip(keys, attr_values):
        merged[k] = v
    return merged


def build_gradio_app() -> tuple[gr.Blocks, dict[str, Any]]:
    """Construct the session-isolated Gradio 6 application and style kwargs."""
    base = _clone_baseline_state()
    cat_opts = base["benchmarks"]["categorical_options"]
    ord_lbl = ORDINAL_LABELS

    def _ord_choices(col: str) -> list[tuple[str, int]]:
        return [(f"{k} · {v}", int(k)) for k, v in sorted(ord_lbl[col].items())]

    blocks_params = inspect.signature(gr.Blocks).parameters
    blocks_kwargs: dict[str, Any] = {"title": "TalentGuard AI — Workforce Retention Intelligence"}
    light_theme = gr.themes.Soft(
        primary_hue="blue",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Plus Jakarta Sans"), "Inter", "sans-serif"],
    )
    launch_style_kwargs: dict[str, Any] = {}
    if "css" in blocks_params:
        blocks_kwargs["css"] = CUSTOM_CSS
    else:
        launch_style_kwargs["css"] = CUSTOM_CSS
    if "theme" in blocks_params:
        blocks_kwargs["theme"] = light_theme
    else:
        launch_style_kwargs["theme"] = light_theme

    with gr.Blocks(**blocks_kwargs) as demo:
        session_id_state = gr.State(value=None)
        page_state = gr.State(value=1)

        gr.HTML(render_hero_html())

        with gr.Tabs():
            # ==================== TAB 1 ====================
            with gr.Tab("Overview, EDA & 13 Models"):
                with gr.Group():
                    gr.Markdown("### Upload Workforce Spreadsheet (.xlsx, .xls, or .csv)")
                    with gr.Row():
                        file_upload = gr.File(
                            label="Drop HR Excel or CSV file here (validated via Pandera before training)",
                            file_types=[".xlsx", ".xls", ".csv"],
                            type="filepath",
                        )
                        with gr.Column():
                            btn_sample = gr.Button("Analyze Sample Dataset (450 Rows)", variant="primary")
                            btn_reset = gr.Button("Reset to Company Baseline", variant="secondary")
                            status_md = gr.Markdown(
                                f"**Active Dataset:** `{base['dataset_name']}` · Engine: Calibrated `{base['best_model_name']}` (Python Scikit-Learn)"
                            )

                kpi_html = gr.HTML(render_kpi_html(base))

                gr.Markdown("### Section A · Top 10 Active Employees at Highest Risk (Out-of-Fold Calibrated)")
                top10_html = gr.HTML(render_top10_html(base))

                gr.Markdown("### Section B · Pandera Schema Health & DataFrame Explorer")
                schema_html = gr.HTML(render_schema_health_html(base))
                with gr.Accordion("Inspect Schema Breakdown & Filtered Workforce Table", open=False):
                    schema_table = gr.Dataframe(value=format_schema_df(base), interactive=False, wrap=True)
                    with gr.Row():
                        df_search = gr.Textbox(label="Search Emp #, Role, or Department", placeholder="e.g. Sales Executive or 102")
                        df_attr_filter = gr.Dropdown(label="Actual Attrition", choices=["All", "Yes", "No"], value="All")
                        btn_prev_page = gr.Button("Prev Page")
                        btn_next_page = gr.Button("Next Page")
                    page_info_md = gr.Markdown("Showing top high-risk employees.")
                    explorer_table = gr.Dataframe(
                        value=query_dataframe_page(base, "", "All", 1)[0],
                        interactive=False,
                    )

                gr.Markdown("### Section C · Interactive EDA & 8 Essential Attrition Drivers")
                fig_db0, story_db0, fig_e1_0, story_e1_0, fig_e2_0, story_e2_0 = build_eda_figures_and_stories(base)
                eda_db_plot = gr.Plot(value=fig_db0)
                eda_db_story = gr.HTML(story_db0)
                eda_e1_plot = gr.Plot(value=fig_e1_0)
                eda_e1_story = gr.HTML(story_e1_0)
                eda_e2_plot = gr.Plot(value=fig_e2_0)
                eda_e2_story = gr.HTML(story_e2_0)

                gr.Markdown("### Section D · 10 Calibrated Classifiers (Attrition) & 3 Salary Regressors (MonthlyIncome)")
                champion_html = gr.HTML(render_champion_arena_html(base))
                cls_df0, reg_df0, models_fig0 = build_models_df_and_plot(base)
                models_plot = gr.Plot(value=models_fig0)
                gr.Markdown("#### Task 1 — Attrition Classification Scoreboard (10 Classifiers, Tuned F1 Threshold & Calibration)")
                cls_table = gr.Dataframe(value=cls_df0, interactive=False)
                gr.Markdown("#### Task 2 — Salary Valuation Scoreboard (3 Continuous Regressors Predicting MonthlyIncome)")
                reg_table = gr.Dataframe(value=reg_df0, interactive=False)

            # ==================== TAB 2: PLAIN "Analyze" ====================
            with gr.Tab("Analyze"):
                gr.Markdown(
                    "### Real-Time Employee Profile Simulator *(Sensitive Gender & MaritalStatus excluded)*"
                )
                with gr.Row():
                    with gr.Column(scale=5):
                        emp_picker = gr.Dropdown(
                            label="Quick-Load Top-10 Active Employee",
                            choices=_top10_choices(base),
                            value=None,
                        )
                        with gr.Row():
                            btn_preset_risk = gr.Button("High-Risk Profile", variant="stop", size="sm")
                            btn_preset_stable = gr.Button("Stable Senior", variant="primary", size="sm")
                            btn_preset_underpaid = gr.Button("Underpaid + OT", size="sm")
                            btn_preset_reset = gr.Button("Reset Defaults", size="sm")

                        gr.Markdown("**Role, Commute & Workload**")
                        in_dept = gr.Dropdown(label="Department", choices=cat_opts.get("Department", []), value=base["benchmarks"]["defaults"]["Department"])
                        in_role = gr.Dropdown(label="Job Role", choices=cat_opts.get("JobRole", []), value=base["benchmarks"]["defaults"]["JobRole"])
                        in_ot = gr.Radio(label="OverTime", choices=["No", "Yes"], value=base["benchmarks"]["defaults"]["OverTime"])
                        in_travel = gr.Dropdown(label="Business Travel", choices=cat_opts.get("BusinessTravel", ["Travel_Rarely"]), value=base["benchmarks"]["defaults"]["BusinessTravel"])
                        in_dist = gr.Slider(label="Commute km (DistanceFromHome)", minimum=1, maximum=35, step=1, value=_clamp_int(base["benchmarks"]["defaults"]["DistanceFromHome"], 1, 35, 7))
                        in_yrs_co = gr.Slider(label="Years At Company", minimum=0, maximum=40, step=1, value=_clamp_int(base["benchmarks"]["defaults"]["YearsAtCompany"], 0, 40, 5))
                        in_yrs_promo = gr.Slider(label="Years Since Last Promotion", minimum=0, maximum=15, step=1, value=_clamp_int(base["benchmarks"]["defaults"]["YearsSinceLastPromotion"], 0, 15, 1))

                        gr.Markdown("**Compensation, Education & Ratings**")
                        in_income = gr.Slider(label="Monthly Pay ($)", minimum=1000, maximum=25000, step=100, value=_clamp_int(base["benchmarks"]["defaults"]["MonthlyIncome"], 1000, 25000, 5000))
                        in_level = gr.Slider(label="Job Level", minimum=1, maximum=5, step=1, value=_clamp_int(base["benchmarks"]["defaults"]["JobLevel"], 1, 5, 2))
                        in_edu = gr.Dropdown(label="Education", choices=_ord_choices("Education"), value=_clamp_int(base["benchmarks"]["defaults"]["Education"], 1, 5, 3))
                        in_hike = gr.Slider(label="Salary Hike %", minimum=10, maximum=30, step=1, value=_clamp_int(base["benchmarks"]["defaults"]["PercentSalaryHike"], 10, 30, 14))
                        in_stock = gr.Slider(label="Stock Option Level", minimum=0, maximum=3, step=1, value=_clamp_int(base["benchmarks"]["defaults"]["StockOptionLevel"], 0, 3, 1))
                        in_jobsat = gr.Dropdown(label="Job Satisfaction", choices=_ord_choices("JobSatisfaction"), value=_clamp_int(base["benchmarks"]["defaults"]["JobSatisfaction"], 1, 4, 3))
                        in_envsat = gr.Dropdown(label="Environment Satisfaction", choices=_ord_choices("EnvironmentSatisfaction"), value=_clamp_int(base["benchmarks"]["defaults"]["EnvironmentSatisfaction"], 1, 4, 3))
                        in_wlb = gr.Dropdown(label="Work-Life Balance", choices=_ord_choices("WorkLifeBalance"), value=_clamp_int(base["benchmarks"]["defaults"]["WorkLifeBalance"], 1, 4, 3))
                        in_jobinv = gr.Dropdown(label="Job Involvement", choices=_ord_choices("JobInvolvement"), value=_clamp_int(base["benchmarks"]["defaults"]["JobInvolvement"], 1, 4, 3))
                        in_age = gr.Slider(label="Age", minimum=18, maximum=65, step=1, value=_clamp_int(base["benchmarks"]["defaults"]["Age"], 18, 65, 34))

                    with gr.Column(scale=6):
                        sim_forecast_html = gr.HTML(
                            render_simulator_outputs(base, _pack_profile_dict(base, _extract_attr_values(base)))
                        )

        attr_inputs = [
            in_dept,
            in_role,
            in_ot,
            in_travel,
            in_dist,
            in_yrs_co,
            in_yrs_promo,
            in_income,
            in_level,
            in_edu,
            in_hike,
            in_stock,
            in_jobsat,
            in_envsat,
            in_wlb,
            in_jobinv,
            in_age,
        ]

        tab1_outputs = [
            session_id_state,
            status_md,
            kpi_html,
            top10_html,
            schema_html,
            schema_table,
            explorer_table,
            page_info_md,
            page_state,
            eda_db_plot,
            eda_db_story,
            eda_e1_plot,
            eda_e1_story,
            eda_e2_plot,
            eda_e2_story,
            champion_html,
            models_plot,
            cls_table,
            reg_table,
            emp_picker,
            in_dept,
            in_role,
            sim_forecast_html,
        ]

        def _render_full_state(sid: str, state: dict[str, Any], note_banner: str) -> tuple[Any, ...]:
            exp_df, page_txt, pg = query_dataframe_page(state, "", "All", 1)
            fig_db, s_db, fig_e1, s_e1, fig_e2, s_e2 = build_eda_figures_and_stories(state)
            cls_df, reg_df, m_fig = build_models_df_and_plot(state)
            c_opts = state["benchmarks"]["categorical_options"]
            default_vals = _extract_attr_values(state)
            sim_html = render_simulator_outputs(state, _pack_profile_dict(state, default_vals))
            return (
                sid,
                note_banner,
                render_kpi_html(state),
                render_top10_html(state),
                render_schema_health_html(state),
                format_schema_df(state),
                exp_df,
                page_txt,
                pg,
                fig_db,
                s_db,
                fig_e1,
                s_e1,
                fig_e2,
                s_e2,
                render_champion_arena_html(state),
                m_fig,
                cls_df,
                reg_df,
                gr.update(choices=_top10_choices(state), value=None),
                gr.update(choices=c_opts.get("Department", []), value=default_vals[0]),
                gr.update(choices=c_opts.get("JobRole", []), value=default_vals[1]),
                sim_html,
            )

        def on_session_load(sid: str | None) -> tuple[Any, ...]:
            new_sid, state = get_or_create_session(sid)
            banner = f"**Active Dataset:** `{state['dataset_name']}` · Calibrated Model: `{state['best_model_name']}` (Isolated Session)"
            return _render_full_state(new_sid, state, banner)

        def on_upload_file(filepath: str | None, sid: str | None, progress=gr.Progress()) -> tuple[Any, ...]:
            cur_sid, cur_state = get_or_create_session(sid)
            if not filepath:
                return _render_full_state(cur_sid, cur_state, f"**Active Dataset:** `{cur_state['dataset_name']}`")
            progress(0.15, desc="Validating spreadsheet schema via Pandera...")
            try:
                raw_bytes = open(filepath, "rb").read()
                fname = filepath.replace("\\", "/").split("/")[-1]
                df_raw = parse_uploaded_bytes(fname, raw_bytes)
                progress(0.45, desc="Training 10 classifiers + 3 salary regressors & OOF scoring...")
                new_state, note = process_uploaded_dataframe(df_raw, fname, _BASELINE_TEMPLATE)
                set_session_state(cur_sid, new_state)
                banner = f"**Upload Success:** {_html.escape(note)}"
                return _render_full_state(cur_sid, new_state, banner)
            except DatasetValidationError as exc:
                err_banner = f"**Validation Rejected Upload:** {exc}"
                return _render_full_state(cur_sid, cur_state, err_banner)
            except Exception as exc:
                err_banner = f"**Error Processing File:** {exc}"
                return _render_full_state(cur_sid, cur_state, err_banner)

        def on_analyze_sample(sid: str | None, progress=gr.Progress()) -> tuple[Any, ...]:
            cur_sid, cur_state = get_or_create_session(sid)
            if not SAMPLE_EXCEL_PATH.exists():
                return _render_full_state(cur_sid, cur_state, "**Sample file not found on disk.**")
            progress(0.30, desc="Validating & training on sample_employees.xlsx...")
            df_raw = pd.read_excel(SAMPLE_EXCEL_PATH, engine="openpyxl")
            new_state, note = process_uploaded_dataframe(df_raw, "sample_employees.xlsx", _BASELINE_TEMPLATE)
            set_session_state(cur_sid, new_state)
            return _render_full_state(cur_sid, new_state, f"**Sample Analyzed:** {note}")

        def on_reset_baseline(sid: str | None) -> tuple[Any, ...]:
            cur_sid, _ = get_or_create_session(sid)
            fresh = _clone_baseline_state()
            set_session_state(cur_sid, fresh)
            banner = f"**Reset Complete:** `{fresh['dataset_name']}` · Calibrated `{fresh['best_model_name']}`"
            return _render_full_state(cur_sid, fresh, banner)

        def on_filter_explorer(sid: str | None, search: str, attr: str, pg: int, delta: int) -> tuple[pd.DataFrame, str, int]:
            _, state = get_or_create_session(sid)
            return query_dataframe_page(state, search, attr, max(1, int(pg or 1) + delta))

        def on_sim_change(sid: str | None, *vals: Any) -> str:
            _, state = get_or_create_session(sid)
            return render_simulator_outputs(state, _pack_profile_dict(state, list(vals)))

        def on_load_top10_emp(sid: str | None, emp_no: int | None) -> tuple[Any, ...]:
            _, state = get_or_create_session(sid)
            if emp_no is None:
                vals = _extract_attr_values(state)
            else:
                match = next((e for e in state["top_10"] if int(e["employee_number"]) == int(emp_no)), None)
                vals = _extract_attr_values(state, match["attributes"] if match else None)
            return (*vals, render_simulator_outputs(state, _pack_profile_dict(state, vals)))

        def _preset_handler(override_fn):
            def _fn(sid: str | None) -> tuple[Any, ...]:
                _, state = get_or_create_session(sid)
                d = state["benchmarks"]["defaults"]
                vals = _extract_attr_values(state, override_fn(d))
                return (*vals, render_simulator_outputs(state, _pack_profile_dict(state, vals)))
            return _fn

        demo.load(on_session_load, inputs=[session_id_state], outputs=tab1_outputs)
        file_upload.change(on_upload_file, inputs=[file_upload, session_id_state], outputs=tab1_outputs)
        btn_sample.click(on_analyze_sample, inputs=[session_id_state], outputs=tab1_outputs)
        btn_reset.click(on_reset_baseline, inputs=[session_id_state], outputs=tab1_outputs)

        df_search.submit(
            lambda sid, s, a: query_dataframe_page(get_or_create_session(sid)[1], s, a, 1),
            inputs=[session_id_state, df_search, df_attr_filter],
            outputs=[explorer_table, page_info_md, page_state],
        )
        df_attr_filter.change(
            lambda sid, s, a: query_dataframe_page(get_or_create_session(sid)[1], s, a, 1),
            inputs=[session_id_state, df_search, df_attr_filter],
            outputs=[explorer_table, page_info_md, page_state],
        )
        btn_prev_page.click(
            lambda sid, s, a, p: on_filter_explorer(sid, s, a, p, -1),
            inputs=[session_id_state, df_search, df_attr_filter, page_state],
            outputs=[explorer_table, page_info_md, page_state],
        )
        btn_next_page.click(
            lambda sid, s, a, p: on_filter_explorer(sid, s, a, p, 1),
            inputs=[session_id_state, df_search, df_attr_filter, page_state],
            outputs=[explorer_table, page_info_md, page_state],
        )

        emp_picker.change(on_load_top10_emp, inputs=[session_id_state, emp_picker], outputs=[*attr_inputs, sim_forecast_html])
        btn_preset_risk.click(
            _preset_handler(
                lambda d: {
                    **d,
                    "MonthlyIncome": 2300,
                    "JobLevel": 1,
                    "DistanceFromHome": 26,
                    "OverTime": "Yes",
                    "EnvironmentSatisfaction": 1,
                    "JobSatisfaction": 1,
                    "WorkLifeBalance": 1,
                    "YearsAtCompany": 1,
                    "Age": 24,
                }
            ),
            inputs=[session_id_state],
            outputs=[*attr_inputs, sim_forecast_html],
        )
        btn_preset_stable.click(
            _preset_handler(
                lambda d: {
                    **d,
                    "MonthlyIncome": 12500,
                    "JobLevel": 4,
                    "DistanceFromHome": 3,
                    "OverTime": "No",
                    "EnvironmentSatisfaction": 4,
                    "JobSatisfaction": 4,
                    "WorkLifeBalance": 3,
                    "YearsAtCompany": 10,
                    "StockOptionLevel": 2,
                    "Age": 41,
                }
            ),
            inputs=[session_id_state],
            outputs=[*attr_inputs, sim_forecast_html],
        )
        btn_preset_underpaid.click(
            _preset_handler(
                lambda d: {
                    **d,
                    "MonthlyIncome": 2600,
                    "JobLevel": 2,
                    "OverTime": "Yes",
                    "YearsSinceLastPromotion": 6,
                    "PercentSalaryHike": 11,
                    "JobSatisfaction": 2,
                }
            ),
            inputs=[session_id_state],
            outputs=[*attr_inputs, sim_forecast_html],
        )
        btn_preset_reset.click(
            _preset_handler(lambda d: d),
            inputs=[session_id_state],
            outputs=[*attr_inputs, sim_forecast_html],
        )

        for ctl in attr_inputs:
            ctl.change(
                on_sim_change,
                inputs=[session_id_state, *attr_inputs],
                outputs=[sim_forecast_html],
                trigger_mode="always_last",
            )

    launch_params = inspect.signature(demo.launch).parameters
    if "js" in launch_params:
        launch_style_kwargs["js"] = (
            "() => { const strip = () => { "
            "document.documentElement.classList.remove('dark'); "
            "document.body.classList.remove('dark'); "
            "}; strip(); "
            "new MutationObserver(strip).observe(document.body, { attributes: true, attributeFilter: ['class'] }); }"
        )

    return demo, launch_style_kwargs


def launch_app(share: bool = False) -> None:
    demo, style_kwargs = build_gradio_app()
    demo.queue().launch(share=share, **style_kwargs)


if __name__ == "__main__":
    launch_app(share=False)
