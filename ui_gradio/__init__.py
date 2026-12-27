"""Modular Gradio UI components for TalentGuard AI."""

from ui_gradio.charts import build_eda_figures_and_stories, build_models_df_and_plot
from ui_gradio.renderers import (
    format_schema_df,
    query_dataframe_page,
    render_champion_arena_html,
    render_hero_html,
    render_kpi_html,
    render_schema_health_html,
    render_simulator_outputs,
    render_top10_html,
)
from ui_gradio.theme import CUSTOM_CSS

__all__ = [
    "CUSTOM_CSS",
    "build_eda_figures_and_stories",
    "build_models_df_and_plot",
    "format_schema_df",
    "query_dataframe_page",
    "render_champion_arena_html",
    "render_hero_html",
    "render_kpi_html",
    "render_schema_health_html",
    "render_simulator_outputs",
    "render_top10_html",
]
