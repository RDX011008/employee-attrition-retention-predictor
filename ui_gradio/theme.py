"""High-contrast light CSS theme matching the TalentGuard design system."""

CUSTOM_CSS = """
:root, .dark, body.dark {
  --body-background-fill: #f4f7fb !important;
  --background-fill-primary: #ffffff !important;
  --background-fill-secondary: #f8fafc !important;
  --block-background-fill: #ffffff !important;
  --block-border-color: #cbd5e1 !important;
  --block-label-background-fill: #eff6ff !important;
  --block-label-text-color: #1e3a8a !important;
  --body-text-color: #0f172a !important;
  --body-text-color-subdued: #1e293b !important;
  --input-background-fill: #ffffff !important;
  --input-border-color: #94a3b8 !important;
  --color-accent: #2563eb !important;
}
body, .gradio-container {
  background: #f4f7fb !important;
  color: #0f172a !important;
  font-family: 'Plus Jakarta Sans', 'Inter', system-ui, -apple-system, sans-serif !important;
  font-size: 16px !important;
}
.gradio-container p,
.gradio-container span,
.gradio-container label,
.gradio-container li,
.gradio-container td,
.gradio-container th {
  color: #0f172a !important;
  font-size: 15px !important;
}
.gradio-container .prose p,
.gradio-container .prose li {
  color: #1e293b !important;
  font-size: 15.5px !important;
  line-height: 1.6 !important;
}
.tg-hero {
  background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #2563eb 100%);
  border-radius: 16px;
  padding: 24px 28px;
  color: #ffffff !important;
  margin-bottom: 14px;
  box-shadow: 0 12px 30px rgba(30, 58, 138, 0.16);
}
.tg-hero * {
  color: #ffffff !important;
}
.tg-hero-badge {
  display: inline-block;
  font-size: 12px !important;
  font-weight: 700;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  background: rgba(255, 255, 255, 0.16);
  padding: 4px 12px;
  border-radius: 999px;
  margin-bottom: 10px;
}
.tg-hero h1 {
  margin: 0 0 6px;
  font-size: 27px !important;
  font-weight: 800;
}
.tg-kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 12px;
  margin: 8px 0 14px;
}
.tg-kpi-card {
  background: #ffffff;
  border: 1px solid #cbd5e1;
  border-radius: 14px;
  padding: 16px 18px;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
}
.tg-kpi-label {
  font-size: 12.5px !important;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: #334155 !important;
}
.tg-kpi-val {
  font-size: 26px !important;
  font-weight: 800;
  color: #0f172a !important;
  margin-top: 4px;
}
.tg-kpi-sub {
  font-size: 13.5px !important;
  color: #1e293b !important;
  margin-top: 4px;
}
.tg-story-box {
  background: #ffffff;
  border: 1px solid #cbd5e1;
  border-left: 4px solid #2563eb;
  border-radius: 12px;
  padding: 14px 18px;
  margin-top: 8px;
}
.tg-story-box h4 {
  margin: 0 0 8px;
  font-size: 16px !important;
  font-weight: 800;
  color: #0f172a !important;
}
.tg-story-box li {
  margin-bottom: 5px;
  color: #1e293b !important;
}
.tg-podium-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(270px, 1fr));
  gap: 14px;
  margin-bottom: 14px;
}
.tg-podium-card {
  background: #ffffff;
  border: 1px solid #cbd5e1;
  border-top: 4px solid #dc2626;
  border-radius: 14px;
  padding: 16px;
}
.tg-table-wrap {
  overflow-x: auto;
  background: #ffffff;
  border: 1px solid #cbd5e1;
  border-radius: 14px;
}
.tg-table {
  width: 100%;
  border-collapse: collapse;
}
.tg-table th {
  background: #f1f5f9;
  color: #0f172a !important;
  font-size: 13px !important;
  font-weight: 700;
  text-align: left;
  padding: 11px 12px;
  border-bottom: 2px solid #cbd5e1;
}
.tg-table td {
  padding: 10px 12px;
  border-bottom: 1px solid #e2e8f0;
  color: #0f172a !important;
  font-size: 14px !important;
  vertical-align: middle;
}
"""
