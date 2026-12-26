/* TalentGuard AI Frontend Controller */

let OVERVIEW = null;
let UPLOADED_RESULT = null;
let DF_PAGE = 1;
let PREDICT_DEBOUNCE = null;
let USE_STATIC_ENGINE =
  window.location.hostname.endsWith("github.io") || window.location.protocol === "file:";

const FORM_GROUPS = {
  groupRoleCommute: [
    { key: "Department", label: "Department", type: "select" },
    { key: "JobRole", label: "Job Role", type: "select" },
    { key: "JobLevel", label: "Job Level (1–5)", type: "number", min: 1, max: 5 },
    { key: "OverTime", label: "OverTime", type: "select" },
    { key: "BusinessTravel", label: "Business Travel", type: "select" },
    { key: "DistanceFromHome", label: "Distance From Home (km)", type: "number", min: 1, max: 40 },
    { key: "YearsAtCompany", label: "Years At Company", type: "number", min: 0, max: 40 },
    { key: "YearsInCurrentRole", label: "Years In Current Role", type: "number", min: 0, max: 25 },
    { key: "YearsSinceLastPromotion", label: "Years Since Last Promotion", type: "number", min: 0, max: 20 },
    { key: "YearsWithCurrManager", label: "Years With Current Manager", type: "number", min: 0, max: 20 },
    { key: "TotalWorkingYears", label: "Total Working Years", type: "number", min: 0, max: 45 },
  ],
  groupCompensation: [
    { key: "MonthlyIncome", label: "Monthly Income ($)", type: "number", min: 500, max: 25000 },
    { key: "PercentSalaryHike", label: "Percent Salary Hike (%)", type: "number", min: 10, max: 30 },
    { key: "StockOptionLevel", label: "Stock Option Level (0–3)", type: "number", min: 0, max: 3 },
    { key: "Education", label: "Education Level", type: "ordinal" },
    { key: "EducationField", label: "Education Field", type: "select" },
    { key: "PerformanceRating", label: "Performance Rating", type: "ordinal" },
    { key: "DailyRate", label: "Daily Rate ($)", type: "number", min: 100, max: 1600 },
    { key: "HourlyRate", label: "Hourly Rate ($)", type: "number", min: 25, max: 120 },
    { key: "MonthlyRate", label: "Monthly Rate ($)", type: "number", min: 2000, max: 28000 },
  ],
  groupSatisfaction: [
    { key: "EnvironmentSatisfaction", label: "Environment Satisfaction", type: "ordinal" },
    { key: "JobSatisfaction", label: "Job Satisfaction", type: "ordinal" },
    { key: "WorkLifeBalance", label: "Work-Life Balance", type: "ordinal" },
    { key: "JobInvolvement", label: "Job Involvement", type: "ordinal" },
    { key: "RelationshipSatisfaction", label: "Relationship Satisfaction", type: "ordinal" },
  ],
  groupPersonal: [
    { key: "Age", label: "Age", type: "number", min: 18, max: 65 },
    { key: "Gender", label: "Gender", type: "select" },
    { key: "MaritalStatus", label: "Marital Status", type: "select" },
    { key: "NumCompaniesWorked", label: "Num Companies Worked", type: "number", min: 0, max: 15 },
    { key: "TrainingTimesLastYear", label: "Training Times Last Year", type: "number", min: 0, max: 10 },
  ],
};

function switchTab(tabId) {
  document.querySelectorAll(".tab-btn").forEach((b) => {
    const active = b.dataset.tab === tabId;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === tabId);
  });
  if (tabId === "tab1") {
    document.querySelectorAll(".plot-box").forEach((el) => {
      if (el.data) Plotly.Plots.resize(el);
    });
  } else {
    const g = document.getElementById("retentionGauge");
    if (g && g.data) Plotly.Plots.resize(g);
  }
}

async function init() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  if (USE_STATIC_ENGINE && window.TalentGuardClient) {
    OVERVIEW = await window.TalentGuardClient.getOverview();
  } else {
    try {
      const res = await fetch("/api/overview");
      const contentType = res.headers.get("content-type") || "";
      if (!res.ok || !contentType.includes("application/json")) throw new Error("No API");
      OVERVIEW = await res.json();
    } catch (_) {
      USE_STATIC_ENGINE = true;
      OVERVIEW = await window.TalentGuardClient.getOverview();
    }
  }

  renderAllFromOverview();
  buildTab2Form();
  setupUploadEvents();
  setupDataFrameControls();
  await loadActiveDataFrame();
  await runIndividualPrediction();
}

function renderAllFromOverview(uploadMeta = null) {
  renderKPIs(uploadMeta);
  renderDataInfo(OVERVIEW.data_info);
  renderModelsTable(OVERVIEW.models_report);
  renderAllEDACharts(OVERVIEW.eda);
}

function renderKPIs(uploadMeta = null) {
  const info = OVERVIEW.data_info;
  const best = OVERVIEW.models_report.models[0];
  document.getElementById("kpiTotalRows").textContent = `${info.rows.toLocaleString()} Employees`;
  document.getElementById("kpiColsCount").textContent = `${info.columns} columns (${info.numeric_columns} numeric, ${info.categorical_columns} cat)`;

  if (info.has_attrition_col) {
    document.getElementById("kpiAttrLabel").textContent = "Dataset Attrition Rate";
    document.getElementById("kpiAttrRate").textContent = `${info.attrition_rate_pct}%`;
    document.getElementById("kpiAttrSplit").textContent = `${info.attrition_yes} Left vs ${info.attrition_no} Retained`;
  } else {
    const predSplit = OVERVIEW.eda.database_overview.attrition_split;
    const yesP = predSplit["Attrited (Yes)"] || 0;
    const noP = predSplit["Retained (No)"] || 0;
    const rate = info.rows ? ((yesP / info.rows) * 100).toFixed(2) : "0.00";
    document.getElementById("kpiAttrLabel").textContent = "Predicted Attrition Rate";
    document.getElementById("kpiAttrRate").textContent = `${rate}%`;
    document.getElementById("kpiAttrSplit").textContent = `${yesP} High-Risk vs ${noP} Retained (Predicted)`;
  }

  document.getElementById("kpiBestModel").textContent = best.model;
  document.getElementById("kpiBestAuc").textContent = `ROC-AUC: ${best.roc_auc.toFixed(4)} | F1: ${best.f1_score.toFixed(4)}`;

  if (uploadMeta) {
    document.getElementById("kpiUploadCount").textContent = uploadMeta.filename;
    document.getElementById("kpiUploadSub").textContent = uploadMeta.retrained
      ? `Retrained all 13 models • Avg Retention ${uploadMeta.avg_retention_pct}%`
      : `Predicted EDA & Top 10 • Avg Retention ${uploadMeta.avg_retention_pct}%`;
    document.getElementById("activeDatasetBadge").textContent = `${uploadMeta.filename} (${info.rows.toLocaleString()} rows)`;
  } else {
    document.getElementById("kpiUploadCount").textContent = `Baseline (${info.rows.toLocaleString()})`;
    document.getElementById("kpiUploadSub").textContent = "Upload Excel to retrain & update all";
    document.getElementById("activeDatasetBadge").textContent = `Company Baseline Dataset (${info.rows.toLocaleString()} rows)`;
  }
}

function renderDataInfo(info) {
  document.getElementById("infoShapeBadge").textContent = `${info.rows} rows × ${info.columns} cols`;
  document.getElementById("infoMiniGrid").innerHTML = `
    <div class="info-mini-item"><span>Missing Values</span><strong>${info.missing_values}</strong></div>
    <div class="info-mini-item"><span>Duplicate Rows</span><strong>${info.duplicate_rows}</strong></div>
    <div class="info-mini-item"><span>Retention Rate</span><strong>${info.has_attrition_col ? info.retention_rate_pct + "%" : "Predicted"}</strong></div>
  `;
  const tbody = document.getElementById("dataInfoTbody");
  tbody.innerHTML = info.columns_info
    .map(
      (c) => `
      <tr>
        <td><strong>${c.column}</strong>${c.is_constant ? ' <span class="badge badge-mod">const</span>' : ""}</td>
        <td><code>${c.dtype}</code></td>
        <td>${c.non_null}</td>
        <td>${c.unique}</td>
        <td>${c.mean_or_mode}</td>
      </tr>`
    )
    .join("");
}

function setupDataFrameControls() {
  document.getElementById("dfSearch").addEventListener("input", () => {
    DF_PAGE = 1;
    loadActiveDataFrame();
  });
  document.getElementById("dfAttritionFilter").addEventListener("change", () => {
    DF_PAGE = 1;
    loadActiveDataFrame();
  });
  document.getElementById("dfPrev").addEventListener("click", () => {
    if (DF_PAGE > 1) {
      DF_PAGE--;
      loadActiveDataFrame();
    }
  });
  document.getElementById("dfNext").addEventListener("click", () => {
    DF_PAGE++;
    loadActiveDataFrame();
  });
}

async function loadActiveDataFrame() {
  const rawSearch = document.getElementById("dfSearch").value;
  const rawAttr = document.getElementById("dfAttritionFilter").value;
  let data;
  if (USE_STATIC_ENGINE && window.TalentGuardClient) {
    data = await window.TalentGuardClient.getDataFrame(DF_PAGE, 12, rawSearch, rawAttr);
  } else {
    const q = encodeURIComponent(rawSearch);
    const attr = encodeURIComponent(rawAttr);
    const res = await fetch(`/api/dataframe?page=${DF_PAGE}&page_size=12&search=${q}&attrition=${attr}`);
    data = await res.json();
  }
  const maxPage = Math.max(1, Math.ceil(data.total / data.page_size));
  if (DF_PAGE > maxPage) DF_PAGE = maxPage;
  renderTableFrame(data.columns, data.rows, `Page ${data.page} of ${maxPage} (${data.total} rows)`);
}

function renderTableFrame(columns, rows, pageText) {
  document.getElementById("dfThead").innerHTML = `<tr>${columns.map((c) => `<th>${c}</th>`).join("")}</tr>`;
  document.getElementById("dfTbody").innerHTML = rows
    .map((r) => `<tr>${columns.map((c) => `<td>${r[c] ?? ""}</td>`).join("")}</tr>`)
    .join("");
  document.getElementById("dfPageInfo").textContent = pageText;
}

function setupUploadEvents() {
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("excelInput");
  document.getElementById("btnBrowse").addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => {
    if (e.target.files[0]) uploadExcelFile(e.target.files[0]);
  });

  ["dragenter", "dragover"].forEach((ev) =>
    dropZone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropZone.classList.add("dragover");
    })
  );
  ["dragleave", "drop"].forEach((ev) =>
    dropZone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropZone.classList.remove("dragover");
    })
  );
  dropZone.addEventListener("drop", (e) => {
    if (e.dataTransfer.files[0]) uploadExcelFile(e.dataTransfer.files[0]);
  });

  document.getElementById("btnRunSample").addEventListener("click", async () => {
    const alertEl = document.getElementById("uploadAlert");
    alertEl.className = "alert info";
    alertEl.textContent = "Loading sample_employees.xlsx — retraining 13 models, recomputing EDA, and scoring Top 10...";
    try {
      let data;
      if (USE_STATIC_ENGINE && window.TalentGuardClient) {
        data = await window.TalentGuardClient.analyzeSampleExcel();
      } else {
        const res = await fetch("/api/analyze-sample-excel", { method: "POST" });
        data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Sample analysis failed");
      }
      handleUploadSuccess(data);
    } catch (err) {
      alertEl.className = "alert error";
      alertEl.textContent = err.message || "Sample analysis failed";
    }
  });

  document.getElementById("btnResetBaseline").addEventListener("click", async () => {
    const base =
      USE_STATIC_ENGINE && window.TalentGuardClient
        ? await window.TalentGuardClient.resetBaseline()
        : await (await fetch("/api/reset-baseline", { method: "POST" })).json();
    OVERVIEW = base;
    UPLOADED_RESULT = null;
    DF_PAGE = 1;
    document.getElementById("top10Container").classList.add("hidden");
    document.getElementById("uploadAlert").classList.add("hidden");
    document.getElementById("btnResetBaseline").classList.add("hidden");
    document.getElementById("dfAttritionFilter").disabled = false;
    document.getElementById("employeePresetSelect").innerHTML =
      '<option value="">— Upload or scan Sample Excel in Tab 1 to populate employees —</option>';
    renderAllFromOverview(null);
    buildTab2Form();
    await loadActiveDataFrame();
    await runIndividualPrediction();
  });
}

async function uploadExcelFile(file) {
  const alertEl = document.getElementById("uploadAlert");
  alertEl.className = "alert info";
  alertEl.textContent = `Processing "${file.name}" — updating Data Info, EDA, 13 Models & Top 10 predictions...`;

  try {
    let data;
    if (USE_STATIC_ENGINE && window.TalentGuardClient) {
      data = await window.TalentGuardClient.uploadExcel(file);
    } else {
      const fd = new FormData();
      fd.append("file", file);
      const res = await fetch("/api/upload-excel", { method: "POST", body: fd });
      data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
    }
    handleUploadSuccess(data);
  } catch (err) {
    alertEl.className = "alert error";
    alertEl.textContent = err.message;
  }
}

async function handleUploadSuccess(data) {
  UPLOADED_RESULT = data;

  // Update active OVERVIEW dynamically with uploaded dataset's Data Info, EDA, 13 Models, and Benchmarks
  OVERVIEW.data_info = data.data_info;
  OVERVIEW.eda = data.eda;
  OVERVIEW.models_report = data.models_report;
  OVERVIEW.benchmarks = data.benchmarks;
  OVERVIEW.best_model_name = data.best_model_name;

  const alertEl = document.getElementById("uploadAlert");
  const missingNote =
    data.missing_columns_filled.length > 0
      ? ` (${data.missing_columns_filled.length} missing column(s) auto-filled with medians/modes)`
      : "";
  alertEl.className = "alert info";
  alertEl.textContent = `${data.retrain_note}${missingNote}`;

  document.getElementById("btnResetBaseline").classList.remove("hidden");
  document.getElementById("dfAttritionFilter").disabled = !data.data_info.has_attrition_col;
  if (!data.data_info.has_attrition_col) {
    document.getElementById("dfAttritionFilter").value = "All";
  }

  // Re-render KPIs, Data Info, all EDA charts, and all 13 Models table & charts
  renderAllFromOverview(data);

  // Reload paginated DataFrame from active uploaded dataset
  DF_PAGE = 1;
  await loadActiveDataFrame();

  // Render Top 10 summary & table
  document.getElementById("summaryScanned").textContent = `${data.total_employees} Employees Scanned`;
  document.getElementById("summaryHighRisk").textContent = `${data.high_risk_count} High Risk`;
  document.getElementById("summaryModRisk").textContent = `${data.moderate_risk_count} Moderate Risk`;
  document.getElementById("summaryAvgRetention").textContent = `Avg Retention: ${data.avg_retention_pct}%`;
  document.getElementById("top10Container").classList.remove("hidden");

  const tbody = document.getElementById("top10Tbody");
  tbody.innerHTML = data.top_10
    .map((emp) => {
      const badgeClass =
        emp.risk_tier === "High Risk" ? "badge-high" : emp.risk_tier === "Moderate Risk" ? "badge-mod" : "badge-low";
      return `
      <tr>
        <td><strong>#${emp.rank}</strong></td>
        <td><strong>${emp.employee_number}</strong></td>
        <td>${emp.department}</td>
        <td>${emp.job_role}</td>
        <td>$${emp.monthly_income.toLocaleString()}</td>
        <td>${emp.distance_from_home}</td>
        <td><span class="badge ${emp.over_time === "Yes" ? "badge-high" : "badge-low"}">${emp.over_time}</span></td>
        <td>${emp.years_at_company}</td>
        <td><span class="badge ${badgeClass}">${emp.attrition_risk_pct}% (${emp.risk_tier})</span></td>
        <td><strong>${emp.retention_pct}%</strong></td>
        <td><div class="reason-chips">${emp.top_reasons.map((r) => `<span class="reason-chip">${r}</span>`).join("")}</div></td>
        <td><button class="btn btn-sm btn-primary inspect-emp-btn" data-emp="${emp.employee_number}">Analyze in Tab 2 →</button></td>
      </tr>`;
    })
    .join("");

  tbody.querySelectorAll(".inspect-emp-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      loadEmployeeIntoTab2(btn.dataset.emp);
      switchTab("tab2");
    });
  });

  // Update Tab 2 form options, employee preset list, and re-run prediction with newly trained model
  buildTab2Form();
  const sel = document.getElementById("employeePresetSelect");
  sel.innerHTML =
    `<option value="">— Select an employee from ${data.filename} (${data.all_scored.length} total) —</option>` +
    data.all_scored
      .map(
        (e) =>
          `<option value="${e.employee_number}">#${e.rank} | Emp ${e.employee_number} — ${e.job_role} (Risk: ${e.attrition_risk_pct}%, Retention: ${e.retention_pct}%)</option>`
      )
      .join("");
  await runIndividualPrediction();
}

function loadEmployeeIntoTab2(empNum) {
  if (!UPLOADED_RESULT) return;
  const emp = UPLOADED_RESULT.all_scored.find((e) => String(e.employee_number) === String(empNum));
  if (!emp) return;
  document.getElementById("employeePresetSelect").value = String(empNum);
  setFormValues(emp.attributes);
  runIndividualPrediction();
}

function renderModelsTable(report) {
  document.getElementById("splitSummary").textContent = `${report.train_size} train / ${report.test_size} test`;
  const tbody = document.getElementById("modelsTbody");
  tbody.innerHTML = report.models
    .map((m, idx) => {
      const typeBadge = m.type === "Classification" ? "badge-cls" : "badge-reg";
      return `
      <tr class="${idx === 0 ? "best-row" : ""}">
        <td>${idx + 1}</td>
        <td>${m.model}${idx === 0 ? ' <span class="badge badge-info">Best</span>' : ""}</td>
        <td><span class="badge ${typeBadge}">${m.type}</span></td>
        <td>${(m.accuracy * 100).toFixed(2)}%</td>
        <td>${(m.precision * 100).toFixed(2)}%</td>
        <td>${(m.recall * 100).toFixed(2)}%</td>
        <td>${(m.specificity * 100).toFixed(2)}%</td>
        <td>${m.f1_score.toFixed(4)}</td>
        <td><strong>${m.roc_auc.toFixed(4)}</strong></td>
        <td>${m.r2_score.toFixed(4)}</td>
        <td>${m.mae.toFixed(4)}</td>
        <td>${m.rmse.toFixed(4)}</td>
      </tr>`;
    })
    .join("");

  const layoutBase = { margin: { t: 45, b: 95, l: 55, r: 20 }, font: { family: "Inter, sans-serif", size: 11 } };

  Plotly.newPlot(
    "chartModelBars",
    [
      {
        x: report.models.map((m) => m.model),
        y: report.models.map((m) => m.roc_auc),
        name: "ROC-AUC",
        type: "bar",
        marker: { color: "#2563eb" },
      },
      {
        x: report.models.map((m) => m.model),
        y: report.models.map((m) => m.f1_score),
        name: "F1 Score",
        type: "bar",
        marker: { color: "#059669" },
      },
    ],
    {
      ...layoutBase,
      title: "Model Comparison: ROC-AUC vs F1 Score (All 13 Models)",
      barmode: "group",
      xaxis: { tickangle: -32 },
      yaxis: { range: [0, 1.05] },
      legend: { orientation: "h", y: 1.12 },
    },
    { responsive: true }
  );

  const topRoc = report.models.slice(0, 6).map((m) => ({
    x: m.roc_curve.fpr,
    y: m.roc_curve.tpr,
    mode: "lines",
    name: `${m.model} (${m.roc_auc.toFixed(3)})`,
  }));
  topRoc.push({
    x: [0, 1],
    y: [0, 1],
    mode: "lines",
    name: "Random Baseline",
    line: { dash: "dash", color: "#94a3b8" },
  });
  Plotly.newPlot(
    "chartRocCurves",
    topRoc,
    {
      margin: { t: 45, b: 50, l: 55, r: 20 },
      title: "ROC Curves (Top 6 Models)",
      xaxis: { title: "False Positive Rate" },
      yaxis: { title: "True Positive Rate" },
      font: { family: "Inter, sans-serif", size: 11 },
      legend: { font: { size: 10 }, x: 0.42, y: 0.08 },
    },
    { responsive: true }
  );
}

function renderAllEDACharts(eda) {
  const db = eda.database_overview;
  const e8 = eda.essential_8;
  const cfg = { responsive: true };
  const font = { family: "Inter, sans-serif", size: 11 };

  Plotly.newPlot(
    "chartDbAttrition",
    [
      {
        labels: Object.keys(db.attrition_split),
        values: Object.values(db.attrition_split),
        type: "pie",
        hole: 0.55,
        marker: { colors: ["#059669", "#dc2626"] },
      },
    ],
    { title: "Database Attrition Split", margin: { t: 45, b: 20, l: 20, r: 20 }, font },
    cfg
  );

  Plotly.newPlot(
    "chartDbDept",
    [
      { x: db.department_breakdown.labels, y: db.department_breakdown.retained, name: "Retained", type: "bar", marker: { color: "#10b981" } },
      { x: db.department_breakdown.labels, y: db.department_breakdown.attrited, name: "Attrited", type: "bar", marker: { color: "#ef4444" } },
    ],
    { title: "Headcount & Attrition by Department", barmode: "stack", margin: { t: 45, b: 55, l: 45, r: 15 }, font },
    cfg
  );

  const corrs = db.correlations_with_attrition;
  Plotly.newPlot(
    "chartDbCorr",
    [
      {
        y: corrs.features,
        x: corrs.values,
        type: "bar",
        orientation: "h",
        marker: { color: corrs.values.map((v) => (v >= 0 ? "#dc2626" : "#2563eb")) },
      },
    ],
    { title: "Top Numerical Correlations with Attrition", margin: { t: 45, b: 40, l: 155, r: 15 }, font },
    cfg
  );

  Plotly.newPlot(
    "chartEss1DistanceRole",
    [
      { x: e8.distance_by_role_attrition.roles, y: e8.distance_by_role_attrition.yes_avg_distance, name: "Attrition: Yes", type: "bar", marker: { color: "#dc2626" } },
      { x: e8.distance_by_role_attrition.roles, y: e8.distance_by_role_attrition.no_avg_distance, name: "Attrition: No", type: "bar", marker: { color: "#2563eb" } },
    ],
    {
      title: "1. Avg Distance From Home by Job Role & Attrition",
      barmode: "group",
      margin: { t: 50, b: 105, l: 50, r: 15 },
      xaxis: { tickangle: -28 },
      yaxis: { title: "Avg Distance (km)" },
      font,
    },
    cfg
  );

  Plotly.newPlot(
    "chartEss2IncomeEdu",
    [
      { x: e8.income_by_education_attrition.education_levels, y: e8.income_by_education_attrition.yes_avg_income, name: "Attrition: Yes", type: "bar", marker: { color: "#dc2626" } },
      { x: e8.income_by_education_attrition.education_levels, y: e8.income_by_education_attrition.no_avg_income, name: "Attrition: No", type: "bar", marker: { color: "#059669" } },
    ],
    {
      title: "2. Avg Monthly Income by Education & Attrition",
      barmode: "group",
      margin: { t: 50, b: 70, l: 60, r: 15 },
      yaxis: { title: "Monthly Income ($)" },
      font,
    },
    cfg
  );

  const renderRateChart = (elId, title, stats, color) => {
    const maxVal = stats.attrition_rate.length ? Math.max(...stats.attrition_rate) : 10;
    Plotly.newPlot(
      elId,
      [
        {
          x: stats.labels,
          y: stats.attrition_rate,
          type: "bar",
          text: stats.attrition_rate.map((v) => `${v}%`),
          textposition: "outside",
          marker: { color },
        },
      ],
      {
        title,
        margin: { t: 50, b: 55, l: 50, r: 15 },
        yaxis: { title: "Attrition Rate (%)", range: [0, Math.max(10, maxVal * 1.25)] },
        font,
      },
      cfg
    );
  };

  renderRateChart("chartEss3Overtime", "3. OverTime vs Attrition Rate (%)", e8.overtime, ["#2563eb", "#dc2626"]);
  renderRateChart("chartEss4JobSat", "4. Job Satisfaction vs Attrition Rate (%)", e8.job_satisfaction, "#f59e0b");
  renderRateChart("chartEss5EnvSat", "5. Environment Satisfaction vs Attrition Rate (%)", e8.environment_satisfaction, "#8b5cf6");
  renderRateChart("chartEss6Wlb", "6. Work-Life Balance vs Attrition Rate (%)", e8.work_life_balance, "#06b6d4");
  renderRateChart("chartEss7Tenure", "7. Years At Company (1–2 Yr Window) vs Attrition (%)", e8.years_at_company, "#ef4444");
  renderRateChart("chartEss8Age", "8. Age Group vs Attrition Rate (%)", e8.age_distribution, "#3b82f6");
}

function buildTab2Form() {
  const defaults = OVERVIEW.benchmarks.defaults;
  const catOpts = OVERVIEW.benchmarks.categorical_options;
  const ordLabels = OVERVIEW.ordinal_labels;

  Object.entries(FORM_GROUPS).forEach(([containerId, fields]) => {
    const container = document.getElementById(containerId);
    container.innerHTML = fields
      .map((f) => {
        if (f.type === "select") {
          const opts = (catOpts[f.key] || [])
            .map((o) => `<option value="${o}">${o}</option>`)
            .join("");
          return `<div class="field"><label for="inp_${f.key}">${f.label}</label><select id="inp_${f.key}" data-key="${f.key}">${opts}</select></div>`;
        }
        if (f.type === "ordinal") {
          const map = ordLabels[f.key] || {};
          const opts = Object.entries(map)
            .map(([k, v]) => `<option value="${k}">${k} — ${v}</option>`)
            .join("");
          return `<div class="field"><label for="inp_${f.key}">${f.label}</label><select id="inp_${f.key}" data-key="${f.key}">${opts}</select></div>`;
        }
        return `<div class="field"><label for="inp_${f.key}">${f.label}</label><input type="number" id="inp_${f.key}" data-key="${f.key}" min="${f.min}" max="${f.max}" /></div>`;
      })
      .join("");
  });

  setFormValues(defaults);

  const formEl = document.getElementById("predictForm");
  formEl.removeEventListener("input", schedulePrediction);
  formEl.removeEventListener("change", schedulePrediction);
  formEl.addEventListener("input", schedulePrediction);
  formEl.addEventListener("change", schedulePrediction);

  document.getElementById("btnResetDefaults").onclick = () => {
    document.getElementById("employeePresetSelect").value = "";
    setFormValues(OVERVIEW.benchmarks.defaults);
    runIndividualPrediction();
  };
  document.getElementById("employeePresetSelect").onchange = (e) => {
    if (e.target.value) loadEmployeeIntoTab2(e.target.value);
  };
}

function setFormValues(vals) {
  Object.entries(vals).forEach(([k, v]) => {
    const el = document.getElementById(`inp_${k}`);
    if (el) el.value = v;
  });
}

function collectFormValues() {
  const payload = {};
  document.querySelectorAll("#predictForm [data-key]").forEach((el) => {
    const key = el.dataset.key;
    payload[key] = el.tagName === "INPUT" && el.type === "number" ? Number(el.value) : el.value;
    if (OVERVIEW.ordinal_labels[key]) payload[key] = Number(el.value);
  });
  return payload;
}

function schedulePrediction() {
  clearTimeout(PREDICT_DEBOUNCE);
  PREDICT_DEBOUNCE = setTimeout(runIndividualPrediction, 160);
}

async function runIndividualPrediction() {
  const attributes = collectFormValues();
  let data;
  if (USE_STATIC_ENGINE && window.TalentGuardClient) {
    data = await window.TalentGuardClient.predict(attributes);
  } else {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ attributes }),
    });
    data = await res.json();
  }
  renderSideForecast(data, attributes);
}

function renderSideForecast(data, attributes) {
  document.getElementById("sideRetentionPct").textContent = `${data.retention_pct}%`;
  document.getElementById("sideRiskPct").textContent = `${data.attrition_risk_pct}%`;

  const badge = document.getElementById("sideRiskBadge");
  badge.textContent = data.risk_tier;
  badge.className = `badge ${
    data.risk_tier === "High Risk" ? "badge-high" : data.risk_tier === "Moderate Risk" ? "badge-mod" : "badge-low"
  }`;

  Plotly.newPlot(
    "retentionGauge",
    [
      {
        type: "indicator",
        mode: "gauge+number",
        value: data.retention_pct,
        number: { suffix: "%", font: { size: 30, weight: 800 } },
        title: { text: `Workforce Retention (${data.model_used})`, font: { size: 12 } },
        gauge: {
          axis: { range: [0, 100] },
          bar: { color: data.retention_pct >= 70 ? "#059669" : data.retention_pct >= 45 ? "#d97706" : "#dc2626" },
          steps: [
            { range: [0, 45], color: "#fee2e2" },
            { range: [45, 70], color: "#fef3c7" },
            { range: [70, 100], color: "#d1fae5" },
          ],
        },
      },
    ],
    { margin: { t: 35, b: 10, l: 25, r: 25 }, font: { family: "Inter, sans-serif" } },
    { responsive: true }
  );

  document.getElementById("benchInputInc").textContent = `$${Number(attributes.MonthlyIncome || 0).toLocaleString()}`;
  document.getElementById("benchPeerInc").textContent = `$${Number(data.peer_median_income || 0).toLocaleString()}`;
  const diffEl = document.getElementById("benchDiffText");
  const gap = data.income_vs_peer_pct;
  diffEl.textContent =
    gap >= 0
      ? `+${gap}% above Level ${attributes.JobLevel} ${attributes.JobRole} median`
      : `${gap}% below Level ${attributes.JobLevel} ${attributes.JobRole} median`;
  diffEl.style.color = gap >= 0 ? "#059669" : "#dc2626";

  document.getElementById("riskReasonsList").innerHTML = data.risk_reasons
    .map(
      (r) => `
      <div class="reason-item sev-${r.severity}">
        <div class="reason-top">
          <span>${r.title}</span>
          <span class="badge ${r.severity === "High" ? "badge-high" : r.severity === "Medium" ? "badge-mod" : "badge-info"}">${r.severity}</span>
        </div>
        <div class="reason-detail">${r.detail}</div>
      </div>`
    )
    .join("");

  document.getElementById("protectiveList").innerHTML =
    data.protective_factors.length > 0
      ? data.protective_factors
          .map(
            (p) => `
        <div class="reason-item protective">
          <div class="reason-top"><span>${p.title}</span><span class="badge badge-low">Positive</span></div>
          <div class="reason-detail">${p.detail}</div>
        </div>`
          )
          .join("")
      : `<div class="reason-detail">No strong protective factors identified for this profile.</div>`;

  document.getElementById("actionsList").innerHTML = data.recommended_actions
    .map((a) => `<li>${a}</li>`)
    .join("");
}

function setupLandingUX() {
  const navLinksEl = document.getElementById("navLinks");
  const navToggle = document.getElementById("navToggle");

  if (navToggle && navLinksEl) {
    navToggle.addEventListener("click", () => {
      const open = navLinksEl.classList.toggle("open");
      navToggle.setAttribute("aria-expanded", String(open));
    });
  }

  const closeMobileMenu = () => {
    if (navLinksEl && navLinksEl.classList.contains("open")) {
      navLinksEl.classList.remove("open");
      if (navToggle) navToggle.setAttribute("aria-expanded", "false");
    }
  };

  document.querySelectorAll(".js-get-started").forEach((btn) => {
    btn.addEventListener("click", () => {
      closeMobileMenu();
      const target = document.getElementById("workspaceSection");
      if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  });

  document.querySelectorAll('a.nav-link, .hero-cta-group a[href^="#"], .footer-links a[href^="#"]').forEach((link) => {
    link.addEventListener("click", (e) => {
      const href = link.getAttribute("href");
      if (!href || !href.startsWith("#")) return;
      const target = document.querySelector(href);
      if (target) {
        e.preventDefault();
        closeMobileMenu();
        target.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    });
  });

  const revealEls = document.querySelectorAll(".reveal-on-scroll");
  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.14, rootMargin: "0px 0px -30px 0px" }
    );
    revealEls.forEach((el) => observer.observe(el));
  } else {
    revealEls.forEach((el) => el.classList.add("is-visible"));
  }
}

window.addEventListener("DOMContentLoaded", () => {
  setupLandingUX();
  init();
});
