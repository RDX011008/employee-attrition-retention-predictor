/* TalentGuard Frontend Controller */

let OVERVIEW = null;
let UPLOADED_RESULT = null;
let DF_PAGE = 1;
let PREDICT_DEBOUNCE = null;
let LOADER_TIMER = null;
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

/* ==================== ANIMATED TRAINING LOADER ==================== */
function showTrainingLoader(filename) {
  clearInterval(LOADER_TIMER);
  const loader = document.getElementById("trainingLoader");
  const alertEl = document.getElementById("uploadAlert");
  alertEl.classList.add("hidden");
  loader.classList.remove("hidden");
  document.getElementById("loaderTitle").textContent = `Analyzing "${filename}"`;
  updateTrainingProgress({ stage: 1, progress: 8, label: "Opening spreadsheet and verifying columns..." });

  // Smooth simulated steps when server API handles heavy training asynchronously
  if (!USE_STATIC_ENGINE) {
    const simulated = [
      { stage: 1, progress: 22, label: "Validating employee columns and normalizing labels..." },
      { stage: 2, progress: 40, label: "Recomputing Data Info & interactive EDA charts..." },
      { stage: 3, progress: 58, label: "Training Logistic Regression, Random Forest & XGBoost..." },
      { stage: 3, progress: 74, label: "Benchmarking SVC, Extra Trees, GBDT, Ridge & KNN..." },
      { stage: 4, progress: 88, label: "Ranking Top 10 flight risks & generating reasons..." },
    ];
    let stepIdx = 0;
    LOADER_TIMER = setInterval(() => {
      if (stepIdx < simulated.length) {
        updateTrainingProgress(simulated[stepIdx]);
        stepIdx++;
      }
    }, 650);
  }
}

function updateTrainingProgress({ stage = 1, progress = 15, label = "Working..." }) {
  document.getElementById("loaderPct").textContent = `${progress}%`;
  document.getElementById("loaderProgressBar").style.width = `${progress}%`;
  document.getElementById("loaderStatus").textContent = label;
  document.querySelectorAll("#trainingLoader .loader-stage").forEach((el) => {
    const st = Number(el.dataset.stage);
    el.classList.toggle("done", st < stage);
    el.classList.toggle("active", st === stage);
  });
}

function hideTrainingLoader(success = true) {
  clearInterval(LOADER_TIMER);
  const loader = document.getElementById("trainingLoader");
  if (success) {
    updateTrainingProgress({ stage: 5, progress: 100, label: "All models, charts & Top 10 rankings updated!" });
    setTimeout(() => loader.classList.add("hidden"), 420);
  } else {
    loader.classList.add("hidden");
  }
}

/* ==================== RENDER OVERVIEW & KPIs ==================== */
function renderAllFromOverview(uploadMeta = null) {
  renderKPIs(uploadMeta);
  renderDataInfo(OVERVIEW.data_info);
  renderModelsTable(OVERVIEW.models_report);
  renderAllEDACharts(OVERVIEW.eda, OVERVIEW.data_info);
}

function renderKPIs(uploadMeta = null) {
  const info = OVERVIEW.data_info;
  const best = OVERVIEW.models_report.models[0];
  document.getElementById("kpiTotalRows").textContent = `${info.rows.toLocaleString()} Employees`;
  document.getElementById("kpiColsCount").textContent = `${info.columns} attributes`;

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
    document.getElementById("kpiAttrSplit").textContent = `${yesP} High-Risk vs ${noP} Retained`;
  }

  document.getElementById("kpiBestModel").textContent = best.model;
  document.getElementById("kpiBestAuc").textContent = `ROC-AUC ${best.roc_auc.toFixed(4)} | F1 ${best.f1_score.toFixed(4)}`;

  if (uploadMeta) {
    document.getElementById("kpiUploadCount").textContent = uploadMeta.filename;
    document.getElementById("kpiUploadSub").textContent = uploadMeta.retrained
      ? `Retrained all 13 models | Avg Retention ${uploadMeta.avg_retention_pct}%`
      : `Scored sheet | Avg Retention ${uploadMeta.avg_retention_pct}%`;
    document.getElementById("activeDatasetBadge").textContent = `${uploadMeta.filename} (${info.rows.toLocaleString()} rows)`;
  } else {
    document.getElementById("kpiUploadCount").textContent = `Baseline (${info.rows.toLocaleString()})`;
    document.getElementById("kpiUploadSub").textContent = "Upload a sheet to retrain & refresh";
    document.getElementById("activeDatasetBadge").textContent = `Company Baseline Dataset (${info.rows.toLocaleString()} rows)`;
  }
}

function renderDataInfo(info) {
  document.getElementById("infoShapeBadge").textContent = `${info.rows.toLocaleString()} rows × ${info.columns} cols`;
  document.getElementById("infoMiniGrid").innerHTML = `
    <div class="info-mini-item"><span>Missing Values</span><strong>${info.missing_values.toLocaleString()}</strong></div>
    <div class="info-mini-item"><span>Duplicate Rows</span><strong>${info.duplicate_rows.toLocaleString()}</strong></div>
    <div class="info-mini-item"><span>Retention Rate</span><strong>${info.has_attrition_col ? info.retention_rate_pct + "%" : "Predicted"}</strong></div>
  `;
  const tbody = document.getElementById("dataInfoTbody");
  tbody.innerHTML = info.columns_info
    .map(
      (c) => `
      <tr>
        <td><strong>${c.column}</strong>${c.is_constant ? ' <span class="badge badge-mod">const</span>' : ""}</td>
        <td><code>${c.dtype}</code></td>
        <td>${c.non_null.toLocaleString()}</td>
        <td>${c.unique.toLocaleString()}</td>
        <td>${c.mean_or_mode}</td>
      </tr>`
    )
    .join("");
}

/* ==================== DATAFRAME EXPLORER ==================== */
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
  renderTableFrame(
    data.columns,
    data.rows,
    `Page ${data.page.toLocaleString()} of ${maxPage.toLocaleString()} (${data.total.toLocaleString()} rows)`
  );
}

function renderTableFrame(columns, rows, pageText) {
  document.getElementById("dfThead").innerHTML = `<tr>${columns.map((c) => `<th>${c}</th>`).join("")}</tr>`;
  document.getElementById("dfTbody").innerHTML = rows
    .map((r) => `<tr>${columns.map((c) => `<td>${r[c] ?? ""}</td>`).join("")}</tr>`)
    .join("");
  document.getElementById("dfPageInfo").textContent = pageText;
}

/* ==================== UPLOAD & SAMPLE ACTIONS ==================== */
function setupUploadEvents() {
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("excelInput");
  const browseBtn = document.getElementById("btnBrowse");

  browseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });
  dropZone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => {
    if (e.target.files[0]) {
      uploadExcelFile(e.target.files[0]);
      e.target.value = "";
    }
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
    showTrainingLoader("sample_employees.xlsx");
    const alertEl = document.getElementById("uploadAlert");
    try {
      let data;
      if (USE_STATIC_ENGINE && window.TalentGuardClient) {
        data = await window.TalentGuardClient.analyzeSampleExcel(updateTrainingProgress);
      } else {
        const res = await fetch("/api/analyze-sample-excel", { method: "POST" });
        data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Sample analysis failed");
      }
      hideTrainingLoader(true);
      await handleUploadSuccess(data);
    } catch (err) {
      hideTrainingLoader(false);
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
      '<option value="">— Upload or run Sample Excel in Tab 1 to load employees —</option>';
    renderAllFromOverview(null);
    buildTab2Form();
    await loadActiveDataFrame();
    await runIndividualPrediction();
  });
}

async function uploadExcelFile(file) {
  showTrainingLoader(file.name);
  const alertEl = document.getElementById("uploadAlert");
  try {
    let data;
    if (USE_STATIC_ENGINE && window.TalentGuardClient) {
      data = await window.TalentGuardClient.uploadExcel(file, updateTrainingProgress);
    } else {
      const fd = new FormData();
      fd.append("file", file);
      const res = await fetch("/api/upload-excel", { method: "POST", body: fd });
      data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
    }
    hideTrainingLoader(true);
    await handleUploadSuccess(data);
  } catch (err) {
    hideTrainingLoader(false);
    alertEl.className = "alert error";
    alertEl.textContent = err.message;
  }
}

async function handleUploadSuccess(data) {
  UPLOADED_RESULT = data;

  OVERVIEW.data_info = data.data_info;
  OVERVIEW.eda = data.eda;
  OVERVIEW.models_report = data.models_report;
  OVERVIEW.benchmarks = data.benchmarks;
  OVERVIEW.best_model_name = data.best_model_name;

  const alertEl = document.getElementById("uploadAlert");
  const missingNote =
    data.missing_columns_filled.length > 0
      ? ` (${data.missing_columns_filled.length} missing column(s) filled with medians/modes)`
      : "";
  alertEl.className = "alert info";
  alertEl.textContent = `${data.retrain_note}${missingNote}`;

  document.getElementById("btnResetBaseline").classList.remove("hidden");
  document.getElementById("dfAttritionFilter").disabled = !data.data_info.has_attrition_col;
  if (!data.data_info.has_attrition_col) {
    document.getElementById("dfAttritionFilter").value = "All";
  }

  renderAllFromOverview(data);

  DF_PAGE = 1;
  await loadActiveDataFrame();

  document.getElementById("summaryScanned").textContent = `${data.total_employees.toLocaleString()} Employees Scanned`;
  document.getElementById("summaryHighRisk").textContent = `${data.high_risk_count.toLocaleString()} High Risk`;
  document.getElementById("summaryModRisk").textContent = `${data.moderate_risk_count.toLocaleString()} Moderate Risk`;
  document.getElementById("summaryAvgRetention").textContent = `Avg Retention: ${data.avg_retention_pct}%`;
  document.getElementById("top10Container").classList.remove("hidden");

  const tbody = document.getElementById("top10Tbody");
  tbody.innerHTML = data.top_10
    .map((emp) => {
      const badgeClass =
        emp.risk_tier === "High Risk" ? "badge-high" : emp.risk_tier === "Moderate Risk" ? "badge-mod" : "badge-low";
      return `
      <tr data-emp-rank="${emp.rank}" data-emp-num="${emp.employee_number}">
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

  const top10HoverEl = document.getElementById("top10HoverInsight");
  tbody.querySelectorAll("tr").forEach((tr, idx) => {
    const emp = data.top_10[idx];
    tr.addEventListener("mouseenter", () => {
      top10HoverEl.classList.add("active-hover");
      top10HoverEl.innerHTML = `<span class="insight-tag">#${emp.rank} Emp ${emp.employee_number}</span>
        <span><strong>${emp.job_role}</strong> (${emp.department}) earns $${emp.monthly_income.toLocaleString()}/mo, commutes ${emp.distance_from_home} km, OverTime: <strong>${emp.over_time}</strong> &rarr; <strong>${emp.attrition_risk_pct}% leave risk</strong> driven by ${emp.top_reasons.join(", ")}.</span>`;
    });
  });

  tbody.querySelectorAll(".inspect-emp-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      loadEmployeeIntoTab2(btn.dataset.emp);
      switchTab("tab2");
    });
  });

  buildTab2Form();
  const sel = document.getElementById("employeePresetSelect");
  sel.innerHTML =
    `<option value="">— Quick-load from Top ${data.all_scored.length} highest-risk (${data.total_employees.toLocaleString()} total in ${data.filename}) —</option>` +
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

/* ==================== CURSOR INFERENCE HELPER ==================== */
function setCursorBox(boxId, tagText, message, active = true) {
  const box = document.getElementById(boxId);
  if (!box) return;
  box.classList.toggle("has-hover", active);
  box.innerHTML = `<span class="cursor-pill">${tagText}</span><span>${message}</span>`;
}

function attachHoverInference(plotId, boxId, defaultMsg, resolver) {
  const el = document.getElementById(plotId);
  if (!el) return;
  if (typeof el.removeAllListeners === "function") {
    el.removeAllListeners("plotly_hover");
  }
  el.on("plotly_hover", (ev) => {
    if (!ev || !ev.points || !ev.points.length) return;
    const msg = resolver(ev.points[0]);
    if (msg) setCursorBox(boxId, "Insight", msg, true);
  });
  setCursorBox(boxId, "Cursor", defaultMsg, false);
}

/* ==================== 13 MODELS TABLE & CHARTS ==================== */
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

  const modelHoverEl = document.getElementById("modelsHoverInsight");
  tbody.querySelectorAll("tr").forEach((tr, idx) => {
    const m = report.models[idx];
    tr.addEventListener("mouseenter", () => {
      modelHoverEl.classList.add("active-hover");
      const catchNote =
        m.recall >= 0.6
          ? `catches ${(m.recall * 100).toFixed(1)}% of actual leavers (high recall)`
          : `is conservative on alerts (${(m.precision * 100).toFixed(1)}% precision, ${(m.specificity * 100).toFixed(1)}% specificity)`;
      modelHoverEl.innerHTML = `<span class="insight-tag">Rank #${idx + 1}</span>
        <span><strong>${m.model}</strong> ranks #${idx + 1} with <strong>${m.roc_auc.toFixed(4)} ROC-AUC</strong> (${(m.accuracy * 100).toFixed(2)}% accuracy, ${m.rmse.toFixed(4)} RMSE) — it ${catchNote}.</span>`;
    });
  });

  const layoutBase = { margin: { t: 42, b: 95, l: 52, r: 16 }, font: { family: "Inter, sans-serif", size: 11 } };

  Plotly.newPlot(
    "chartModelBars",
    [
      {
        x: report.models.map((m) => m.model),
        y: report.models.map((m) => m.roc_auc),
        name: "ROC-AUC",
        type: "bar",
        marker: { color: "#2563eb" },
        hovertemplate: "<b>%{x}</b><br>ROC-AUC: %{y:.4f}<extra></extra>",
      },
      {
        x: report.models.map((m) => m.model),
        y: report.models.map((m) => m.f1_score),
        name: "F1 Score",
        type: "bar",
        marker: { color: "#059669" },
        hovertemplate: "<b>%{x}</b><br>F1 Score: %{y:.4f}<extra></extra>",
      },
    ],
    {
      ...layoutBase,
      title: "ROC-AUC vs F1 Score (All 13 Models)",
      barmode: "group",
      xaxis: { tickangle: -32, automargin: true },
      yaxis: { range: [0, 1.05] },
      legend: { orientation: "h", y: 1.12 },
    },
    { responsive: true, displayModeBar: false }
  );

  attachHoverInference(
    "chartModelBars",
    "hoverModelBars",
    "Hover any model bar to compare ranking, ROC-AUC, and F1 score.",
    (pt) => {
      const idx = pt.pointIndex;
      const m = report.models[idx];
      if (!m) return null;
      return `<strong>#${idx + 1} ${m.model}</strong> (${m.type}): ROC-AUC is <strong>${m.roc_auc.toFixed(4)}</strong>, F1 is <strong>${m.f1_score.toFixed(4)}</strong>, catching ${(m.recall * 100).toFixed(1)}% of leavers cleanly.`;
    }
  );

  const topRoc = report.models.slice(0, 6).map((m) => ({
    x: m.roc_curve.fpr,
    y: m.roc_curve.tpr,
    mode: "lines",
    name: `${m.model} (${m.roc_auc.toFixed(3)})`,
    hovertemplate: `<b>${m.model}</b><br>FPR: %{x:.2f} | TPR: %{y:.2f}<extra></extra>`,
  }));
  topRoc.push({
    x: [0, 1],
    y: [0, 1],
    mode: "lines",
    name: "Random Guess",
    line: { dash: "dash", color: "#94a3b8" },
  });
  Plotly.newPlot(
    "chartRocCurves",
    topRoc,
    {
      margin: { t: 42, b: 50, l: 55, r: 16 },
      title: "ROC Curves (Top 6 Models)",
      xaxis: { title: "False Positive Rate" },
      yaxis: { title: "True Positive Rate" },
      font: { family: "Inter, sans-serif", size: 11 },
      legend: { font: { size: 10 }, x: 0.42, y: 0.08 },
    },
    { responsive: true, displayModeBar: false }
  );

  attachHoverInference(
    "chartRocCurves",
    "hoverRocCurves",
    "Point anywhere on a curve to check its true-positive vs false-alarm trade-off.",
    (pt) => `<strong>${pt.data.name}</strong>: at ${(pt.x * 100).toFixed(0)}% false alarms, this model flags <strong>${(pt.y * 100).toFixed(0)}%</strong> of real leavers.`
  );
}

/* ==================== DYNAMIC EDA STORYTELLER & CHARTS ==================== */
function _topRate(stats) {
  if (!stats || !stats.labels || !stats.labels.length) return null;
  let maxI = 0;
  let minI = 0;
  for (let i = 1; i < stats.labels.length; i++) {
    if (stats.attrition_rate[i] > stats.attrition_rate[maxI]) maxI = i;
    if (stats.attrition_rate[i] < stats.attrition_rate[minI]) minI = i;
  }
  return {
    topLabel: stats.labels[maxI],
    topRate: stats.attrition_rate[maxI],
    topCount: stats.attrited[maxI],
    topTotal: stats.total[maxI],
    lowLabel: stats.labels[minI],
    lowRate: stats.attrition_rate[minI],
  };
}

function renderEdaSpotlightsAndStories(eda, info) {
  const db = eda.database_overview;
  const e8 = eda.essential_8;
  const split = db.attrition_split;
  const yesN = split["Attrited (Yes)"] || 0;
  const noN = split["Retained (No)"] || 0;
  const totalN = yesN + noN || info.rows || 1;
  const overallRate = Number(((yesN / totalN) * 100).toFixed(2));

  // Overtime stats
  const otYesIdx = e8.overtime.labels.findIndex((l) => l.toLowerCase() === "yes");
  const otNoIdx = e8.overtime.labels.findIndex((l) => l.toLowerCase() === "no");
  const otYesRate = otYesIdx >= 0 ? e8.overtime.attrition_rate[otYesIdx] : 0;
  const otNoRate = otNoIdx >= 0 ? e8.overtime.attrition_rate[otNoIdx] : 0;
  const otMult = otNoRate > 0 ? (otYesRate / otNoRate).toFixed(1) : "—";

  const deptTop = _topRate(db.department_breakdown);
  const tenureTop = _topRate(e8.years_at_company);
  const jobSatTop = _topRate(e8.job_satisfaction);
  const envSatTop = _topRate(e8.environment_satisfaction);
  const wlbTop = _topRate(e8.work_life_balance);
  const ageTop = _topRate(e8.age_distribution);

  // Commute peak role gap
  const dRoles = e8.distance_by_role_attrition;
  let bigGapRole = "—";
  let bigGapKm = 0;
  for (let i = 0; i < (dRoles.roles || []).length; i++) {
    const gap = dRoles.yes_avg_distance[i] - dRoles.no_avg_distance[i];
    if (gap > bigGapKm) {
      bigGapKm = gap;
      bigGapRole = dRoles.roles[i];
    }
  }

  // Pay vs Edu max gap
  const eduInc = e8.income_by_education_attrition;
  let payGapLvl = "—";
  let payGapUsd = 0;
  for (let i = 0; i < (eduInc.education_levels || []).length; i++) {
    const gap = eduInc.no_avg_income[i] - eduInc.yes_avg_income[i];
    if (gap > payGapUsd) {
      payGapUsd = gap;
      payGapLvl = eduInc.education_levels[i];
    }
  }

  // 4 Top Spotlight Cards
  document.getElementById("edaSpotlightGrid").innerHTML = `
    <div class="spotlight-card spot-danger">
      <span class="spotlight-label">Overtime Shock</span>
      <strong class="spotlight-value">${otYesRate}% vs ${otNoRate}%</strong>
      <p class="spotlight-note">Staff working overtime leave at <strong>${otMult}x</strong> the rate of regular-hour staff.</p>
    </div>
    <div class="spotlight-card spot-warn">
      <span class="spotlight-label">Peak Turnover Dept</span>
      <strong class="spotlight-value">${deptTop ? deptTop.topLabel : "—"}</strong>
      <p class="spotlight-note">${deptTop ? `${deptTop.topRate}% leave rate (${deptTop.topCount} of ${deptTop.topTotal} staff).` : "No department data"}</p>
    </div>
    <div class="spotlight-card">
      <span class="spotlight-label">Riskiest Tenure Band</span>
      <strong class="spotlight-value">${tenureTop ? tenureTop.topLabel : "—"}</strong>
      <p class="spotlight-note">${tenureTop ? `${tenureTop.topRate}% attrition vs ${tenureTop.lowRate}% in ${tenureTop.lowLabel}.` : "—"}</p>
    </div>
    <div class="spotlight-card spot-cyan">
      <span class="spotlight-label">Pay &amp; Commute Gap</span>
      <strong class="spotlight-value">$${Math.round(payGapUsd).toLocaleString()} / +${bigGapKm.toFixed(1)} km</strong>
      <p class="spotlight-note">Leavers in ${payGapLvl} earn less, and ${bigGapRole} leavers commute farther.</p>
    </div>
  `;

  // Per-chart Story Takeaways (update dynamically on every dataset upload!)
  document.getElementById("storyDbAttrition").textContent =
    `${yesN.toLocaleString()} of ${totalN.toLocaleString()} people (${overallRate}%) left—keeping a clear holdout signal above ${noN.toLocaleString()} stayers.`;

  if (deptTop) {
    document.getElementById("storyDbDept").textContent =
      `${deptTop.topLabel} leads attrition at ${deptTop.topRate}%, while ${deptTop.lowLabel} stays lowest at ${deptTop.lowRate}%.`;
  }

  const corrs = db.correlations_with_attrition;
  if (corrs.features.length) {
    const posFeat = corrs.features[corrs.features.length - 1];
    const posVal = corrs.values[corrs.values.length - 1];
    const negFeat = corrs.features[0];
    const negVal = corrs.values[0];
    document.getElementById("storyDbCorr").textContent =
      `${negFeat} (${negVal}) protects retention most strongly, while ${posFeat} (+${posVal}) pulls risk upward.`;
  }

  if (dRoles.roles.length) {
    document.getElementById("storyEss1").textContent =
      `${dRoles.roles[0]} leavers travel the farthest avg commute (${dRoles.yes_avg_distance[0]} km vs ${dRoles.no_avg_distance[0]} km for stayers).`;
  }

  if (eduInc.education_levels.length) {
    document.getElementById("storyEss2").textContent =
      payGapUsd > 0
        ? `Largest pay gap sits in "${payGapLvl}", where leavers earned $${Math.round(payGapUsd).toLocaleString()}/mo less than stayers.`
        : `Across education tiers, pay aligns fairly evenly between leavers and stayers in this sheet.`;
  }

  document.getElementById("storyEss3").textContent =
    `Overtime = Yes triggers ${otYesRate}% attrition vs ${otNoRate}% without overtime (${otMult}x risk).`;

  if (jobSatTop) {
    document.getElementById("storyEss4").textContent =
      `"${jobSatTop.topLabel}" shows the highest exit rate (${jobSatTop.topRate}%), vs ${jobSatTop.lowRate}% for "${jobSatTop.lowLabel}".`;
  }
  if (envSatTop) {
    document.getElementById("storyEss5").textContent =
      `Workplace friction spikes exits to ${envSatTop.topRate}% in "${envSatTop.topLabel}" vs ${envSatTop.lowRate}% in "${envSatTop.lowLabel}".`;
  }
  if (wlbTop) {
    document.getElementById("storyEss6").textContent =
      `Employees reporting "${wlbTop.topLabel}" leave at ${wlbTop.topRate}% compared to ${wlbTop.lowRate}% in "${wlbTop.lowLabel}".`;
  }
  if (tenureTop) {
    document.getElementById("storyEss7").textContent =
      `Early tenure hurts most: "${tenureTop.topLabel}" turns over at ${tenureTop.topRate}% (${tenureTop.topCount} exits).`;
  }
  if (ageTop) {
    document.getElementById("storyEss8").textContent =
      `Ages ${ageTop.topLabel} lead turnover at ${ageTop.topRate}%, cooling down to ${ageTop.lowRate}% in ${ageTop.lowLabel}.`;
  }

  return overallRate;
}

function renderAllEDACharts(eda, info) {
  const db = eda.database_overview;
  const e8 = eda.essential_8;
  const cfg = { responsive: true, displayModeBar: false };
  const font = { family: "Inter, sans-serif", size: 11 };
  const overallRate = renderEdaSpotlightsAndStories(eda, info);

  const splitLabels = Object.keys(db.attrition_split);
  const splitVals = Object.values(db.attrition_split);
  const splitTotal = splitVals.reduce((a, b) => a + b, 0) || 1;
  Plotly.newPlot(
    "chartDbAttrition",
    [
      {
        labels: splitLabels,
        values: splitVals,
        type: "pie",
        hole: 0.56,
        marker: { colors: ["#059669", "#dc2626"] },
        hovertemplate: "<b>%{label}</b><br>Count: %{value:,} (%{percent})<extra></extra>",
      },
    ],
    { title: "Attrition Split", margin: { t: 40, b: 18, l: 16, r: 16 }, font },
    cfg
  );
  attachHoverInference(
    "chartDbAttrition",
    "hoverDbAttrition",
    "Point at Retained or Attrited slices to compare shares.",
    (pt) => {
      const share = ((pt.v / splitTotal) * 100).toFixed(1);
      return `<strong>${pt.label}</strong>: ${pt.v.toLocaleString()} employees (<strong>${share}%</strong> of the ${splitTotal.toLocaleString()}-person workforce).`;
    }
  );

  const dept = db.department_breakdown;
  Plotly.newPlot(
    "chartDbDept",
    [
      {
        x: dept.labels,
        y: dept.retained,
        name: "Retained",
        type: "bar",
        marker: { color: "#10b981" },
        hovertemplate: "<b>%{x}</b><br>Retained: %{y:,}<extra></extra>",
      },
      {
        x: dept.labels,
        y: dept.attrited,
        name: "Attrited",
        type: "bar",
        marker: { color: "#ef4444" },
        hovertemplate: "<b>%{x}</b><br>Attrited: %{y:,}<extra></extra>",
      },
    ],
    {
      title: "Headcount & Exits by Department",
      barmode: "stack",
      margin: { t: 40, b: 55, l: 45, r: 12 },
      xaxis: { automargin: true },
      font,
    },
    cfg
  );
  attachHoverInference(
    "chartDbDept",
    "hoverDbDept",
    "Point at any department bar to check its exact attrition %.",
    (pt) => {
      const i = pt.pointIndex;
      const diff = (dept.attrition_rate[i] - overallRate).toFixed(1);
      const cmp = Number(diff) >= 0 ? `+${diff} pts above` : `${Math.abs(Number(diff))} pts below`;
      return `<strong>${dept.labels[i]}</strong>: ${dept.attrited[i]} left out of ${dept.total[i]} (<strong>${dept.attrition_rate[i]}% rate</strong> — ${cmp} the ${overallRate}% company average).`;
    }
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
        hovertemplate: "<b>%{y}</b><br>Correlation: %{x:.4f}<extra></extra>",
      },
    ],
    {
      title: "Top Numerical Signals",
      margin: { t: 40, b: 36, l: 145, r: 12 },
      xaxis: { automargin: true },
      yaxis: { automargin: true },
      font,
    },
    cfg
  );
  attachHoverInference(
    "chartDbCorr",
    "hoverDbCorr",
    "Point at any bar to see whether it raises or lowers exit odds.",
    (pt) => {
      const v = Number(pt.x);
      const dir = v >= 0 ? "higher values go with MORE exits" : "higher values go with HIGHER retention";
      return `<strong>${pt.y}</strong> (r = ${v > 0 ? "+" : ""}${v.toFixed(3)}): ${dir}.`;
    }
  );

  const dist = e8.distance_by_role_attrition;
  Plotly.newPlot(
    "chartEss1DistanceRole",
    [
      {
        x: dist.roles,
        y: dist.yes_avg_distance,
        name: "Left (Yes)",
        type: "bar",
        marker: { color: "#dc2626" },
        hovertemplate: "<b>%{x}</b><br>Leavers Avg Distance: %{y} km<extra></extra>",
      },
      {
        x: dist.roles,
        y: dist.no_avg_distance,
        name: "Stayed (No)",
        type: "bar",
        marker: { color: "#2563eb" },
        hovertemplate: "<b>%{x}</b><br>Stayers Avg Distance: %{y} km<extra></extra>",
      },
    ],
    {
      title: "1. Avg Commute Distance by Role & Attrition",
      barmode: "group",
      margin: { t: 42, b: 95, l: 48, r: 12 },
      xaxis: { tickangle: -28, automargin: true },
      yaxis: { title: "Avg Distance (km)" },
      font,
    },
    cfg
  );
  attachHoverInference(
    "chartEss1DistanceRole",
    "hoverEss1DistanceRole",
    "Hover any job role bar to compare travel distance for leavers vs stayers.",
    (pt) => {
      const i = pt.pointIndex;
      const gap = (dist.yes_avg_distance[i] - dist.no_avg_distance[i]).toFixed(1);
      const note = Number(gap) > 0 ? `+${gap} km longer commute among leavers` : `${Math.abs(Number(gap))} km shorter commute among leavers`;
      return `<strong>${dist.roles[i]}</strong>: Leavers averaged <strong>${dist.yes_avg_distance[i]} km</strong> vs <strong>${dist.no_avg_distance[i]} km</strong> for stayers (${note}).`;
    }
  );

  const inc = e8.income_by_education_attrition;
  Plotly.newPlot(
    "chartEss2IncomeEdu",
    [
      {
        x: inc.education_levels,
        y: inc.yes_avg_income,
        name: "Left (Yes)",
        type: "bar",
        marker: { color: "#dc2626" },
        hovertemplate: "<b>%{x}</b><br>Leavers Avg Pay: $%{y:,.0f}<extra></extra>",
      },
      {
        x: inc.education_levels,
        y: inc.no_avg_income,
        name: "Stayed (No)",
        type: "bar",
        marker: { color: "#059669" },
        hovertemplate: "<b>%{x}</b><br>Stayers Avg Pay: $%{y:,.0f}<extra></extra>",
      },
    ],
    {
      title: "2. Avg Monthly Income by Education & Attrition",
      barmode: "group",
      margin: { t: 42, b: 64, l: 58, r: 12 },
      xaxis: { automargin: true },
      yaxis: { title: "Monthly Income ($)" },
      font,
    },
    cfg
  );
  attachHoverInference(
    "chartEss2IncomeEdu",
    "hoverEss2IncomeEdu",
    "Hover any education group to read the monthly pay gap.",
    (pt) => {
      const i = pt.pointIndex;
      const diff = Math.round(inc.no_avg_income[i] - inc.yes_avg_income[i]);
      const gapText = diff >= 0 ? `stayers earned <strong>$${diff.toLocaleString()}/mo more</strong>` : `leavers earned $${Math.abs(diff).toLocaleString()}/mo more`;
      return `<strong>${inc.education_levels[i]}</strong>: Leavers averaged $${Math.round(inc.yes_avg_income[i]).toLocaleString()} vs $${Math.round(inc.no_avg_income[i]).toLocaleString()} for stayers — ${gapText}.`;
    }
  );

  const renderRateChart = (elId, boxId, defaultMsg, title, stats, color, noun) => {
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
          hovertemplate: "<b>%{x}</b><br>Attrition Rate: %{y}%<extra></extra>",
        },
      ],
      {
        title,
        margin: { t: 42, b: 52, l: 48, r: 12 },
        xaxis: { automargin: true },
        yaxis: { title: "Attrition Rate (%)", range: [0, Math.max(12, maxVal * 1.25)] },
        font,
      },
      cfg
    );

    attachHoverInference(elId, boxId, defaultMsg, (pt) => {
      const i = pt.pointIndex;
      const rate = stats.attrition_rate[i];
      const mult = overallRate > 0 ? (rate / overallRate).toFixed(1) : "1.0";
      const rel = rate >= overallRate ? `${mult}x the company average` : `below the ${overallRate}% company average`;
      return `<strong>${noun}: ${stats.labels[i]}</strong> — <strong>${stats.attrited[i]}</strong> of <strong>${stats.total[i]}</strong> staff left (<strong>${rate}% rate</strong>, ${rel}).`;
    });
  };

  renderRateChart("chartEss3Overtime", "hoverEss3Overtime", "Hover Yes or No to compare churn rates.", "3. OverTime vs Attrition Rate (%)", e8.overtime, ["#2563eb", "#dc2626"], "OverTime");
  renderRateChart("chartEss4JobSat", "hoverEss4JobSat", "Hover any satisfaction level to see exit share.", "4. Job Satisfaction vs Attrition (%)", e8.job_satisfaction, "#f59e0b", "Job Satisfaction");
  renderRateChart("chartEss5EnvSat", "hoverEss5EnvSat", "Hover any environment level to inspect turnover.", "5. Environment Satisfaction vs Attrition (%)", e8.environment_satisfaction, "#8b5cf6", "Environment");
  renderRateChart("chartEss6Wlb", "hoverEss6Wlb", "Hover any balance rating to check leave risk.", "6. Work-Life Balance vs Attrition (%)", e8.work_life_balance, "#06b6d4", "Work-Life");
  renderRateChart("chartEss7Tenure", "hoverEss7Tenure", "Hover any tenure bucket to compare exit rates.", "7. Tenure Window vs Attrition (%)", e8.years_at_company, "#ef4444", "Tenure");
  renderRateChart("chartEss8Age", "hoverEss8Age", "Hover any age bracket to compare against baseline.", "8. Age Group vs Attrition (%)", e8.age_distribution, "#3b82f6", "Age Bracket");
}

/* ==================== TAB 2 REAL-TIME SIMULATOR ==================== */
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
  PREDICT_DEBOUNCE = setTimeout(runIndividualPrediction, 90);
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
  document.getElementById("sideModelTag").textContent = `Active Model: ${data.model_used}`;

  const badge = document.getElementById("sideRiskBadge");
  badge.textContent = data.risk_tier;
  badge.className = `badge ${
    data.risk_tier === "High Risk" ? "badge-high" : data.risk_tier === "Moderate Risk" ? "badge-mod" : "badge-low"
  }`;

  Plotly.react(
    "retentionGauge",
    [
      {
        type: "indicator",
        mode: "gauge+number",
        value: data.retention_pct,
        number: { suffix: "%", valueformat: ".1f", font: { size: 30, weight: 800 } },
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
    { margin: { t: 22, b: 10, l: 34, r: 34 }, font: { family: "Plus Jakarta Sans, Inter, sans-serif" } },
    { responsive: true, displayModeBar: false }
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
      : `<div class="reason-detail">No strong protective factors matched for these inputs.</div>`;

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
