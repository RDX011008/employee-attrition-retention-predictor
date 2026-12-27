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
      const res = await fetch("api/overview");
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

  document.getElementById("kpiBestModel").textContent = best.model_name || best.model;
  document.getElementById("kpiBestAuc").textContent =
    `ROC-AUC ${best.roc_auc.toFixed(4)} | PR-AUC ${(best.pr_auc ?? 0).toFixed(4)} | Brier ${(best.brier_score ?? 0).toFixed(4)}`;

  const engBadge = document.getElementById("activeEngineBadge");
  if (engBadge) {
    const label = OVERVIEW.engine_label || (USE_STATIC_ENGINE ? "Client-Side JS Engine (Fast Approximation)" : "Python Scikit-Learn Engine (Authoritative)");
    engBadge.textContent = label;
    engBadge.className = `badge ${USE_STATIC_ENGINE ? "badge-mod" : "badge-cls"}`;
  }

  const uploadEl = document.getElementById("kpiUploadCount");
  if (uploadMeta) {
    uploadEl.textContent = uploadMeta.filename;
    uploadEl.title = uploadMeta.filename;
    document.getElementById("kpiUploadSub").textContent = uploadMeta.retrained
      ? `Retrained calibrated models | Avg Retention ${uploadMeta.avg_retention_pct}%`
      : `Scored sheet | Avg Retention ${uploadMeta.avg_retention_pct}%`;
    document.getElementById("activeDatasetBadge").textContent = `${uploadMeta.filename} (${info.rows.toLocaleString()} rows)`;
  } else {
    uploadEl.textContent = `Baseline (${info.rows.toLocaleString()})`;
    uploadEl.title = "Company Baseline Dataset";
    document.getElementById("kpiUploadSub").textContent = "Upload a sheet to retrain & refresh";
    document.getElementById("activeDatasetBadge").textContent = `Company Baseline Dataset (${info.rows.toLocaleString()} rows)`;
  }
}

function renderDataInfo(info) {
  const totalCells = Math.max(1, info.rows * info.columns);
  const completeness = Number((100 - (info.missing_values / totalCells) * 100).toFixed(2));
  const dupFreePct = info.rows > 0 ? Number((100 - (info.duplicate_rows / info.rows) * 100).toFixed(2)) : 100;
  const numSharePct = info.columns > 0 ? Math.round((info.numeric_columns / info.columns) * 100) : 50;
  const constCount = (info.constant_columns || []).length;

  document.getElementById("schemaHealthBar").innerHTML = `
    <div class="health-tile">
      <div class="health-tile-top"><span>Data Completeness</span><span>${completeness}%</span></div>
      <div class="health-tile-val">${info.missing_values === 0 ? "100% Clean" : `${info.missing_values.toLocaleString()} gaps`}</div>
      <div class="health-bar-track"><div class="health-bar-fill fill-green" style="width:${completeness}%"></div></div>
    </div>
    <div class="health-tile">
      <div class="health-tile-top"><span>Unique Rows</span><span>${dupFreePct}%</span></div>
      <div class="health-tile-val">${info.duplicate_rows === 0 ? "No Duplicates" : `${info.duplicate_rows.toLocaleString()} duplicates`}</div>
      <div class="health-bar-track"><div class="health-bar-fill" style="width:${dupFreePct}%"></div></div>
    </div>
    <div class="health-tile">
      <div class="health-tile-top"><span>Column Mix</span><span>${numSharePct}% Num</span></div>
      <div class="health-tile-val">${info.numeric_columns} Num / ${info.categorical_columns} Cat</div>
      <div class="health-bar-track"><div class="health-bar-fill fill-cyan" style="width:${numSharePct}%"></div></div>
    </div>
    <div class="health-tile">
      <div class="health-tile-top"><span>Schema Check</span><span>${info.columns} Cols</span></div>
      <div class="health-tile-val">${constCount > 0 ? `${constCount} Constant` : "All Varying"}</div>
      <div class="health-bar-track"><div class="health-bar-fill fill-green" style="width:100%"></div></div>
    </div>
  `;

  document.getElementById("infoShapeBadge").textContent = `${info.rows.toLocaleString()} rows × ${info.columns} cols`;
  document.getElementById("infoMiniGrid").innerHTML = `
    <div class="info-mini-item"><span>Missing Values</span><strong>${info.missing_values.toLocaleString()}</strong></div>
    <div class="info-mini-item"><span>Duplicate Rows</span><strong>${info.duplicate_rows.toLocaleString()}</strong></div>
    <div class="info-mini-item"><span>Retention Rate</span><strong>${info.has_attrition_col ? info.retention_rate_pct + "%" : "Predicted"}</strong></div>
  `;
  const tbody = document.getElementById("dataInfoTbody");
  tbody.innerHTML = info.columns_info
    .map((c) => {
      const kindBadge = c.dtype.startsWith("int")
        ? '<span class="kind-pill kind-num">INT</span>'
        : c.dtype.startsWith("float")
          ? '<span class="kind-pill kind-num">DEC</span>'
          : '<span class="kind-pill kind-cat">TEXT</span>';
      const fillPct = info.rows > 0 ? Math.round((c.non_null / info.rows) * 100) : 100;
      return `
      <tr>
        <td><strong>${c.column}</strong>${c.is_constant ? ' <span class="badge badge-mod">const</span>' : ""}</td>
        <td>${kindBadge}</td>
        <td>
          <div class="fill-mini-wrap">
            <div class="fill-mini-track"><div class="fill-mini-bar" style="width:${fillPct}%"></div></div>
            <span>${fillPct}%</span>
          </div>
        </td>
        <td>${c.unique.toLocaleString()}</td>
        <td>${c.mean_or_mode}</td>
      </tr>`;
    })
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
    const res = await fetch(`api/dataframe?page=${DF_PAGE}&page_size=12&search=${q}&attrition=${attr}`);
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
    .map((r) => `<tr>${columns.map((c) => {
      const val = r[c] ?? "";
      if (c === "Attrition") {
        if (val === "Yes") return `<td><span class="badge badge-high">Yes (Left)</span></td>`;
        if (val === "No") return `<td><span class="badge badge-low">No (Stayed)</span></td>`;
      }
      if (c === "OverTime") {
        if (val === "Yes") return `<td><span class="badge badge-mod">Yes</span></td>`;
        if (val === "No") return `<td><span class="badge badge-info">No</span></td>`;
      }
      if (c === "MonthlyIncome" && typeof val === "number") return `<td><strong>$${val.toLocaleString()}</strong></td>`;
      return `<td>${val}</td>`;
    }).join("")}</tr>`)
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
        const res = await fetch("api/analyze-sample-excel", { method: "POST" });
        const rawText = await res.text();
        try {
          data = JSON.parse(rawText);
        } catch (_) {
          throw new Error(`HTTP ${res.status}: Sample analysis failed (${rawText.slice(0, 120)})`);
        }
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
        : await (await fetch("api/reset-baseline", { method: "POST" })).json();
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
      const res = await fetch("api/upload-excel", { method: "POST", body: fd });
      const rawText = await res.text();
      try {
        data = JSON.parse(rawText);
      } catch (_) {
        const proxyHint =
          res.status === 413
            ? "Upload too large for Colab/proxy HTTP limit—load larger files directly in Colab Section 2 or local uvicorn."
            : `HTTP ${res.status}: Server returned non-JSON response.`;
        throw new Error(proxyHint);
      }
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
  const exclBanner = document.getElementById("top10ExcludedBanner");
  if (exclBanner) {
    const excl = Number(data.excluded_attrited_count || 0);
    const pool = Number(data.retained_pool_count || data.total_employees);
    const modeNote = (data.models_report && data.models_report.scoring_mode) || "Calibrated Out-of-Fold Scoring";
    exclBanner.textContent = `${modeNote}: Ranked Top 10 active retained employees (${pool.toLocaleString()} active pool; excluded ${excl.toLocaleString()} already-departed rows with Attrition=Yes).`;
    exclBanner.classList.remove("hidden");
  }
  document.getElementById("top10Container").classList.remove("hidden");

  const top10HoverEl = document.getElementById("top10HoverInsight");
  const podiumEl = document.getElementById("top10Podium");
  podiumEl.innerHTML = data.top_10
    .slice(0, 3)
    .map(
      (emp, i) => `
      <article class="podium-card podium-rank-${i + 1}" data-emp-idx="${i}">
        <div class="podium-top-row">
          <div>
            <span class="podium-rank-badge">#${emp.rank} ${i === 0 ? "URGENT PRIORITY" : "HIGH FLIGHT RISK"}</span>
            <h3 class="podium-emp-title">Emp #${emp.employee_number} &middot; ${emp.job_role}</h3>
            <p class="podium-emp-sub">${emp.department}</p>
          </div>
          <div class="podium-score-box">
            <span class="podium-score-val">${emp.attrition_risk_pct}%</span>
            <span class="podium-score-lbl">Leave Risk</span>
          </div>
        </div>
        <div class="risk-meter-track"><div class="risk-meter-fill" style="width:${emp.attrition_risk_pct}%"></div></div>
        <div class="podium-stats-row">
          <span class="podium-stat-chip">$${emp.monthly_income.toLocaleString()}/mo</span>
          <span class="podium-stat-chip">${emp.distance_from_home} km commute</span>
          <span class="podium-stat-chip">OverTime: ${emp.over_time}</span>
          <span class="podium-stat-chip">${emp.years_at_company} yrs here</span>
        </div>
        <div class="reason-chips">${emp.top_reasons.map((r) => `<span class="reason-chip">${r}</span>`).join("")}</div>
        <div class="podium-footer-row">
          <span class="badge badge-low">Retention: ${emp.retention_pct}%</span>
          <button class="btn btn-sm btn-primary inspect-emp-btn" data-emp="${emp.employee_number}">Simulate Fix &rarr;</button>
        </div>
      </article>`
    )
    .join("");

  const tbody = document.getElementById("top10Tbody");
  tbody.innerHTML = data.top_10
    .map((emp) => {
      const badgeClass =
        emp.risk_tier === "High Risk" ? "badge-high" : emp.risk_tier === "Moderate Risk" ? "badge-mod" : "badge-low";
      const rankClass = emp.rank <= 3 ? `rank-${emp.rank}` : "";
      return `
      <tr data-emp-rank="${emp.rank}" data-emp-num="${emp.employee_number}">
        <td><span class="rank-circle ${rankClass}">${emp.rank}</span></td>
        <td>
          <strong>Emp #${emp.employee_number}</strong><br />
          <small style="color:#475569;font-size:13.5px">${emp.job_role} (${emp.department})</small>
        </td>
        <td>
          <strong>$${emp.monthly_income.toLocaleString()}/mo</strong><br />
          <small style="color:#475569;font-size:13.5px">${emp.distance_from_home} km travel</small>
        </td>
        <td>
          <span class="badge ${emp.over_time === "Yes" ? "badge-high" : "badge-low"}">OT: ${emp.over_time}</span>
          <div style="font-size:13.5px;color:#475569;margin-top:3px">${emp.years_at_company} yrs tenure</div>
        </td>
        <td>
          <div class="risk-meter-wrap">
            <div class="risk-meter-nums">
              <span style="color:#dc2626">${emp.attrition_risk_pct}%</span>
              <span class="badge ${badgeClass}">${emp.risk_tier}</span>
            </div>
            <div class="risk-meter-track"><div class="risk-meter-fill" style="width:${emp.attrition_risk_pct}%"></div></div>
          </div>
        </td>
        <td><strong>${emp.retention_pct}%</strong></td>
        <td><div class="reason-chips">${emp.top_reasons.map((r) => `<span class="reason-chip">${r}</span>`).join("")}</div></td>
        <td><button class="btn btn-sm btn-primary inspect-emp-btn" data-emp="${emp.employee_number}">Analyze</button></td>
      </tr>`;
    })
    .join("");

  const showEmpInsight = (emp) => {
    top10HoverEl.classList.add("active-hover");
    top10HoverEl.innerHTML = `<span class="insight-tag">#${emp.rank} Emp ${emp.employee_number}</span>
      <span><strong>${emp.job_role}</strong> (${emp.department}) earns $${emp.monthly_income.toLocaleString()}/mo, commutes ${emp.distance_from_home} km, OverTime: <strong>${emp.over_time}</strong> &rarr; <strong>${emp.attrition_risk_pct}% leave risk</strong> driven by ${emp.top_reasons.join(", ")}.</span>`;
  };
  podiumEl.querySelectorAll(".podium-card").forEach((card, idx) => {
    card.addEventListener("mouseenter", () => showEmpInsight(data.top_10[idx]));
  });
  tbody.querySelectorAll("tr").forEach((tr, idx) => {
    tr.addEventListener("mouseenter", () => showEmpInsight(data.top_10[idx]));
  });

  document.getElementById("top10Container").querySelectorAll(".inspect-emp-btn").forEach((btn) => {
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

/* ==================== 13 MODELS ARENA & TABLE ==================== */
let ACTIVE_MODEL_FILTER = "All";

function renderModelsTable(report) {
  const trSz = report.train_size ?? report.train_rows ?? "—";
  const teSz = report.test_size ?? report.test_rows ?? "—";
  document.getElementById("splitSummary").textContent = `${trSz} train / ${teSz} test`;

  const clsModels = report.models || [];
  const regModels = report.regression_models || [];
  const clsChamp = clsModels[0];
  const f1Champ = clsModels.reduce((best, cur) => (cur.f1_score > best.f1_score ? cur : best), clsChamp);
  const regChamp = regModels[0];

  const arenaCards = [];
  if (clsChamp) {
    const cName = clsChamp.model_name || clsChamp.model;
    arenaCards.push(`
      <article class="arena-card arena-champion">
        <div class="arena-head">
          <span class="arena-rank-pill">CALIBRATED CHAMPION</span>
          <span class="badge badge-cls">Attrition Classifier</span>
        </div>
        <h3 class="arena-title">${cName}</h3>
        <div class="arena-metrics-mini">
          <div class="arena-metric-box"><span>ROC-AUC</span><strong>${clsChamp.roc_auc.toFixed(4)}</strong></div>
          <div class="arena-metric-box"><span>PR-AUC</span><strong>${(clsChamp.pr_auc ?? 0).toFixed(4)}</strong></div>
          <div class="arena-metric-box"><span>Brier</span><strong>${(clsChamp.brier_score ?? 0).toFixed(4)}</strong></div>
        </div>
        <p class="arena-note">Tuned F1 <strong>${clsChamp.f1_score.toFixed(4)}</strong> @ threshold ${(clsChamp.threshold ?? 0.5).toFixed(2)} &middot; Precision@10 ${((clsChamp.precision_at_10 ?? 0) * 100).toFixed(0)}%</p>
      </article>`);
  }
  if (f1Champ) {
    const fName = f1Champ.model_name || f1Champ.model;
    arenaCards.push(`
      <article class="arena-card">
        <div class="arena-head">
          <span class="arena-rank-pill">BEST F1 / RECALL BALANCE</span>
          <span class="badge badge-cls">Tuned Threshold</span>
        </div>
        <h3 class="arena-title">${fName}</h3>
        <div class="arena-metrics-mini">
          <div class="arena-metric-box"><span>F1 Score</span><strong>${f1Champ.f1_score.toFixed(4)}</strong></div>
          <div class="arena-metric-box"><span>Recall</span><strong>${(f1Champ.recall * 100).toFixed(1)}%</strong></div>
          <div class="arena-metric-box"><span>Precision</span><strong>${(f1Champ.precision * 100).toFixed(1)}%</strong></div>
        </div>
        <p class="arena-note">Optimal F1 threshold: ${(f1Champ.threshold ?? 0.5).toFixed(2)} (specificity ${(f1Champ.specificity * 100).toFixed(1)}%)</p>
      </article>`);
  }
  if (regChamp) {
    const rName = regChamp.model_name || regChamp.model;
    arenaCards.push(`
      <article class="arena-card">
        <div class="arena-head">
          <span class="arena-rank-pill">SALARY VALUATION CHAMPION</span>
          <span class="badge badge-reg">MonthlyIncome Regressor</span>
        </div>
        <h3 class="arena-title">${rName}</h3>
        <div class="arena-metrics-mini">
          <div class="arena-metric-box"><span>R&sup2;</span><strong>${regChamp.r2_score.toFixed(4)}</strong></div>
          <div class="arena-metric-box"><span>MAE</span><strong>$${Math.round(regChamp.mae).toLocaleString()}</strong></div>
          <div class="arena-metric-box"><span>RMSE</span><strong>$${Math.round(regChamp.rmse).toLocaleString()}</strong></div>
        </div>
        <p class="arena-note">Predicts fair MonthlyIncome ($) for skills-vs-pay gap checks.</p>
      </article>`);
  }
  document.getElementById("championModelsStrip").innerHTML = arenaCards.join("");

  const drawRows = () => {
    const clsWrap = document.getElementById("clsSectionWrap");
    const regWrap = document.getElementById("regSectionWrap");
    if (clsWrap) clsWrap.style.display = ACTIVE_MODEL_FILTER === "Regression" ? "none" : "block";
    if (regWrap) regWrap.style.display = ACTIVE_MODEL_FILTER === "Classification" ? "none" : "block";

    const tbody = document.getElementById("modelsTbody");
    tbody.innerHTML = clsModels
      .map((m, idx) => {
        const globalRank = idx + 1;
        const mName = m.model_name || m.model;
        const rankClass = globalRank <= 3 ? `rank-${globalRank}` : "";
        const aucPct = Math.max(5, Math.min(100, Math.round(m.roc_auc * 100)));
        const f1Pct = Math.max(4, Math.min(100, Math.round(m.f1_score * 100)));
        const calBadge = m.calibrated ? '<span class="badge badge-info">Calibrated (Platt)</span>' : '<span class="badge badge-cls">Raw</span>';
        return `
        <tr class="${globalRank === 1 ? "best-row" : ""}" data-rank="${globalRank}">
          <td><span class="rank-circle ${rankClass}">${globalRank}</span></td>
          <td><strong>${mName}</strong>${globalRank === 1 ? ' <span class="badge badge-info">Winner</span>' : ""}</td>
          <td>${calBadge}</td>
          <td>
            <div class="inline-score-cell">
              <span><strong>${m.roc_auc.toFixed(4)}</strong></span>
              <div class="score-mini-bar"><div class="score-mini-fill" style="width:${aucPct}%"></div></div>
            </div>
          </td>
          <td><strong>${(m.pr_auc ?? 0).toFixed(4)}</strong></td>
          <td><strong>${(m.brier_score ?? 0).toFixed(4)}</strong></td>
          <td>
            <div class="inline-score-cell">
              <span><strong>${m.f1_score.toFixed(4)}</strong> <small>@ ${(m.threshold ?? 0.5).toFixed(2)}</small></span>
              <div class="score-mini-bar"><div class="score-mini-fill fill-f1" style="width:${f1Pct}%"></div></div>
            </div>
          </td>
          <td><strong>${((m.precision_at_10 ?? 0) * 100).toFixed(0)}%</strong></td>
          <td style="font-size:13.5px">${(m.accuracy * 100).toFixed(1)}% &middot; ${(m.precision * 100).toFixed(1)}% &middot; ${(m.recall * 100).toFixed(1)}% &middot; ${(m.specificity * 100).toFixed(1)}%</td>
        </tr>`;
      })
      .join("");

    const regBody = document.getElementById("regModelsTbody");
    if (regBody) {
      regBody.innerHTML = regModels
        .map((r, idx) => {
          const rName = r.model_name || r.model;
          return `
          <tr class="${idx === 0 ? "best-row" : ""}">
            <td><span class="rank-circle ${idx === 0 ? "rank-1" : ""}">${idx + 1}</span></td>
            <td><strong>${rName}</strong>${idx === 0 ? ' <span class="badge badge-reg">Best Salary Model</span>' : ""}</td>
            <td>${r.target_task || "MonthlyIncome ($)"}</td>
            <td><strong>${r.r2_score.toFixed(4)}</strong></td>
            <td>$${Number(r.mae).toLocaleString()}</td>
            <td>$${Number(r.rmse).toLocaleString()}</td>
            <td>${(r.mape_pct ?? 0).toFixed(2)}%</td>
          </tr>`;
        })
        .join("");
    }

    const modelHoverEl = document.getElementById("modelsHoverInsight");
    tbody.querySelectorAll("tr").forEach((tr) => {
      const rank = Number(tr.dataset.rank);
      const m = clsModels[rank - 1];
      const mName = m.model_name || m.model;
      tr.addEventListener("mouseenter", () => {
        modelHoverEl.classList.add("active-hover");
        modelHoverEl.innerHTML = `<span class="insight-tag">Rank #${rank}</span>
          <span><strong>${mName}</strong>: ROC-AUC <strong>${m.roc_auc.toFixed(4)}</strong>, PR-AUC <strong>${(m.pr_auc ?? 0).toFixed(4)}</strong>, Brier <strong>${(m.brier_score ?? 0).toFixed(4)}</strong>, F1 <strong>${m.f1_score.toFixed(4)}</strong> at threshold ${(m.threshold ?? 0.5).toFixed(2)}.</span>`;
      });
    });
  };

  document.querySelectorAll("#modelFilterPills .filter-pill").forEach((pill) => {
    pill.classList.toggle("active", pill.dataset.filter === ACTIVE_MODEL_FILTER);
    pill.onclick = () => {
      ACTIVE_MODEL_FILTER = pill.dataset.filter;
      document.querySelectorAll("#modelFilterPills .filter-pill").forEach((p) =>
        p.classList.toggle("active", p.dataset.filter === ACTIVE_MODEL_FILTER)
      );
      drawRows();
    };
  });

  drawRows();

  const layoutBase = { margin: { t: 42, b: 95, l: 52, r: 16 }, font: { family: "Inter, sans-serif", size: 12.5 } };
  const xNames = clsModels.map((m) => (m.model_name || m.model).replace(" Classifier", ""));

  Plotly.newPlot(
    "chartModelBars",
    [
      {
        x: xNames,
        y: clsModels.map((m) => m.roc_auc),
        name: "ROC-AUC",
        type: "bar",
        marker: { color: "#2563eb" },
        hovertemplate: "<b>%{x}</b><br>ROC-AUC: %{y:.4f}<extra></extra>",
      },
      {
        x: xNames,
        y: clsModels.map((m) => m.pr_auc ?? 0),
        name: "PR-AUC",
        type: "bar",
        marker: { color: "#059669" },
        hovertemplate: "<b>%{x}</b><br>PR-AUC: %{y:.4f}<extra></extra>",
      },
      {
        x: xNames,
        y: clsModels.map((m) => m.f1_score),
        name: "Tuned F1",
        type: "bar",
        marker: { color: "#d97706" },
        hovertemplate: "<b>%{x}</b><br>F1 Score: %{y:.4f}<extra></extra>",
      },
    ],
    {
      ...layoutBase,
      title: "ROC-AUC, PR-AUC & Tuned F1 (10 Attrition Classifiers)",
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
    "Hover any classifier bar to compare ROC-AUC, PR-AUC, and tuned F1 score.",
    (pt) => {
      const idx = pt.pointIndex;
      const m = clsModels[idx];
      if (!m) return null;
      const mName = m.model_name || m.model;
      return `<strong>#${idx + 1} ${mName}</strong>: ROC-AUC <strong>${m.roc_auc.toFixed(4)}</strong>, PR-AUC <strong>${(m.pr_auc ?? 0).toFixed(4)}</strong>, F1 <strong>${m.f1_score.toFixed(4)}</strong> @ threshold ${(m.threshold ?? 0.5).toFixed(2)}.`;
    }
  );

  const topRoc = clsModels.slice(0, 6).map((m) => {
    const mName = m.model_name || m.model;
    return {
      x: m.roc_curve.fpr,
      y: m.roc_curve.tpr,
      mode: "lines",
      name: `${mName} (${m.roc_auc.toFixed(3)})`,
      hovertemplate: `<b>${mName}</b><br>FPR: %{x:.2f} | TPR: %{y:.2f}<extra></extra>`,
    };
  });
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
      font: { family: "Inter, sans-serif", size: 12.5 },
      legend: { font: { size: 11.5 }, x: 0.42, y: 0.08 },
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
  const font = { family: "Inter, sans-serif", size: 12.5 };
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
const SLIDER_FIELDS = new Set([
  "MonthlyIncome", "DistanceFromHome", "YearsAtCompany", "Age",
  "PercentSalaryHike", "JobLevel", "StockOptionLevel", "TotalWorkingYears",
]);
const PILL_CATEGORICALS = new Set(["OverTime", "BusinessTravel"]);

function buildTab2Form() {
  const defaults = OVERVIEW.benchmarks.defaults;
  const catOpts = OVERVIEW.benchmarks.categorical_options;
  const ordLabels = OVERVIEW.ordinal_labels;
  const numRanges = OVERVIEW.benchmarks.numeric_ranges || {};

  Object.entries(FORM_GROUPS).forEach(([containerId, fields]) => {
    const container = document.getElementById(containerId);
    container.innerHTML = fields
      .map((f) => {
        if (f.type === "select") {
          const opts = catOpts[f.key] || [];
          if (PILL_CATEGORICALS.has(f.key) && opts.length > 0 && opts.length <= 4) {
            const buttons = opts
              .map((o) => {
                const display = o.replaceAll("_", " ");
                const extraCls = f.key === "OverTime" && o === "Yes" ? "pill-danger-active" : "";
                return `<button type="button" class="seg-pill ${extraCls}" data-seg-for="${f.key}" data-val="${o}">${display}</button>`;
              })
              .join("");
            return `<div class="field ${opts.length >= 3 ? "field-wide" : ""}"><label>${f.label}</label><input type="hidden" id="inp_${f.key}" data-key="${f.key}" /><div class="seg-group">${buttons}</div></div>`;
          }
          const optHtml = opts.map((o) => `<option value="${o}">${o}</option>`).join("");
          return `<div class="field"><label for="inp_${f.key}">${f.label}</label><select id="inp_${f.key}" data-key="${f.key}">${optHtml}</select></div>`;
        }
        if (f.type === "ordinal") {
          const map = ordLabels[f.key] || {};
          const buttons = Object.entries(map)
            .map(([k, v]) => `<button type="button" class="seg-pill" data-seg-for="${f.key}" data-val="${k}">${k} &middot; ${v}</button>`)
            .join("");
          return `<div class="field ${Object.keys(map).length >= 5 && containerId !== "groupSatisfaction" ? "field-wide" : ""}"><label>${f.label}</label><input type="hidden" id="inp_${f.key}" data-key="${f.key}" /><div class="seg-group">${buttons}</div></div>`;
        }
        if (SLIDER_FIELDS.has(f.key)) {
          const rng = numRanges[f.key] || {};
          const sMin = rng.min !== undefined ? rng.min : f.min;
          const sMax = rng.max !== undefined ? Math.max(f.max, rng.max) : f.max;
          const step = f.key === "MonthlyIncome" ? 100 : 1;
          return `<div class="field">
            <label for="inp_${f.key}">${f.label}</label>
            <div class="slider-input-wrap">
              <input type="range" class="field-slider" data-slider-for="${f.key}" min="${sMin}" max="${sMax}" step="${step}" />
              <input type="number" id="inp_${f.key}" data-key="${f.key}" min="${sMin}" max="${sMax}" />
            </div>
          </div>`;
        }
        return `<div class="field"><label for="inp_${f.key}">${f.label}</label><input type="number" id="inp_${f.key}" data-key="${f.key}" min="${f.min}" max="${f.max}" /></div>`;
      })
      .join("");
  });

  // Wire segmented pill clicks -> update hidden input + active class + trigger prediction
  document.querySelectorAll("#predictForm .seg-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.segFor;
      const hidden = document.getElementById(`inp_${key}`);
      if (hidden) hidden.value = btn.dataset.val;
      document.querySelectorAll(`#predictForm .seg-pill[data-seg-for="${key}"]`).forEach((b) =>
        b.classList.toggle("active", b === btn)
      );
      schedulePrediction();
    });
  });

  // Wire range sliders bidirectionally with number inputs
  document.querySelectorAll("#predictForm .field-slider").forEach((slider) => {
    const key = slider.dataset.sliderFor;
    const numEl = document.getElementById(`inp_${key}`);
    slider.addEventListener("input", () => {
      if (numEl) numEl.value = slider.value;
      schedulePrediction();
    });
    if (numEl) {
      numEl.addEventListener("input", () => {
        slider.value = numEl.value;
      });
    }
  });

  setFormValues(defaults);

  const formEl = document.getElementById("predictForm");
  formEl.onsubmit = (e) => {
    e.preventDefault();
    runIndividualPrediction();
  };
  formEl.removeEventListener("input", schedulePrediction);
  formEl.removeEventListener("change", schedulePrediction);
  formEl.addEventListener("input", schedulePrediction);
  formEl.addEventListener("change", schedulePrediction);

  // Wire 1-click Archetype Scenario Pills
  document.querySelectorAll(".scenario-pill").forEach((pill) => {
    pill.onclick = () => {
      const def = OVERVIEW.benchmarks.defaults;
      const peerRoles = OVERVIEW.benchmarks.categorical_options.JobRole || [];
      const scenarios = {
        healthy: { ...def, MonthlyIncome: Math.max(def.MonthlyIncome, 8500), OverTime: "No", DistanceFromHome: 4, YearsAtCompany: 7, JobSatisfaction: 4, EnvironmentSatisfaction: 4, WorkLifeBalance: 3, StockOptionLevel: 2 },
        overtime_commute: { ...def, OverTime: "Yes", DistanceFromHome: 28, BusinessTravel: "Travel_Frequently", WorkLifeBalance: 1, JobSatisfaction: 2, YearsAtCompany: 2 },
        underpaid_rookie: { ...def, Age: 24, JobLevel: 1, MonthlyIncome: 2200, PercentSalaryHike: 11, StockOptionLevel: 0, YearsAtCompany: 1, TotalWorkingYears: 2, OverTime: "Yes", JobSatisfaction: 1, EnvironmentSatisfaction: 1 },
        stalled_vet: { ...def, JobRole: peerRoles[0] || def.JobRole, YearsAtCompany: 8, YearsSinceLastPromotion: 7, MonthlyIncome: Math.round(def.MonthlyIncome * 0.75), NumCompaniesWorked: 5, JobSatisfaction: 2, StockOptionLevel: 0 },
      };
      const chosen = scenarios[pill.dataset.scenario];
      if (chosen) {
        document.getElementById("employeePresetSelect").value = "";
        setFormValues(chosen);
        runIndividualPrediction();
      }
    };
  });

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
    const slider = document.querySelector(`#predictForm .field-slider[data-slider-for="${k}"]`);
    if (slider) slider.value = v;
    const pills = document.querySelectorAll(`#predictForm .seg-pill[data-seg-for="${k}"]`);
    if (pills.length) {
      pills.forEach((p) => p.classList.toggle("active", String(p.dataset.val) === String(v)));
    }
  });
}

function collectFormValues() {
  const payload = {};
  document.querySelectorAll("#predictForm [data-key]").forEach((el) => {
    const key = el.dataset.key;
    payload[key] = (el.type === "number" || OVERVIEW.ordinal_labels[key]) ? Number(el.value) : el.value;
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
    const res = await fetch("api/predict", {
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
  const thrText = data.decision_threshold_pct ? ` | Thr ≥ ${data.decision_threshold_pct}%` : "";
  document.getElementById("sideModelTag").textContent = `Calibrated Model: ${data.model_used}${thrText}`;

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
        mode: "gauge",
        value: data.retention_pct,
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
  const expIncEl = document.getElementById("benchExpectedInc");
  if (expIncEl) {
    expIncEl.textContent = `$${Number(data.predicted_expected_income || data.peer_median_income || 0).toLocaleString()}`;
  }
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
