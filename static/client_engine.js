/* TalentGuard AI — Client-Side Engine for Always-On GitHub Pages Static Hosting
 * Mirrors FastAPI backend payloads (Data Info, DataFrame, 11 EDA Charts, Top 10 Risk,
 * Explainable Reasons, and 13 Classification & Regression Models) directly in browser.
 */

(function () {
  const NUMERIC_FEATURES = [
    "Age", "DailyRate", "DistanceFromHome", "Education", "EnvironmentSatisfaction",
    "HourlyRate", "JobInvolvement", "JobLevel", "JobSatisfaction", "MonthlyIncome",
    "MonthlyRate", "NumCompaniesWorked", "PercentSalaryHike", "PerformanceRating",
    "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears",
    "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany",
    "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager",
  ];
  const CATEGORICAL_FEATURES = [
    "BusinessTravel", "Department", "EducationField", "Gender",
    "JobRole", "MaritalStatus", "OverTime",
  ];
  const CONSTANT_COLS = ["EmployeeCount", "Over18", "StandardHours"];
  const ALL_FEATURES = [...NUMERIC_FEATURES, ...CATEGORICAL_FEATURES];
  const ORDINAL_LABELS = {
    Education: { 1: "Below College", 2: "College", 3: "Bachelor", 4: "Master", 5: "Doctor" },
    EnvironmentSatisfaction: { 1: "Low", 2: "Medium", 3: "High", 4: "Very High" },
    JobInvolvement: { 1: "Low", 2: "Medium", 3: "High", 4: "Very High" },
    JobSatisfaction: { 1: "Low", 2: "Medium", 3: "High", 4: "Very High" },
    PerformanceRating: { 1: "Low", 2: "Good", 3: "Excellent", 4: "Outstanding" },
    RelationshipSatisfaction: { 1: "Low", 2: "Medium", 3: "High", 4: "Very High" },
    WorkLifeBalance: { 1: "Bad", 2: "Good", 3: "Better", 4: "Best" },
  };

  let BASELINE = null;
  let ACTIVE_STATE = null;

  const yieldToPaint = () => new Promise((resolve) => setTimeout(resolve, 16));

  function seededRng(seed) {
    let s = seed >>> 0;
    return function () {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }

  function safeNum(v, fallback = 0) {
    const n = Number(v);
    return Number.isFinite(n) ? n : fallback;
  }

  function normalizeAttr(v) {
    const s = String(v ?? "").trim().toLowerCase();
    if (["yes", "1", "true", "y", "attrited", "left"].includes(s)) return "Yes";
    if (["no", "0", "false", "n", "retained", "stayed"].includes(s)) return "No";
    return String(v ?? "").trim();
  }

  function median(arr) {
    if (!arr.length) return 0;
    const s = [...arr].sort((a, b) => a - b);
    const m = Math.floor(s.length / 2);
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  }

  function mode(arr) {
    if (!arr.length) return "N/A";
    const counts = new Map();
    let best = arr[0];
    let bestC = 0;
    for (const v of arr) {
      const k = String(v);
      const c = (counts.get(k) || 0) + 1;
      counts.set(k, c);
      if (c > bestC) {
        bestC = c;
        best = k;
      }
    }
    return best;
  }

  function sigmoid(z) {
    if (z > 30) return 1;
    if (z < -30) return 0;
    return 1 / (1 + Math.exp(-z));
  }

  function computeDataInfo(rows, columns) {
    const total = rows.length;
    const hasAttr = columns.includes("Attrition");
    let yesC = 0;
    let noC = 0;
    if (hasAttr) {
      for (const r of rows) {
        if (r.Attrition === "Yes") yesC++;
        else if (r.Attrition === "No") noC++;
      }
    }

    let missingValues = 0;
    const seenJson = new Set();
    let dupRows = 0;
    for (const r of rows) {
      const sig = JSON.stringify(r);
      if (seenJson.has(sig)) dupRows++;
      else seenJson.add(sig);
    }

    let numCols = 0;
    let catCols = 0;
    const columnsInfo = [];

    for (const col of columns) {
      const vals = rows.map((r) => r[col]);
      const nonNullVals = vals.filter((v) => v !== null && v !== undefined && v !== "");
      missingValues += total - nonNullVals.length;
      const numericVals = nonNullVals.map(Number).filter((n) => Number.isFinite(n) && String(n) !== "");
      const isNum = nonNullVals.length > 0 && numericVals.length === nonNullVals.length && typeof nonNullVals[0] !== "boolean";
      if (isNum) numCols++;
      else catCols++;

      const uniq = new Set(nonNullVals.map((v) => String(v))).size;
      const meanOrMode = isNum
        ? Number((numericVals.reduce((a, b) => a + b, 0) / numericVals.length).toFixed(2))
        : mode(nonNullVals);

      columnsInfo.push({
        column: col,
        dtype: isNum ? (numericVals.every((n) => Number.isInteger(n)) ? "int64" : "float64") : "object",
        non_null: nonNullVals.length,
        null_count: total - nonNullVals.length,
        unique: uniq,
        mean_or_mode: meanOrMode,
        is_constant: CONSTANT_COLS.includes(col) || uniq <= 1,
      });
    }

    return {
      rows: total,
      columns: columns.length,
      missing_values: missingValues,
      duplicate_rows: dupRows,
      numeric_columns: numCols,
      categorical_columns: catCols,
      attrition_yes: yesC,
      attrition_no: noC,
      attrition_rate_pct: total && hasAttr ? Number(((yesC / total) * 100).toFixed(2)) : 0,
      retention_rate_pct: total && hasAttr ? Number(((noC / total) * 100).toFixed(2)) : 0,
      has_attrition_col: hasAttr,
      constant_columns: CONSTANT_COLS.filter((c) => columns.includes(c)),
      columns_info: columnsInfo,
    };
  }

  function computeBenchmarks(rows, fallbackDefaults) {
    const defaults = { ...(fallbackDefaults || {}) };
    for (const col of NUMERIC_FEATURES) {
      const nums = rows.map((r) => Number(r[col])).filter((n) => Number.isFinite(n));
      if (nums.length) defaults[col] = Math.round(median(nums));
    }
    for (const col of CATEGORICAL_FEATURES) {
      const strs = rows.map((r) => r[col]).filter((v) => v !== null && v !== undefined && v !== "").map(String);
      if (strs.length) defaults[col] = mode(strs);
    }
    if (defaults.JobRole) {
      const matchingDepts = rows.filter((r) => String(r.JobRole) === String(defaults.JobRole)).map((r) => r.Department).filter(Boolean);
      if (matchingDepts.length) defaults.Department = mode(matchingDepts);
    }

    const roleLevelMap = new Map();
    const roleMap = new Map();
    const eduMap = new Map();
    const allIncomes = [];

    for (const r of rows) {
      const inc = Number(r.MonthlyIncome);
      if (!Number.isFinite(inc)) continue;
      allIncomes.push(inc);
      const role = String(r.JobRole ?? defaults.JobRole ?? "");
      const lvl = Math.round(safeNum(r.JobLevel, 1));
      const edu = Math.round(safeNum(r.Education, 3));
      const rlKey = `${role}|${lvl}`;
      if (!roleLevelMap.has(rlKey)) roleLevelMap.set(rlKey, []);
      roleLevelMap.get(rlKey).push(inc);
      if (!roleMap.has(role)) roleMap.set(role, []);
      roleMap.get(role).push(inc);
      if (!eduMap.has(String(edu))) eduMap.set(String(edu), []);
      eduMap.get(String(edu)).push(inc);
    }

    const roleLevelMedian = {};
    roleLevelMap.forEach((arr, k) => { roleLevelMedian[k] = Number(median(arr).toFixed(2)); });
    const roleMedian = {};
    roleMap.forEach((arr, k) => { roleMedian[k] = Number(median(arr).toFixed(2)); });
    const eduMedian = {};
    eduMap.forEach((arr, k) => { eduMedian[k] = Number(median(arr).toFixed(2)); });

    const catOptions = {};
    for (const col of CATEGORICAL_FEATURES) {
      const s = new Set(rows.map((r) => r[col]).filter((v) => v !== null && v !== undefined && v !== "").map(String));
      if (s.size) catOptions[col] = [...s].sort();
      else if (BASELINE?.overview?.benchmarks?.categorical_options?.[col]) {
        catOptions[col] = BASELINE.overview.benchmarks.categorical_options[col];
      }
    }

    const numRanges = {};
    for (const col of NUMERIC_FEATURES) {
      const nums = rows.map((r) => Number(r[col])).filter((n) => Number.isFinite(n));
      if (nums.length) {
        numRanges[col] = { min: Math.min(...nums), max: Math.max(...nums), median: defaults[col] };
      }
    }

    return {
      defaults,
      categorical_options: catOptions,
      numeric_ranges: numRanges,
      overall_median_income: allIncomes.length ? Number(median(allIncomes).toFixed(2)) : 4919,
      role_level_median_income: roleLevelMedian,
      role_median_income: roleMedian,
      education_median_income: eduMedian,
    };
  }

  function rateByCategory(rows, getter, labelFormatter) {
    const buckets = new Map();
    for (const r of rows) {
      const key = getter(r);
      if (key === null || key === undefined || key === "") continue;
      if (!buckets.has(key)) buckets.set(key, { key, total: 0, attrited: 0 });
      const b = buckets.get(key);
      b.total++;
      if (r.Attrition === "Yes") b.attrited++;
    }
    const entries = [...buckets.values()].sort((a, b) => {
      const na = Number(a.key);
      const nb = Number(b.key);
      if (Number.isFinite(na) && Number.isFinite(nb)) return na - nb;
      return String(a.key).localeCompare(String(b.key));
    });
    return {
      labels: entries.map((e) => (labelFormatter ? labelFormatter(e.key) : String(e.key))),
      total: entries.map((e) => e.total),
      attrited: entries.map((e) => e.attrited),
      retained: entries.map((e) => e.total - e.attrited),
      attrition_rate: entries.map((e) => (e.total ? Number(((e.attrited / e.total) * 100).toFixed(2)) : 0)),
    };
  }

  function pearson(xs, ys) {
    const n = xs.length;
    if (n < 3) return 0;
    let sx = 0, sy = 0;
    for (let i = 0; i < n; i++) { sx += xs[i]; sy += ys[i]; }
    const mx = sx / n, my = sy / n;
    let num = 0, dx2 = 0, dy2 = 0;
    for (let i = 0; i < n; i++) {
      const dx = xs[i] - mx;
      const dy = ys[i] - my;
      num += dx * dy;
      dx2 += dx * dx;
      dy2 += dy * dy;
    }
    const den = Math.sqrt(dx2 * dy2);
    return den > 1e-12 ? num / den : 0;
  }

  function computeEdaPayload(rows) {
    const attrVec = rows.map((r) => (r.Attrition === "Yes" ? 1 : 0));
    const yesCount = attrVec.reduce((a, b) => a + b, 0);
    const noCount = rows.length - yesCount;

    const deptStats = rateByCategory(rows, (r) => r.Department);

    const corrs = [];
    for (const col of NUMERIC_FEATURES) {
      const xs = rows.map((r) => safeNum(r[col], 0));
      const c = pearson(xs, attrVec);
      if (Number.isFinite(c) && Math.abs(c) > 0) corrs.push({ f: col, v: Number(c.toFixed(4)) });
    }
    corrs.sort((a, b) => a.v - b.v);
    const corrTop = [...corrs.slice(0, 6), ...corrs.slice(-6)].filter(
      (item, idx, arr) => arr.findIndex((x) => x.f === item.f) === idx
    );

    const roleDist = new Map();
    for (const r of rows) {
      const role = String(r.JobRole || "");
      if (!role) continue;
      if (!roleDist.has(role)) roleDist.set(role, { ySum: 0, yN: 0, nSum: 0, nN: 0 });
      const d = roleDist.get(role);
      const dist = safeNum(r.DistanceFromHome, 0);
      if (r.Attrition === "Yes") { d.ySum += dist; d.yN++; }
      else { d.nSum += dist; d.nN++; }
    }
    const distRows = [...roleDist.entries()]
      .map(([role, d]) => ({
        role,
        yes: d.yN ? Number((d.ySum / d.yN).toFixed(2)) : 0,
        no: d.nN ? Number((d.nSum / d.nN).toFixed(2)) : 0,
      }))
      .sort((a, b) => b.yes - a.yes);

    const eduInc = new Map();
    for (const r of rows) {
      const edu = Math.round(safeNum(r.Education, 3));
      if (!eduInc.has(edu)) eduInc.set(edu, { ySum: 0, yN: 0, nSum: 0, nN: 0 });
      const d = eduInc.get(edu);
      const inc = safeNum(r.MonthlyIncome, 0);
      if (r.Attrition === "Yes") { d.ySum += inc; d.yN++; }
      else { d.nSum += inc; d.nN++; }
    }
    const eduRows = [...eduInc.entries()]
      .sort((a, b) => a[0] - b[0])
      .map(([lvl, d]) => ({
        label: `${lvl} - ${ORDINAL_LABELS.Education[lvl] || lvl}`,
        yes: d.yN ? Number((d.ySum / d.yN).toFixed(2)) : 0,
        no: d.nN ? Number((d.nSum / d.nN).toFixed(2)) : 0,
      }));

    const tenureOrder = ["0-1 yr", "2 yrs", "3-5 yrs", "6-10 yrs", "10+ yrs"];
    const tenureBucket = (y) => (y <= 1 ? "0-1 yr" : y <= 2 ? "2 yrs" : y <= 5 ? "3-5 yrs" : y <= 10 ? "6-10 yrs" : "10+ yrs");
    const tenureMap = rateByCategory(rows, (r) => tenureBucket(safeNum(r.YearsAtCompany, 0)));
    const reorderBuckets = (raw, order) => {
      const idxMap = new Map(raw.labels.map((l, i) => [l, i]));
      const out = { labels: [], total: [], attrited: [], retained: [], attrition_rate: [] };
      for (const lbl of order) {
        if (!idxMap.has(lbl)) continue;
        const i = idxMap.get(lbl);
        out.labels.push(lbl);
        out.total.push(raw.total[i]);
        out.attrited.push(raw.attrited[i]);
        out.retained.push(raw.retained[i]);
        out.attrition_rate.push(raw.attrition_rate[i]);
      }
      return out;
    };

    const ageOrder = ["18-25", "26-32", "33-40", "41-48", "49-60+"];
    const ageBucket = (a) => (a <= 25 ? "18-25" : a <= 32 ? "26-32" : a <= 40 ? "33-40" : a <= 48 ? "41-48" : "49-60+");

    return {
      database_overview: {
        attrition_split: { "Retained (No)": noCount, "Attrited (Yes)": yesCount },
        department_breakdown: deptStats,
        correlations_with_attrition: {
          features: corrTop.map((c) => c.f),
          values: corrTop.map((c) => c.v),
        },
      },
      essential_8: {
        distance_by_role_attrition: {
          roles: distRows.map((d) => d.role),
          yes_avg_distance: distRows.map((d) => d.yes),
          no_avg_distance: distRows.map((d) => d.no),
        },
        income_by_education_attrition: {
          education_levels: eduRows.map((d) => d.label),
          yes_avg_income: eduRows.map((d) => d.yes),
          no_avg_income: eduRows.map((d) => d.no),
        },
        overtime: rateByCategory(rows, (r) => r.OverTime),
        job_satisfaction: rateByCategory(rows, (r) => Math.round(safeNum(r.JobSatisfaction, 3)), (k) => `${k} - ${ORDINAL_LABELS.JobSatisfaction[k] || k}`),
        environment_satisfaction: rateByCategory(rows, (r) => Math.round(safeNum(r.EnvironmentSatisfaction, 3)), (k) => `${k} - ${ORDINAL_LABELS.EnvironmentSatisfaction[k] || k}`),
        work_life_balance: rateByCategory(rows, (r) => Math.round(safeNum(r.WorkLifeBalance, 3)), (k) => `${k} - ${ORDINAL_LABELS.WorkLifeBalance[k] || k}`),
        years_at_company: reorderBuckets(tenureMap, tenureOrder),
        age_distribution: reorderBuckets(rateByCategory(rows, (r) => ageBucket(safeNum(r.Age, 30))), ageOrder),
      },
    };
  }

  // ==================== ENCODING & MODEL INFERENCE ====================
  function fitEncoder(rows) {
    const numMeans = [];
    const numStds = [];
    for (const col of NUMERIC_FEATURES) {
      const vals = rows.map((r) => safeNum(r[col], 0));
      const mean = vals.reduce((a, b) => a + b, 0) / Math.max(1, vals.length);
      const varSum = vals.reduce((a, v) => a + (v - mean) * (v - mean), 0) / Math.max(1, vals.length);
      numMeans.push(mean);
      numStds.push(Math.sqrt(varSum) || 1);
    }
    const catVocabs = {};
    for (const col of CATEGORICAL_FEATURES) {
      catVocabs[col] = [...new Set(rows.map((r) => String(r[col] ?? "")))].sort();
    }
    return { numeric_features: NUMERIC_FEATURES, categorical_features: CATEGORICAL_FEATURES, num_means: numMeans, num_stds: numStds, cat_vocabs: catVocabs };
  }

  function transformRows(rows, enc) {
    return rows.map((r) => {
      const vec = [];
      enc.numeric_features.forEach((col, i) => {
        vec.push((safeNum(r[col], enc.num_means[i]) - enc.num_means[i]) / (enc.num_stds[i] || 1));
      });
      enc.categorical_features.forEach((col) => {
        const val = String(r[col] ?? "");
        for (const cat of enc.cat_vocabs[col] || []) {
          vec.push(val === cat ? 1 : 0);
        }
      });
      return vec;
    });
  }

  function evalSerializedTree(tr, row) {
    let idx = 0;
    while (tr.l[idx] !== -1) {
      const feat = tr.f[idx];
      idx = row[feat] <= tr.t[idx] ? tr.l[idx] : tr.r[idx];
    }
    return tr.v[idx];
  }

  function buildBestPredictorFromSerialized(bestModelObj) {
    if (!bestModelObj) return null;
    if (bestModelObj.kind === "forest" && Array.isArray(bestModelObj.trees)) {
      const trees = bestModelObj.trees;
      return (X) => X.map((row) => trees.reduce((acc, t) => acc + evalSerializedTree(t, row), 0) / trees.length);
    }
    if (bestModelObj.kind === "logistic") {
      return (X) => predictLinear(X, bestModelObj.weights, bestModelObj.intercept, true);
    }
    if (bestModelObj.kind === "linear") {
      return (X) => predictLinear(X, bestModelObj.weights, bestModelObj.intercept, false);
    }
    return null;
  }

  function predictLinear(X, weights, intercept, useSigmoid = true) {
    return X.map((row) => {
      let z = intercept;
      for (let j = 0; j < weights.length; j++) z += weights[j] * row[j];
      return useSigmoid ? sigmoid(z) : Math.max(0, Math.min(1, z));
    });
  }

  function trainLogisticRegression(X, y, l2 = 1.0, balanced = true, epochs = 180) {
    const n = X.length;
    const d = X[0].length;
    const pos = y.reduce((a, b) => a + b, 0);
    const neg = n - pos;
    const wPos = balanced && pos > 0 ? n / (2 * pos) : 1;
    const wNeg = balanced && neg > 0 ? n / (2 * neg) : 1;

    const w = new Float64Array(d);
    let b = balanced ? 0 : Math.log(Math.max(1, pos) / Math.max(1, neg));
    const lr = 0.15;

    for (let ep = 0; ep < epochs; ep++) {
      const gradW = new Float64Array(d);
      let gradB = 0;
      const stepLr = lr / (1 + 0.014 * ep);
      for (let i = 0; i < n; i++) {
        let z = b;
        const row = X[i];
        for (let j = 0; j < d; j++) z += w[j] * row[j];
        const p = sigmoid(z);
        const sw = y[i] === 1 ? wPos : wNeg;
        const err = (p - y[i]) * sw;
        gradB += err;
        for (let j = 0; j < d; j++) gradW[j] += err * row[j];
      }
      b -= (stepLr * gradB) / n;
      for (let j = 0; j < d; j++) {
        w[j] -= stepLr * (gradW[j] / n + (l2 / n) * w[j]);
      }
    }
    return { weights: Array.from(w), intercept: b };
  }

  function solveLinearSystem(A, bVec) {
    const n = bVec.length;
    const M = A.map((row, i) => [...row, bVec[i]]);
    for (let i = 0; i < n; i++) {
      let maxRow = i;
      for (let k = i + 1; k < n; k++) {
        if (Math.abs(M[k][i]) > Math.abs(M[maxRow][i])) maxRow = k;
      }
      [M[i], M[maxRow]] = [M[maxRow], M[i]];
      const pivot = Math.abs(M[i][i]) < 1e-10 ? 1e-10 : M[i][i];
      for (let k = i + 1; k < n; k++) {
        const factor = M[k][i] / pivot;
        for (let j = i; j <= n; j++) M[k][j] -= factor * M[i][j];
      }
    }
    const x = new Array(n).fill(0);
    for (let i = n - 1; i >= 0; i--) {
      let s = M[i][n];
      for (let j = i + 1; j < n; j++) s -= M[i][j] * x[j];
      x[i] = s / (Math.abs(M[i][i]) < 1e-10 ? 1e-10 : M[i][i]);
    }
    return x;
  }

  function trainRidge(X, y, alpha = 10.0) {
    const n = X.length;
    const d = X[0].length;
    const m = d + 1;
    const A = Array.from({ length: m }, () => new Array(m).fill(0));
    const rhs = new Array(m).fill(0);
    for (let i = 0; i < n; i++) {
      const row = X[i];
      rhs[0] += y[i];
      A[0][0] += 1;
      for (let j = 0; j < d; j++) {
        const v = row[j];
        A[0][j + 1] += v;
        A[j + 1][0] += v;
        rhs[j + 1] += v * y[i];
        if (v !== 0) {
          for (let k = j; k < d; k++) A[j + 1][k + 1] += v * row[k];
        }
      }
    }
    for (let j = 0; j < d; j++) {
      for (let k = 0; k < j; k++) A[j + 1][k + 1] = A[k + 1][j + 1];
      A[j + 1][j + 1] += alpha;
    }
    const sol = solveLinearSystem(A, rhs);
    return { intercept: sol[0], weights: sol.slice(1) };
  }

  function trainGaussianNB(X, y) {
    const d = X[0].length;
    const posRows = [];
    const negRows = [];
    for (let i = 0; i < X.length; i++) (y[i] === 1 ? posRows : negRows).push(X[i]);
    const stats = (arr) => {
      const m = new Float64Array(d);
      const v = new Float64Array(d);
      const n = Math.max(1, arr.length);
      for (const r of arr) for (let j = 0; j < d; j++) m[j] += r[j];
      for (let j = 0; j < d; j++) m[j] /= n;
      for (const r of arr) for (let j = 0; j < d; j++) { const diff = r[j] - m[j]; v[j] += diff * diff; }
      for (let j = 0; j < d; j++) v[j] = v[j] / n + 1e-2;
      return { m, v };
    };
    const pStats = stats(posRows);
    const nStats = stats(negRows);
    const priorPos = Math.log(Math.max(1e-6, posRows.length / X.length));
    const priorNeg = Math.log(Math.max(1e-6, negRows.length / X.length));
    return (Xtest) =>
      Xtest.map((r) => {
        let lp = priorPos, ln = priorNeg;
        for (let j = 0; j < d; j++) {
          lp -= 0.5 * (Math.log(2 * Math.PI * pStats.v[j]) + ((r[j] - pStats.m[j]) ** 2) / pStats.v[j]);
          ln -= 0.5 * (Math.log(2 * Math.PI * nStats.v[j]) + ((r[j] - nStats.m[j]) ** 2) / nStats.v[j]);
        }
        const mx = Math.max(lp, ln);
        const ep = Math.exp(lp - mx);
        const en = Math.exp(ln - mx);
        return ep / (ep + en);
      });
  }

  function trainKNN(X, y, k = 7) {
    return (Xtest) =>
      Xtest.map((q) => {
        const dists = [];
        for (let i = 0; i < X.length; i++) {
          let s = 0;
          const r = X[i];
          for (let j = 0; j < q.length; j++) { const diff = q[j] - r[j]; s += diff * diff; }
          dists.push([s, y[i]]);
        }
        dists.sort((a, b) => a[0] - b[0]);
        let pos = 0;
        const lim = Math.min(k, dists.length);
        for (let i = 0; i < lim; i++) pos += dists[i][1];
        return pos / lim;
      });
  }

  function buildTree(X, targets, weights, indices, depth, maxDepth, minLeaf, featSubset, extraRandom, rng, modeType) {
    let wSum = 0, wySum = 0;
    for (const i of indices) { wSum += weights[i]; wySum += weights[i] * targets[i]; }
    const leafVal = wSum > 0 ? wySum / wSum : 0;

    if (depth >= maxDepth || indices.length < minLeaf * 2) return { leaf: true, val: leafVal };
    let allSame = true;
    const firstT = targets[indices[0]];
    for (let k = 1; k < indices.length; k++) if (targets[indices[k]] !== firstT) { allSame = false; break; }
    if (allSame) return { leaf: true, val: leafVal };

    const d = X[0].length;
    const cols = [];
    for (let j = 0; j < d; j++) cols.push(j);
    if (featSubset < d) {
      for (let i = cols.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [cols[i], cols[j]] = [cols[j], cols[i]];
      }
      cols.length = featSubset;
    }

    let bestGain = 1e-9;
    let bestFeat = -1;
    let bestThresh = 0;

    const parentImpurity = modeType === "gini"
      ? 2 * leafVal * (1 - leafVal)
      : indices.reduce((acc, idx) => acc + weights[idx] * (targets[idx] - leafVal) ** 2, 0) / wSum;

    for (const j of cols) {
      let minV = Infinity, maxV = -Infinity;
      for (const i of indices) {
        const v = X[i][j];
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
      if (maxV - minV < 1e-9) continue;

      const cands = extraRandom
        ? [minV + rng() * (maxV - minV), minV + rng() * (maxV - minV)]
        : [0.2, 0.4, 0.6, 0.8].map((q) => minV + q * (maxV - minV));

      for (const th of cands) {
        let lw = 0, ly = 0, lCount = 0, rw = 0, ry = 0, rCount = 0;
        for (const i of indices) {
          if (X[i][j] <= th) { lw += weights[i]; ly += weights[i] * targets[i]; lCount++; }
          else { rw += weights[i]; ry += weights[i] * targets[i]; rCount++; }
        }
        if (lCount < minLeaf || rCount < minLeaf) continue;
        const lm = ly / lw, rm = ry / rw;
        let childImp;
        if (modeType === "gini") {
          childImp = (lw / wSum) * (2 * lm * (1 - lm)) + (rw / wSum) * (2 * rm * (1 - rm));
        } else {
          let se = 0;
          for (const i of indices) {
            const pred = X[i][j] <= th ? lm : rm;
            se += weights[i] * (targets[i] - pred) ** 2;
          }
          childImp = se / wSum;
        }
        const gain = parentImpurity - childImp;
        if (gain > bestGain) { bestGain = gain; bestFeat = j; bestThresh = th; }
      }
    }

    if (bestFeat === -1) return { leaf: true, val: leafVal };
    const leftIdx = [], rightIdx = [];
    for (const i of indices) (X[i][bestFeat] <= bestThresh ? leftIdx : rightIdx).push(i);
    return {
      leaf: false,
      feat: bestFeat,
      thresh: bestThresh,
      left: buildTree(X, targets, weights, leftIdx, depth + 1, maxDepth, minLeaf, featSubset, extraRandom, rng, modeType),
      right: buildTree(X, targets, weights, rightIdx, depth + 1, maxDepth, minLeaf, featSubset, extraRandom, rng, modeType),
    };
  }

  function evalTree(node, row) {
    let cur = node;
    while (!cur.leaf) cur = row[cur.feat] <= cur.thresh ? cur.left : cur.right;
    return cur.val;
  }

  function trainForest(X, y, nTrees, maxDepth, extraRandom, isRegressor, rng) {
    const n = X.length, d = X[0].length;
    const pos = y.reduce((a, b) => a + b, 0);
    const neg = n - pos;
    const wPos = !isRegressor && pos > 0 ? n / (2 * pos) : 1;
    const wNeg = !isRegressor && neg > 0 ? n / (2 * neg) : 1;
    const weights = y.map((v) => (v === 1 ? wPos : wNeg));
    const featSub = Math.max(3, Math.round(Math.sqrt(d)));
    const trees = [];
    for (let t = 0; t < nTrees; t++) {
      const boot = [];
      for (let i = 0; i < n; i++) boot.push(extraRandom ? i : Math.floor(rng() * n));
      trees.push(buildTree(X, y, weights, boot, 0, maxDepth, 4, featSub, extraRandom, rng, isRegressor ? "mse" : "gini"));
    }
    return (Xtest) => Xtest.map((r) => trees.reduce((s, tr) => s + evalTree(tr, r), 0) / trees.length);
  }

  function trainGBDT(X, y, nEstimators, lr, maxDepth, l2Lambda, rng) {
    const n = X.length, d = X[0].length;
    const pos = y.reduce((a, b) => a + b, 0);
    const baseScore = Math.log(Math.max(1, pos) / Math.max(1, n - pos));
    const raw = new Float64Array(n).fill(baseScore);
    const idxAll = Array.from({ length: n }, (_, i) => i);
    const featSub = Math.max(6, Math.round(0.7 * d));
    const trees = [];

    for (let m = 0; m < nEstimators; m++) {
      const grads = new Array(n);
      const hess = new Array(n);
      for (let i = 0; i < n; i++) {
        const p = sigmoid(raw[i]);
        grads[i] = y[i] - p;
        hess[i] = Math.max(1e-4, p * (1 - p) + (l2Lambda > 0 ? l2Lambda / n : 0));
      }
      const pseudoTargets = grads.map((g, i) => g / hess[i]);
      const tr = buildTree(X, pseudoTargets, hess, idxAll, 0, maxDepth, 5, featSub, false, rng, "mse");
      trees.push(tr);
      for (let i = 0; i < n; i++) raw[i] += lr * evalTree(tr, X[i]);
    }
    return (Xtest) =>
      Xtest.map((r) => {
        let z = baseScore;
        for (const tr of trees) z += lr * evalTree(tr, r);
        return sigmoid(z);
      });
  }

  function trainAdaBoost(X, y, nStumps, rng) {
    const n = X.length, d = X[0].length;
    const w = new Float64Array(n).fill(1 / n);
    const idxAll = Array.from({ length: n }, (_, i) => i);
    const stumps = [];
    for (let m = 0; m < nStumps; m++) {
      const tr = buildTree(X, y, w, idxAll, 0, 1, 3, d, false, rng, "gini");
      let err = 0;
      const preds = X.map((r) => (evalTree(tr, r) >= 0.5 ? 1 : 0));
      for (let i = 0; i < n; i++) if (preds[i] !== y[i]) err += w[i];
      err = Math.max(1e-4, Math.min(0.499, err));
      const alpha = 0.5 * Math.log((1 - err) / err);
      stumps.push({ tr, alpha });
      let wSum = 0;
      for (let i = 0; i < n; i++) {
        w[i] *= Math.exp(preds[i] === y[i] ? -alpha : alpha);
        wSum += w[i];
      }
      for (let i = 0; i < n; i++) w[i] /= wSum;
    }
    return (Xtest) =>
      Xtest.map((r) => {
        let score = 0;
        for (const s of stumps) score += s.alpha * (evalTree(s.tr, r) >= 0.5 ? 1 : -1);
        return sigmoid(2 * score);
      });
  }

  function trainRbfSvm(X, y, rng) {
    const d = X[0].length;
    const nFeat = 48;
    const gamma = 1 / Math.max(1, d);
    const scale = Math.sqrt(2 * gamma);
    const randNorm = () => {
      const u1 = Math.max(1e-8, rng());
      const u2 = rng();
      return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    };
    const W = Array.from({ length: nFeat }, () => Array.from({ length: d }, () => randNorm() * scale));
    const bias = Array.from({ length: nFeat }, () => rng() * 2 * Math.PI);
    const projScale = Math.sqrt(2 / nFeat);
    const mapRbf = (Mat) =>
      Mat.map((row) =>
        W.map((wRow, k) => {
          let dot = bias[k];
          for (let j = 0; j < d; j++) dot += row[j] * wRow[j];
          return projScale * Math.cos(dot);
        })
      );
    const Ztrain = mapRbf(X);
    const clf = trainLogisticRegression(Ztrain, y, 0.8, true, 160);
    return (Xtest) => predictLinear(mapRbf(Xtest), clf.weights, clf.intercept, true);
  }

  function evaluateScores(name, modelType, yTest, scores, threshold = 0.5) {
    let tn = 0, fp = 0, fn = 0, tp = 0;
    let maeSum = 0, mseSum = 0, ySum = 0;
    for (let i = 0; i < yTest.length; i++) {
      const y = yTest[i];
      const s = Math.max(0, Math.min(1, scores[i]));
      const p = s >= threshold ? 1 : 0;
      if (y === 0 && p === 0) tn++;
      else if (y === 0 && p === 1) fp++;
      else if (y === 1 && p === 0) fn++;
      else tp++;
      maeSum += Math.abs(y - s);
      mseSum += (y - s) ** 2;
      ySum += y;
    }
    const n = Math.max(1, yTest.length);
    const yMean = ySum / n;
    const tss = yTest.reduce((acc, y) => acc + (y - yMean) ** 2, 0);
    const r2 = tss > 1e-12 ? 1 - mseSum / tss : 0;

    const pairs = yTest.map((y, i) => ({ y, s: scores[i] })).sort((a, b) => b.s - a.s);
    const totalP = pairs.filter((p) => p.y === 1).length;
    const totalN = n - totalP;
    const fprArr = [0];
    const tprArr = [0];
    let curTp = 0, curFp = 0, auc = 0, prevFpr = 0, prevTpr = 0;
    for (let i = 0; i < pairs.length; i++) {
      if (pairs[i].y === 1) curTp++;
      else curFp++;
      const fpr = totalN ? curFp / totalN : 0;
      const tpr = totalP ? curTp / totalP : 0;
      auc += 0.5 * (fpr - prevFpr) * (tpr + prevTpr);
      prevFpr = fpr;
      prevTpr = tpr;
      if (i % Math.max(1, Math.floor(pairs.length / 35)) === 0 || i === pairs.length - 1) {
        fprArr.push(Number(fpr.toFixed(4)));
        tprArr.push(Number(tpr.toFixed(4)));
      }
    }

    const acc = (tp + tn) / n;
    const prec = tp + fp > 0 ? tp / (tp + fp) : 0;
    const rec = tp + fn > 0 ? tp / (tp + fn) : 0;
    const spec = tn + fp > 0 ? tn / (tn + fp) : 0;
    const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;

    return {
      model: name,
      type: modelType,
      accuracy: Number(acc.toFixed(4)),
      precision: Number(prec.toFixed(4)),
      recall: Number(rec.toFixed(4)),
      specificity: Number(spec.toFixed(4)),
      f1_score: Number(f1.toFixed(4)),
      roc_auc: Number((totalP && totalN ? auc : 0.5).toFixed(4)),
      r2_score: Number(r2.toFixed(4)),
      mae: Number((maeSum / n).toFixed(4)),
      rmse: Number(Math.sqrt(mseSum / n).toFixed(4)),
      confusion_matrix: { tn, fp, fn, tp },
      roc_curve: { fpr: fprArr, tpr: tprArr },
    };
  }

  function fitNamedPredictor(name, X, y, rng) {
    switch (name) {
      case "Logistic Regression": {
        const m = trainLogisticRegression(X, y, 1.0, true, 190);
        return (Xt) => predictLinear(Xt, m.weights, m.intercept, true);
      }
      case "Linear Regression": {
        const m = trainRidge(X, y, 0.05);
        return (Xt) => predictLinear(Xt, m.weights, m.intercept, false);
      }
      case "Ridge Regression": {
        const m = trainRidge(X, y, 10.0);
        return (Xt) => predictLinear(Xt, m.weights, m.intercept, false);
      }
      case "Gaussian Naive Bayes":
        return trainGaussianNB(X, y);
      case "K-Nearest Neighbors (KNN)":
        return trainKNN(X, y, 7);
      case "Decision Tree Classifier": {
        const pos = y.reduce((a, b) => a + b, 0);
        const neg = y.length - pos;
        const w = y.map((v) => (v === 1 ? y.length / (2 * Math.max(1, pos)) : y.length / (2 * Math.max(1, neg))));
        const tr = buildTree(X, y, w, Array.from({ length: X.length }, (_, i) => i), 0, 6, 4, X[0].length, false, rng, "gini");
        return (Xt) => Xt.map((r) => evalTree(tr, r));
      }
      case "Random Forest Classifier":
        return trainForest(X, y, 24, 9, false, false, rng);
      case "Extra Trees Classifier":
        return trainForest(X, y, 24, 10, true, false, rng);
      case "Random Forest Regressor":
        return trainForest(X, y, 24, 9, false, true, rng);
      case "Gradient Boosting Classifier":
        return trainGBDT(X, y, 28, 0.09, 3, 0, rng);
      case "XGBoost Classifier":
        return trainGBDT(X, y, 32, 0.09, 4, 2.0, rng);
      case "AdaBoost Classifier":
        return trainAdaBoost(X, y, 26, rng);
      case "Support Vector Classifier (SVC)":
        return trainRbfSvm(X, y, rng);
      default: {
        const m = trainLogisticRegression(X, y, 1.0, true, 190);
        return (Xt) => predictLinear(Xt, m.weights, m.intercept, true);
      }
    }
  }

  async function trainAll13ClientModels(rows, onProgress) {
    const rng = seededRng(42);
    const yesIdx = [], noIdx = [];
    rows.forEach((r, i) => (r.Attrition === "Yes" ? yesIdx : noIdx).push(i));
    const shuffle = (arr) => {
      for (let i = arr.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [arr[i], arr[j]] = [arr[j], arr[i]];
      }
    };
    shuffle(yesIdx);
    shuffle(noIdx);

    const nTestYes = Math.max(1, Math.round(yesIdx.length * 0.2));
    const nTestNo = Math.max(1, Math.round(noIdx.length * 0.2));
    const testIdx = [...yesIdx.slice(0, nTestYes), ...noIdx.slice(0, nTestNo)];
    const trainIdx = [...yesIdx.slice(nTestYes), ...noIdx.slice(nTestNo)];

    const trainRows = trainIdx.map((i) => rows[i]);
    const testRows = testIdx.map((i) => rows[i]);
    const yTrain = trainRows.map((r) => (r.Attrition === "Yes" ? 1 : 0));
    const yTest = testRows.map((r) => (r.Attrition === "Yes" ? 1 : 0));

    const enc = fitEncoder(trainRows);
    const XTrain = transformRows(trainRows, enc);
    const XTest = transformRows(testRows, enc);

    const modelSpecs = [
      ["Logistic Regression", "Classification"],
      ["Random Forest Classifier", "Classification"],
      ["Gradient Boosting Classifier", "Classification"],
      ["XGBoost Classifier", "Classification"],
      ["Extra Trees Classifier", "Classification"],
      ["AdaBoost Classifier", "Classification"],
      ["Decision Tree Classifier", "Classification"],
      ["Support Vector Classifier (SVC)", "Classification"],
      ["K-Nearest Neighbors (KNN)", "Classification"],
      ["Gaussian Naive Bayes", "Classification"],
      ["Linear Regression", "Regression"],
      ["Ridge Regression", "Regression"],
      ["Random Forest Regressor", "Regression"],
    ];

    const results = [];
    for (let i = 0; i < modelSpecs.length; i++) {
      const [name, mType] = modelSpecs[i];
      if (onProgress) onProgress({ stage: 3, progress: 35 + Math.round(((i + 1) / modelSpecs.length) * 45), label: `Training ${name} (${i + 1}/13)` });
      await yieldToPaint();
      const predFn = fitNamedPredictor(name, XTrain, yTrain, seededRng(42 + i));
      results.push(evaluateScores(name, mType, yTest, predFn(XTest)));
    }

    results.sort((a, b) => (b.roc_auc !== a.roc_auc ? b.roc_auc - a.roc_auc : b.f1_score - a.f1_score));
    const bestCls = results.find((m) => m.type === "Classification") || results[0];
    const bestName = bestCls.model;

    if (onProgress) onProgress({ stage: 4, progress: 86, label: `Refitting ${bestName} on full sheet...` });
    await yieldToPaint();

    // Refit BOTH the actual winning model and balanced LR on 100% of active rows for live Tab 2 + Top 10 predictions
    const fullEnc = fitEncoder(rows);
    const XFull = transformRows(rows, fullEnc);
    const yFull = rows.map((r) => (r.Attrition === "Yes" ? 1 : 0));
    const lrFull = trainLogisticRegression(XFull, yFull, 1.0, true, 190);
    const bestFullFn = fitNamedPredictor(bestName, XFull, yFull, seededRng(101));

    return {
      bestModelName: bestName,
      metricsData: {
        train_size: trainRows.length,
        test_size: testRows.length,
        best_model: bestName,
        models: results,
      },
      modelParams: {
        encoder: fullEnc,
        weights: lrFull.weights,
        intercept: lrFull.intercept,
        bestPredictFn: bestFullFn,
      },
    };
  }

  function analyzeReasons(record, benchmarks, attritionProb) {
    const riskReasons = [];
    const protectiveFactors = [];
    const actions = [];

    const jobRole = String(record.JobRole ?? "");
    const jobLevel = Math.round(safeNum(record.JobLevel, 1));
    const eduLevel = Math.round(safeNum(record.Education, 3));
    const income = safeNum(record.MonthlyIncome, 0);
    const distance = safeNum(record.DistanceFromHome, 0);
    const overtime = String(record.OverTime ?? "No");
    const envSat = Math.round(safeNum(record.EnvironmentSatisfaction, 3));
    const jobSat = Math.round(safeNum(record.JobSatisfaction, 3));
    const wlb = Math.round(safeNum(record.WorkLifeBalance, 3));
    const relSat = Math.round(safeNum(record.RelationshipSatisfaction, 3));
    const jobInv = Math.round(safeNum(record.JobInvolvement, 3));
    const yearsCo = safeNum(record.YearsAtCompany, 0);
    const yearsPromo = safeNum(record.YearsSinceLastPromotion, 0);
    const yearsMgr = safeNum(record.YearsWithCurrManager, 0);
    const numCompanies = Math.round(safeNum(record.NumCompaniesWorked, 1));
    const hike = safeNum(record.PercentSalaryHike, 14);
    const stock = Math.round(safeNum(record.StockOptionLevel, 0));
    const travel = String(record.BusinessTravel ?? "Travel_Rarely");
    const age = Math.round(safeNum(record.Age, 30));
    const marital = String(record.MaritalStatus ?? "Married");

    const roleLevelKey = `${jobRole}|${jobLevel}`;
    const peerMedian =
      benchmarks.role_level_median_income?.[roleLevelKey] ??
      benchmarks.role_median_income?.[jobRole] ??
      benchmarks.overall_median_income ??
      4919;
    const eduMedian = benchmarks.education_median_income?.[String(eduLevel)] ?? benchmarks.overall_median_income ?? 4919;
    const incomeGapPct = peerMedian > 0 ? ((income - peerMedian) / peerMedian) * 100 : 0;

    if (overtime === "Yes") {
      riskReasons.push({ category: "Workload & Hours", severity: "High", title: "Frequent Overtime", detail: "Regular extra hours push burnout up fast and drive early exits." });
      actions.push("Trim recurring overtime or add comp time off after heavy sprints.");
    } else {
      protectiveFactors.push({ category: "Workload & Hours", title: "Standard Hours (No Overtime)", detail: "Steady work hours help keep weekly stress in check." });
    }

    if (distance >= 18) {
      riskReasons.push({ category: "Commute", severity: "High", title: `Long Commute (${Math.round(distance)} km)`, detail: `Travelling ${Math.round(distance)} km each way wears people down over a normal week.` });
      actions.push("Offer hybrid days or travel support to cut down commute fatigue.");
    } else if (distance >= 10) {
      riskReasons.push({ category: "Commute", severity: "Medium", title: `Moderate Commute (${Math.round(distance)} km)`, detail: "A mid-to-long commute adds daily friction, especially alongside overtime." });
    } else if (distance <= 5) {
      protectiveFactors.push({ category: "Commute", title: `Short Commute (${Math.round(distance)} km)`, detail: "Living close to the office removes daily travel drain." });
    }

    if (envSat <= 2) {
      riskReasons.push({ category: "Workplace", severity: envSat === 1 ? "High" : "Medium", title: `Low Environment Rating (${envSat} - ${ORDINAL_LABELS.EnvironmentSatisfaction[envSat] || envSat})`, detail: "Frustration with day-to-day setup, policies, or culture makes people look elsewhere." });
      actions.push("Run a candid 1-on-1 check-in to fix workspace or policy blockers.");
    }
    if (jobSat <= 2) {
      riskReasons.push({ category: "Day-to-Day Work", severity: jobSat === 1 ? "High" : "Medium", title: `Low Job Satisfaction (${jobSat} - ${ORDINAL_LABELS.JobSatisfaction[jobSat] || jobSat})`, detail: "Low fulfillment usually points to a mismatch with actual tasks or growth." });
      actions.push("Shift project scope toward work that fits their core skills.");
    }
    if (wlb <= 2) {
      riskReasons.push({ category: "Work-Life Balance", severity: wlb === 1 ? "High" : "Medium", title: `Tight Work-Life Balance (${wlb} - ${ORDINAL_LABELS.WorkLifeBalance[wlb] || wlb})`, detail: "Little downtime left outside work speeds up turnover within the first couple of years." });
      actions.push("Set clearer after-hours boundaries and flexible scheduling.");
    }
    if (jobInv <= 2) {
      riskReasons.push({ category: "Engagement", severity: "Medium", title: `Low Job Involvement (${jobInv} - ${ORDINAL_LABELS.JobInvolvement[jobInv] || jobInv})`, detail: "Feeling disconnected from project ownership makes leaving mid-project much easier." });
    }
    if (relSat <= 2) {
      riskReasons.push({ category: "Team Rapport", severity: "Medium", title: `Low Team Satisfaction (${relSat} - ${ORDINAL_LABELS.RelationshipSatisfaction[relSat] || relSat})`, detail: "Weak support from peers or managers lowers day-to-day motivation to stay." });
    }
    if (travel === "Travel_Frequently") {
      riskReasons.push({ category: "Travel", severity: "Medium", title: "Frequent Work Travel", detail: "Constant business trips disrupt personal routines and add burnout risk." });
    }

    if (incomeGapPct <= -15) {
      riskReasons.push({ category: "Pay vs. Peers", severity: "High", title: `Underpaid vs. Peers (${Math.abs(incomeGapPct).toFixed(1)}% below median)`, detail: `$${Math.round(income).toLocaleString()}/mo trails the Level ${jobLevel} ${jobRole || "peer"} median ($${Math.round(peerMedian).toLocaleString()}).` });
      actions.push(`Adjust pay closer to the Level ${jobLevel} peer median ($${Math.round(peerMedian).toLocaleString()}/mo).`);
    } else if (incomeGapPct >= 10) {
      protectiveFactors.push({ category: "Pay vs. Peers", title: `Competitive Pay (+${incomeGapPct.toFixed(1)}% above peers)`, detail: `$${Math.round(income).toLocaleString()}/mo sits cleanly ahead of the $${Math.round(peerMedian).toLocaleString()} peer median.` });
    }

    if (hike <= 12 && incomeGapPct < 0) {
      riskReasons.push({ category: "Pay Growth", severity: "Medium", title: `Small Annual Raise (${Math.round(hike)}%)`, detail: "Below-median pay paired with a modest raise makes outside offers hard to ignore." });
    }
    if (stock === 0) {
      riskReasons.push({ category: "Long-Term Upside", severity: "Medium", title: "No Stock Options (Level 0)", detail: "Without equity vesting over time, there is less financial reason to stay through a full cycle." });
      actions.push("Add a 12-to-24-month retention bonus or equity grant.");
    } else if (stock >= 1) {
      protectiveFactors.push({ category: "Long-Term Upside", title: `Active Stock Options (Level ${stock})`, detail: "Vesting equity gives a tangible reason to stick around longer." });
    }

    if (yearsCo <= 2) {
      riskReasons.push({ category: "Early Tenure", severity: yearsCo <= 1 ? "High" : "Medium", title: `0–2 Year Turnover Window (${Math.round(yearsCo)} yrs here)`, detail: "The first two years carry the highest exit rate before habits and trust settle in." });
      actions.push("Pair with a mentor and set clear 90-day growth milestones.");
    } else if (yearsCo >= 6) {
      protectiveFactors.push({ category: "Tenure", title: `Established Tenure (${Math.round(yearsCo)} yrs)`, detail: "Longer time at the company generally goes hand-in-hand with lower exit risk." });
    }

    if (yearsPromo >= 4 && yearsCo >= 4) {
      riskReasons.push({ category: "Growth Path", severity: "Medium", title: `${Math.round(yearsPromo)} Years Since Last Promotion`, detail: "Going years without role growth pushes experienced staff to look outside." });
      actions.push("Map out a concrete next-level skill or promotion timeline.");
    }
    if (numCompanies >= 4) {
      riskReasons.push({ category: "Job History", severity: "Medium", title: `Frequent Past Moves (${numCompanies} companies)`, detail: "Switching teams often in the past usually signals comfort changing jobs again." });
    }
    if (yearsMgr === 0 && yearsCo >= 1) {
      riskReasons.push({ category: "Manager Change", severity: "Low", title: "New Manager (< 1 yr together)", detail: "Recent manager shifts can create uncertainty around expectations." });
    }
    if (age <= 26 && marital == "Single") {
      riskReasons.push({ category: "Mobility", severity: "Low", title: `High Career Mobility (Age ${age}, Single)`, detail: "Early-career single professionals tend to switch roles faster when better pay appears." });
    }

    if (!riskReasons.length) {
      riskReasons.push({ category: "Overall Check", severity: "Low", title: "Low Turnover Signals", detail: "Pay, hours, commute, and satisfaction sit in a healthy range right now." });
    }
    if (!actions.length) {
      actions.push("Keep pay aligned with peers and check in regularly on career goals.");
    }

    const retentionPct = Number(((1 - attritionProb) * 100).toFixed(2));
    const riskPct = Number((attritionProb * 100).toFixed(2));
    const riskTier = riskPct >= 55 ? "High Risk" : riskPct >= 30 ? "Moderate Risk" : "Low Risk";

    return {
      attrition_risk_pct: riskPct,
      retention_pct: retentionPct,
      risk_tier: riskTier,
      peer_median_income: Number(peerMedian.toFixed(2)),
      education_median_income: Number(eduMedian.toFixed(2)),
      income_vs_peer_pct: Number(incomeGapPct.toFixed(2)),
      risk_reasons: riskReasons.slice(0, 6),
      protective_factors: protectiveFactors.slice(0, 4),
      recommended_actions: actions.slice(0, 4),
    };
  }

  function scoreRecord(record) {
    const mp = ACTIVE_STATE.modelParams;
    const defaults = ACTIVE_STATE.overview.benchmarks.defaults;
    const aligned = {};
    for (const f of ALL_FEATURES) {
      const val = record[f];
      aligned[f] = val !== null && val !== undefined && val !== "" ? val : defaults[f];
    }
    const X = transformRows([aligned], mp.encoder);
    const lrProb = predictLinear(X, mp.weights, mp.intercept, true)[0];
    const bestProb = mp.bestPredictFn ? mp.bestPredictFn(X)[0] : lrProb;
    const blended = 0.55 * bestProb + 0.45 * lrProb;
    return Math.max(0.01, Math.min(0.99, blended));
  }

  async function processUploadedRows(rawRows, filename, onProgress) {
    if (!rawRows || !rawRows.length) throw new Error("The uploaded sheet contains 0 rows.");
    if (onProgress) onProgress({ stage: 1, progress: 15, label: `Parsed ${rawRows.length.toLocaleString()} employee rows` });
    await yieldToPaint();

    const cols = Object.keys(rawRows[0]);
    const fallbackDefaults = BASELINE.overview.benchmarks.defaults;
    const missingCols = ALL_FEATURES.filter((f) => !cols.includes(f));

    const cleanedRows = rawRows.map((r) => {
      const copy = { ...r };
      if ("Attrition" in copy && copy.Attrition !== null && copy.Attrition !== undefined && copy.Attrition !== "") {
        copy.Attrition = normalizeAttr(copy.Attrition);
      }
      for (const f of ALL_FEATURES) {
        if (copy[f] === null || copy[f] === undefined || copy[f] === "") copy[f] = fallbackDefaults[f];
      }
      return copy;
    });

    const labeledRows = cleanedRows.filter((r) => r.Attrition === "Yes" || r.Attrition === "No");
    const yesC = labeledRows.filter((r) => r.Attrition === "Yes").length;
    const noC = labeledRows.length - yesC;
    const hasValidTarget = "Attrition" in rawRows[0] && labeledRows.length >= 20 && yesC >= 2 && noC >= 2;

    if (onProgress) onProgress({ stage: 2, progress: 28, label: "Computing Data Info & EDA insights..." });
    await yieldToPaint();

    let retrained = false;
    let retrainNote = "";

    if (hasValidTarget) {
      const trained = await trainAll13ClientModels(labeledRows, onProgress);
      const benchmarks = computeBenchmarks(cleanedRows, fallbackDefaults);
      const dataInfo = computeDataInfo(cleanedRows, cols);
      const eda = computeEdaPayload(cleanedRows);
      ACTIVE_STATE = {
        datasetName: filename,
        retrained: true,
        rows: cleanedRows,
        columns: cols,
        overview: {
          dataset_name: filename,
          retrained: true,
          best_model_name: trained.bestModelName,
          data_info: dataInfo,
          eda,
          models_report: trained.metricsData,
          benchmarks,
          ordinal_labels: ORDINAL_LABELS,
        },
        modelParams: trained.modelParams,
      };
      retrained = true;
      retrainNote = `Trained 13 models on "${filename}" (${trained.bestModelName} led with ${trained.metricsData.models[0].roc_auc.toFixed(4)} ROC-AUC).`;
    } else {
      const benchmarks = computeBenchmarks(cleanedRows, fallbackDefaults);
      const edaRows = cleanedRows.map((r) => ({ ...r, Attrition: scoreRecord(r) >= 0.5 ? "Yes" : "No" }));
      const dataInfo = computeDataInfo(cleanedRows, cols);
      dataInfo.has_attrition_col = false;
      const eda = computeEdaPayload(edaRows);
      ACTIVE_STATE = {
        ...ACTIVE_STATE,
        datasetName: filename,
        retrained: false,
        rows: cleanedRows,
        columns: cols,
        overview: {
          ...ACTIVE_STATE.overview,
          dataset_name: filename,
          retrained: false,
          data_info: dataInfo,
          eda,
          benchmarks,
        },
      };
      retrainNote = `No Attrition column found — scored ${cleanedRows.length.toLocaleString()} employees using ${ACTIVE_STATE.overview.best_model_name} and updated EDA.`;
    }

    if (onProgress) onProgress({ stage: 4, progress: 94, label: "Ranking Top 10 flight risks..." });
    await yieldToPaint();

    const defaults = ACTIVE_STATE.overview.benchmarks.defaults;
    const scored = cleanedRows.map((rec, idx) => {
      const prob = scoreRecord(rec);
      const analysis = analyzeReasons(rec, ACTIVE_STATE.overview.benchmarks, prob);
      const attrs = {};
      for (const f of ALL_FEATURES) attrs[f] = rec[f] ?? defaults[f];
      return {
        rank: 0,
        employee_number: rec.EmployeeNumber ?? idx + 1,
        department: String(rec.Department ?? defaults.Department),
        job_role: String(rec.JobRole ?? defaults.JobRole),
        job_level: Math.round(safeNum(rec.JobLevel, defaults.JobLevel)),
        age: Math.round(safeNum(rec.Age, defaults.Age)),
        monthly_income: safeNum(rec.MonthlyIncome, defaults.MonthlyIncome),
        distance_from_home: safeNum(rec.DistanceFromHome, defaults.DistanceFromHome),
        over_time: String(rec.OverTime ?? defaults.OverTime),
        years_at_company: safeNum(rec.YearsAtCompany, defaults.YearsAtCompany),
        attrition_risk_pct: analysis.attrition_risk_pct,
        retention_pct: analysis.retention_pct,
        risk_tier: analysis.risk_tier,
        top_reasons: analysis.risk_reasons.slice(0, 3).map((r) => r.title),
        analysis,
        attributes: attrs,
      };
    });

    scored.sort((a, b) => b.attrition_risk_pct - a.attrition_risk_pct);
    scored.forEach((s, i) => { s.rank = i + 1; });

    const highRiskCount = scored.filter((s) => s.risk_tier === "High Risk").length;
    const modRiskCount = scored.filter((s) => s.risk_tier === "Moderate Risk").length;
    const avgRetention = Number((scored.reduce((a, s) => a + s.retention_pct, 0) / Math.max(1, scored.length)).toFixed(2));

    if (onProgress) onProgress({ stage: 4, progress: 100, label: "Done!" });

    return {
      filename,
      retrained,
      retrain_note: retrainNote,
      best_model_name: ACTIVE_STATE.overview.best_model_name,
      total_employees: scored.length,
      high_risk_count: highRiskCount,
      moderate_risk_count: modRiskCount,
      avg_retention_pct: avgRetention,
      missing_columns_filled: missingCols,
      top_10: scored.slice(0, 10),
      all_scored: scored,
      data_info: ACTIVE_STATE.overview.data_info,
      eda: ACTIVE_STATE.overview.eda,
      models_report: ACTIVE_STATE.overview.models_report,
      benchmarks: ACTIVE_STATE.overview.benchmarks,
    };
  }

  async function ensureBaselineLoaded() {
    if (BASELINE) return;
    const res = await fetch("static_data/baseline.json");
    if (!res.ok) throw new Error("Failed to load baseline dataset.");
    BASELINE = await res.json();
    resetBaselineState();
  }

  function resetBaselineState() {
    const mp = BASELINE.modelParams;
    ACTIVE_STATE = {
      datasetName: BASELINE.overview.dataset_name,
      retrained: false,
      rows: BASELINE.rows,
      columns: Object.keys(BASELINE.rows[0] || {}),
      overview: JSON.parse(JSON.stringify(BASELINE.overview)),
      modelParams: {
        encoder: mp.encoder,
        weights: mp.weights,
        intercept: mp.intercept,
        bestPredictFn: buildBestPredictorFromSerialized(mp.bestModel),
      },
    };
  }

  async function parseArrayBuffer(buf, filename, onProgress) {
    if (!window.XLSX) throw new Error("Spreadsheet parser (SheetJS) not loaded.");
    if (onProgress) onProgress({ stage: 1, progress: 8, label: `Reading "${filename}"...` });
    await yieldToPaint();
    const wb = window.XLSX.read(buf, { type: "array" });
    const firstSheet = wb.Sheets[wb.SheetNames[0]];
    const rows = window.XLSX.utils.sheet_to_json(firstSheet, { defval: "" });
    return await processUploadedRows(rows, filename, onProgress);
  }

  window.TalentGuardClient = {
    async getOverview() {
      await ensureBaselineLoaded();
      return ACTIVE_STATE.overview;
    },
    async resetBaseline() {
      await ensureBaselineLoaded();
      resetBaselineState();
      return ACTIVE_STATE.overview;
    },
    async getDataFrame(page, pageSize, search, attrition) {
      await ensureBaselineLoaded();
      let filtered = ACTIVE_STATE.rows;
      if ((attrition === "Yes" || attrition === "No") && ACTIVE_STATE.columns.includes("Attrition")) {
        filtered = filtered.filter((r) => normalizeAttr(r.Attrition) === attrition);
      }
      if (search && search.trim()) {
        const q = search.trim().toLowerCase();
        filtered = filtered.filter((r) =>
          Object.values(r).some((v) => String(v ?? "").toLowerCase().includes(q))
        );
      }
      const total = filtered.length;
      const start = (page - 1) * pageSize;
      return {
        dataset_name: ACTIVE_STATE.datasetName,
        total,
        page,
        page_size: pageSize,
        columns: ACTIVE_STATE.columns,
        rows: filtered.slice(start, start + pageSize),
      };
    },
    async predict(attributes) {
      await ensureBaselineLoaded();
      const prob = scoreRecord(attributes);
      const analysis = analyzeReasons(attributes, ACTIVE_STATE.overview.benchmarks, prob);
      return { ...analysis, model_used: ACTIVE_STATE.overview.best_model_name };
    },
    async analyzeSampleExcel(onProgress) {
      await ensureBaselineLoaded();
      if (onProgress) onProgress({ stage: 1, progress: 5, label: "Fetching sample_employees.xlsx..." });
      const res = await fetch("data/sample_employees.xlsx");
      if (!res.ok) throw new Error("Could not fetch bundled sample_employees.xlsx");
      const buf = await res.arrayBuffer();
      return await parseArrayBuffer(buf, "sample_employees.xlsx", onProgress);
    },
    async uploadExcel(file, onProgress) {
      await ensureBaselineLoaded();
      const buf = await file.arrayBuffer();
      return await parseArrayBuffer(buf, file.name || "uploaded.xlsx", onProgress);
    },
  };
})();
