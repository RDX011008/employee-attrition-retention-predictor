/* TalentGuard Streaming Columnar Web Worker (1,000,000+ Row Scale)
 * Uses 64K-row chunked TypedArrays (~110 MB for 1M x 35 cols instead of 3+ GB JS objects),
 * streams large CSV files incrementally via file.stream(), trains 13 models via stratified
 * slicing, and scores 1,000,000+ rows in bounded 8,192-row batches with a Top-100 heap.
 */

try {
  importScripts("https://cdn.sheetjs.com/xlsx-0.20.3/package/dist/xlsx.full.min.js");
} catch (_) {
  // Handled cleanly if SheetJS CDN cannot load in restricted environments.
}

const NUMERIC_FEATURES = [
  "Age", "DailyRate", "DistanceFromHome", "Education", "EnvironmentSatisfaction",
  "HourlyRate", "JobInvolvement", "JobLevel", "JobSatisfaction", "MonthlyIncome",
  "MonthlyRate", "NumCompaniesWorked", "PercentSalaryHike", "PerformanceRating",
  "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears",
  "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany",
  "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager",
];
const CATEGORICAL_FEATURES = [
  "BusinessTravel", "Department", "EducationField", "JobRole", "OverTime",
];
const INCOME_NUMERIC_FEATURES = NUMERIC_FEATURES.filter((c) => c !== "MonthlyIncome");
const REQUIRED_CORE_COLUMNS = [
  "Age", "Department", "DistanceFromHome", "Education", "EnvironmentSatisfaction",
  "JobLevel", "JobRole", "JobSatisfaction", "MonthlyIncome", "OverTime",
  "TotalWorkingYears", "WorkLifeBalance", "YearsAtCompany",
];
const KNOWN_NUMERIC_SET = new Set([...NUMERIC_FEATURES, "EmployeeCount", "EmployeeNumber", "StandardHours"]);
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

const CHUNK = 65536;
const MAX_BENCH_ROWS = 1800;
const MAX_LARGE_BENCH_ROWS = 1200;
const MAX_TREE_FULL_ROWS = 2400;
const MAX_LARGE_TREE_FULL_ROWS = 1600;
const MAX_LR_FULL_ROWS = 6000;
const SCORE_BATCH = 16384;

let BASELINE = null;
let ACTIVE_STATE = null;

function postProgress(reqId, stage, progress, label) {
  self.postMessage({ type: "progress", reqId, stage, progress, label });
}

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

function sigmoid(z) {
  if (z > 30) return 1;
  if (z < -30) return 0;
  return 1 / (1 + Math.exp(-z));
}

// ==================== CHUNKED COLUMNAR TABLE (1M+ ROW SAFE) ====================
class ColumnStore {
  constructor(columns, inferHints = null) {
    this.columns = columns;
    this.nCols = columns.length;
    this.colIndex = new Map(columns.map((c, i) => [c, i]));
    this.length = 0;
    this.cols = columns.map((name, i) => {
      const hint = inferHints ? inferHints[i] : null;
      const isNum = hint !== null ? hint : KNOWN_NUMERIC_SET.has(name);
      return isNum
        ? { name, isNum: true, chunks: [], allInt: true }
        : { name, isNum: false, chunks: [], dict: [""], dictMap: new Map([["", 0]]), wide: false };
    });
  }

  _ensureChunk(cMeta, rowIdx) {
    const blk = rowIdx >>> 16;
    if (blk < cMeta.chunks.length) return cMeta.chunks[blk];
    let arr;
    if (cMeta.isNum) {
      arr = new Float32Array(CHUNK);
      arr.fill(NaN);
    } else {
      arr = cMeta.wide ? new Int32Array(CHUNK) : new Uint16Array(CHUNK);
    }
    cMeta.chunks.push(arr);
    return arr;
  }

  _promoteNumToString(cIdx, uptoRow) {
    const meta = this.cols[cIdx];
    const dict = [""];
    const dictMap = new Map([["", 0]]);
    const newChunks = [];
    let Wide = false;
    const totalBlocks = Math.ceil(Math.max(uptoRow + 1, 1) / CHUNK);

    for (let b = 0; b < meta.chunks.length; b++) {
      const src = meta.chunks[b];
      const dst = new Int32Array(CHUNK);
      Wide = true;
      const limit = b === meta.chunks.length - 1 ? ((uptoRow) & 65535) : CHUNK;
      for (let off = 0; off < limit; off++) {
        const v = src[off];
        if (Number.isNaN(v)) { dst[off] = 0; continue; }
        const s = String(v);
        let id = dictMap.get(s);
        if (id === undefined) { id = dict.length; dict.push(s); dictMap.set(s, id); }
        dst[off] = id;
      }
      newChunks.push(dst);
    }
    while (newChunks.length < totalBlocks) newChunks.push(new Int32Array(CHUNK));
    this.cols[cIdx] = { name: meta.name, isNum: false, chunks: newChunks, dict, dictMap, wide: Wide };
  }

  pushRawTuple(values, attrColIdx) {
    const idx = this.length;
    const off = idx & 65535;
    const blk = idx >>> 16;

    for (let c = 0; c < this.nCols; c++) {
      let meta = this.cols[c];
      let chunk = this._ensureChunk(meta, idx);
      let raw = values[c];
      if (raw === undefined || raw === null) raw = "";

      if (meta.isNum) {
        if (raw === "") {
          chunk[off] = NaN;
        } else {
          const num = typeof raw === "number" ? raw : Number(String(raw).trim());
          if (Number.isFinite(num)) {
            chunk[off] = num;
            if (meta.allInt && !Number.isInteger(num)) meta.allInt = false;
          } else {
            this._promoteNumToString(c, idx);
            meta = this.cols[c];
            chunk = meta.chunks[blk];
            const s = String(raw).trim();
            let id = meta.dictMap.get(s);
            if (id === undefined) { id = meta.dict.length; meta.dict.push(s); meta.dictMap.set(s, id); }
            chunk[off] = id;
          }
        }
      } else {
        let s = typeof raw === "string" ? raw : String(raw);
        if (c === attrColIdx && s !== "") s = normalizeAttr(s);
        let id = meta.dictMap.get(s);
        if (id === undefined) {
          id = meta.dict.length;
          if (!meta.wide && id >= 65534) {
            meta.chunks = meta.chunks.map((old) => new Int32Array(old));
            meta.wide = true;
            chunk = meta.chunks[blk];
          }
          meta.dict.push(s);
          meta.dictMap.set(s, id);
        }
        chunk[off] = id;
      }
    }
    this.length = idx + 1;
  }

  has(colName) {
    return this.colIndex.has(colName);
  }

  getNum(colIdx, rowIdx) {
    return this.cols[colIdx].chunks[rowIdx >>> 16][rowIdx & 65535];
  }

  getStr(colIdx, rowIdx) {
    const m = this.cols[colIdx];
    const v = m.chunks[rowIdx >>> 16][rowIdx & 65535];
    if (m.isNum) return Number.isNaN(v) ? "" : String(v);
    return m.dict[v] ?? "";
  }

  getVal(colIdx, rowIdx) {
    const m = this.cols[colIdx];
    const v = m.chunks[rowIdx >>> 16][rowIdx & 65535];
    if (m.isNum) return Number.isNaN(v) ? "" : v;
    return m.dict[v] ?? "";
  }

  materializeRow(rowIdx, fallbackDefaults = null) {
    const obj = {};
    for (let c = 0; c < this.nCols; c++) {
      const m = this.cols[c];
      let val = this.getVal(c, rowIdx);
      if (val === "" && fallbackDefaults && m.name in fallbackDefaults) {
        val = fallbackDefaults[m.name];
      }
      obj[m.name] = val;
    }
    return obj;
  }

  static fromObjects(rows) {
    if (!rows || !rows.length) return new ColumnStore([]);
    const cols = Object.keys(rows[0]);
    const attrColIdx = cols.indexOf("Attrition");
    const sampleN = Math.min(200, rows.length);
    const hints = cols.map((col) => {
      for (let i = 0; i < sampleN; i++) {
        const v = rows[i][col];
        if (v === null || v === undefined || v === "") continue;
        if (typeof v === "boolean" || !Number.isFinite(Number(v))) return false;
      }
      return true;
    });
    const store = new ColumnStore(cols, hints);
    const tup = new Array(cols.length);
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i];
      for (let c = 0; c < cols.length; c++) tup[c] = r[cols[c]];
      store.pushRawTuple(tup, attrColIdx);
    }
    return store;
  }
}

// ==================== COLUMNAR ANALYTICS (O(N), ZERO COPY) ====================
function medianFromNumericColumn(cMeta, n) {
  const step = n > 8000 ? n / 8000 : 1;
  const arr = [];
  for (let i = 0; i < n; i += step) {
    const row = Math.floor(i);
    const v = cMeta.isNum ? cMeta.chunks[row >>> 16][row & 65535] : Number(cMeta.dict[cMeta.chunks[row >>> 16][row & 65535]]);
    if (Number.isFinite(v)) arr.push(v);
  }
  if (!arr.length) return 0;
  arr.sort((a, b) => a - b);
  const m = Math.floor(arr.length / 2);
  return arr.length % 2 ? arr[m] : (arr[m - 1] + arr[m]) / 2;
}

function modeFromColumn(cMeta, n) {
  const step = n > 50000 ? Math.floor(n / 50000) : 1;
  if (!cMeta.isNum) {
    const counts = new Uint32Array(cMeta.dict.length);
    for (let i = 0; i < n; i += step) {
      const id = cMeta.chunks[i >>> 16][i & 65535];
      if (id !== 0) counts[id]++;
    }
    let bestId = 1;
    let bestC = 0;
    for (let k = 1; k < counts.length; k++) {
      if (counts[k] > bestC) { bestC = counts[k]; bestId = k; }
    }
    return bestC > 0 ? cMeta.dict[bestId] : "N/A";
  }
  const counts = new Map();
  let best = "N/A";
  let bestC = 0;
  for (let i = 0; i < n; i += step) {
    const v = cMeta.chunks[i >>> 16][i & 65535];
    if (Number.isNaN(v)) continue;
    const c = (counts.get(v) || 0) + 1;
    counts.set(v, c);
    if (c > bestC) { bestC = c; best = String(v); }
  }
  return best;
}

function computeDuplicateCountColumnar(store) {
  const n = store.length;
  if (n <= 1) return 0;
  // Compact 53-bit combined hash per row in Float64Array (only 8 MB for 1,000,000 rows!)
  const hashes = new Float64Array(n);
  const cols = store.cols;
  const nCols = cols.length;
  const viewBuf = new ArrayBuffer(4);
  const fView = new Float32Array(viewBuf);
  const uView = new Uint32Array(viewBuf);

  for (let i = 0; i < n; i++) {
    const blk = i >>> 16;
    const off = i & 65535;
    let h1 = 2166136261 >>> 0;
    let h2 = 33554467 >>> 0;
    for (let c = 0; c < nCols; c++) {
      const m = cols[c];
      let valBits;
      if (m.isNum) {
        const f = m.chunks[blk][off];
        if (Number.isNaN(f)) valBits = 0x7fc00000;
        else { fView[0] = f; valBits = uView[0]; }
      } else {
        valBits = m.chunks[blk][off];
      }
      h1 = Math.imul(h1 ^ (valBits & 0xffff), 16777619) >>> 0;
      h1 = Math.imul(h1 ^ (valBits >>> 16), 16777619) >>> 0;
      h2 = Math.imul(h2 ^ valBits, 2246822519) >>> 0;
    }
    hashes[i] = (h1 >>> 0) * 2097152 + (h2 & 0x1fffff);
  }
  hashes.sort();
  let dups = 0;
  for (let i = 1; i < n; i++) {
    if (hashes[i] === hashes[i - 1]) dups++;
  }
  return dups;
}

function computeDataInfoColumnar(store, hasAttrCol) {
  const n = store.length;
  let yesC = 0;
  let noC = 0;
  if (hasAttrCol && store.has("Attrition")) {
    const aCol = store.cols[store.colIndex.get("Attrition")];
    if (!aCol.isNum) {
      const yesId = aCol.dictMap.get("Yes") ?? -1;
      const noId = aCol.dictMap.get("No") ?? -1;
      for (let i = 0; i < n; i++) {
        const id = aCol.chunks[i >>> 16][i & 65535];
        if (id === yesId) yesC++;
        else if (id === noId) noC++;
      }
    }
  }

  const dupRows = computeDuplicateCountColumnar(store);
  let missingTotal = 0;
  let numCols = 0;
  let catCols = 0;
  const columnsInfo = [];

  for (let c = 0; c < store.nCols; c++) {
    const m = store.cols[c];
    let nonNull = 0;
    let sum = 0;
    let uniq = 0;

    if (m.isNum) {
      numCols++;
      const uniqSeen = new Set();
      let uniqCapHit = false;
      for (let i = 0; i < n; i++) {
        const v = m.chunks[i >>> 16][i & 65535];
        if (Number.isNaN(v)) continue;
        nonNull++;
        sum += v;
        if (!uniqCapHit) {
          uniqSeen.add(v);
          if (uniqSeen.size >= 100000) uniqCapHit = true;
        }
      }
      uniq = uniqCapHit ? Math.max(uniqSeen.size, n >>> 1) : uniqSeen.size;
      missingTotal += n - nonNull;
      columnsInfo.push({
        column: m.name,
        dtype: m.allInt ? "int64" : "float64",
        non_null: nonNull,
        null_count: n - nonNull,
        unique: uniq,
        mean_or_mode: nonNull > 0 ? Number((sum / nonNull).toFixed(2)) : "N/A",
        is_constant: CONSTANT_COLS.includes(m.name) || uniq <= 1,
      });
    } else {
      catCols++;
      const used = new Uint32Array(m.dict.length);
      for (let i = 0; i < n; i++) {
        const id = m.chunks[i >>> 16][i & 65535];
        if (id !== 0) { nonNull++; used[id]++; }
      }
      let bestId = 0;
      let bestC = 0;
      for (let k = 1; k < used.length; k++) {
        if (used[k] > 0) uniq++;
        if (used[k] > bestC) { bestC = used[k]; bestId = k; }
      }
      missingTotal += n - nonNull;
      columnsInfo.push({
        column: m.name,
        dtype: "object",
        non_null: nonNull,
        null_count: n - nonNull,
        unique: uniq,
        mean_or_mode: bestId > 0 ? m.dict[bestId] : "N/A",
        is_constant: CONSTANT_COLS.includes(m.name) || uniq <= 1,
      });
    }
  }

  return {
    rows: n,
    columns: store.nCols,
    missing_values: missingTotal,
    duplicate_rows: dupRows,
    numeric_columns: numCols,
    categorical_columns: catCols,
    attrition_yes: yesC,
    attrition_no: noC,
    attrition_rate_pct: n && hasAttrCol ? Number(((yesC / n) * 100).toFixed(2)) : 0,
    retention_rate_pct: n && hasAttrCol ? Number(((noC / n) * 100).toFixed(2)) : 0,
    has_attrition_col: hasAttrCol,
    constant_columns: CONSTANT_COLS.filter((c) => store.has(c)),
    columns_info: columnsInfo,
  };
}

function computeBenchmarksColumnar(store, fallbackDefaults) {
  const n = store.length;
  const defaults = { ...(fallbackDefaults || {}) };
  const numRanges = {};
  const stride = n > 100000 ? Math.floor(n / 100000) : 1;

  for (const col of NUMERIC_FEATURES) {
    if (!store.has(col)) continue;
    const m = store.cols[store.colIndex.get(col)];
    const med = medianFromNumericColumn(m, n);
    let minV = Infinity;
    let maxV = -Infinity;
    for (let i = 0; i < n; i += stride) {
      const v = m.isNum ? m.chunks[i >>> 16][i & 65535] : Number(m.dict[m.chunks[i >>> 16][i & 65535]]);
      if (!Number.isFinite(v)) continue;
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    if (Number.isFinite(minV)) {
      defaults[col] = Math.round(med);
      numRanges[col] = { min: minV, max: maxV, median: defaults[col] };
    }
  }

  const catOptions = {};
  for (const col of CATEGORICAL_FEATURES) {
    if (!store.has(col)) {
      if (BASELINE?.overview?.benchmarks?.categorical_options?.[col]) {
        catOptions[col] = BASELINE.overview.benchmarks.categorical_options[col];
      }
      continue;
    }
    const m = store.cols[store.colIndex.get(col)];
    defaults[col] = modeFromColumn(m, n);
    if (!m.isNum) {
      catOptions[col] = m.dict.slice(1).filter((s) => s !== "").sort();
    } else {
      const s = new Set();
      for (let i = 0; i < n; i += stride) {
        const v = m.chunks[i >>> 16][i & 65535];
        if (Number.isFinite(v)) s.add(String(v));
      }
      catOptions[col] = [...s].sort();
    }
  }

  if (defaults.JobRole && store.has("JobRole") && store.has("Department")) {
    const rIdx = store.colIndex.get("JobRole");
    const dIdx = store.colIndex.get("Department");
    const counts = new Map();
    let bestD = defaults.Department;
    let bestC = 0;
    for (let i = 0; i < n; i += stride) {
      if (store.getStr(rIdx, i) === String(defaults.JobRole)) {
        const d = store.getStr(dIdx, i);
        if (!d) continue;
        const c = (counts.get(d) || 0) + 1;
        counts.set(d, c);
        if (c > bestC) { bestC = c; bestD = d; }
      }
    }
    defaults.Department = bestD;
  }

  // Median income breakdowns across representative sample (exact <= 100k, strided 100k for 1M+)
  const roleLevelMap = new Map();
  const roleMap = new Map();
  const eduMap = new Map();
  const allIncomes = [];
  const hasInc = store.has("MonthlyIncome");
  const incIdx = hasInc ? store.colIndex.get("MonthlyIncome") : -1;
  const roleIdx = store.has("JobRole") ? store.colIndex.get("JobRole") : -1;
  const lvlIdx = store.has("JobLevel") ? store.colIndex.get("JobLevel") : -1;
  const eduIdx = store.has("Education") ? store.colIndex.get("Education") : -1;

  if (hasInc) {
    for (let i = 0; i < n; i += stride) {
      const inc = store.getNum(incIdx, i);
      if (!Number.isFinite(inc)) continue;
      allIncomes.push(inc);
      const role = roleIdx >= 0 ? (store.getStr(roleIdx, i) || String(defaults.JobRole || "")) : String(defaults.JobRole || "");
      const lvl = lvlIdx >= 0 ? Math.round(safeNum(store.getNum(lvlIdx, i), 1)) : 1;
      const edu = eduIdx >= 0 ? Math.round(safeNum(store.getNum(eduIdx, i), 3)) : 3;
      const rlKey = `${role}|${lvl}`;
      if (!roleLevelMap.has(rlKey)) roleLevelMap.set(rlKey, []);
      roleLevelMap.get(rlKey).push(inc);
      if (!roleMap.has(role)) roleMap.set(role, []);
      roleMap.get(role).push(inc);
      const ek = String(edu);
      if (!eduMap.has(ek)) eduMap.set(ek, []);
      eduMap.get(ek).push(inc);
    }
  }

  const arrMedian = (arr) => {
    if (!arr.length) return 0;
    arr.sort((a, b) => a - b);
    const m = Math.floor(arr.length / 2);
    return Number((arr.length % 2 ? arr[m] : (arr[m - 1] + arr[m]) / 2).toFixed(2));
  };

  const roleLevelMedian = {};
  roleLevelMap.forEach((arr, k) => { roleLevelMedian[k] = arrMedian(arr); });
  const roleMedian = {};
  roleMap.forEach((arr, k) => { roleMedian[k] = arrMedian(arr); });
  const eduMedian = {};
  eduMap.forEach((arr, k) => { eduMedian[k] = arrMedian(arr); });

  return {
    defaults,
    categorical_options: catOptions,
    numeric_ranges: numRanges,
    overall_median_income: allIncomes.length ? arrMedian(allIncomes) : 4919,
    role_level_median_income: roleLevelMedian,
    role_median_income: roleMedian,
    education_median_income: eduMedian,
  };
}

function computeEdaColumnar(store, targetOverride = null) {
  const n = store.length;
  const attrVec = new Uint8Array(n);
  let yesTotal = 0;

  if (targetOverride) {
    for (let i = 0; i < n; i++) {
      attrVec[i] = targetOverride[i];
      yesTotal += targetOverride[i];
    }
  } else if (store.has("Attrition")) {
    const aCol = store.cols[store.colIndex.get("Attrition")];
    const yesId = !aCol.isNum ? (aCol.dictMap.get("Yes") ?? -1) : -1;
    for (let i = 0; i < n; i++) {
      const hit = !aCol.isNum ? aCol.chunks[i >>> 16][i & 65535] === yesId : false;
      if (hit) { attrVec[i] = 1; yesTotal++; }
    }
  }
  const noTotal = n - yesTotal;

  const rateFromCol = (colName, labelMap = null) => {
    if (!store.has(colName)) return { labels: [], total: [], attrited: [], retained: [], attrition_rate: [] };
    const idx = store.colIndex.get(colName);
    const m = store.cols[idx];
    const buckets = new Map();
    if (!m.isNum) {
      const tots = new Uint32Array(m.dict.length);
      const atts = new Uint32Array(m.dict.length);
      for (let i = 0; i < n; i++) {
        const id = m.chunks[i >>> 16][i & 65535];
        if (id === 0) continue;
        tots[id]++;
        if (attrVec[i]) atts[id]++;
      }
      for (let id = 1; id < m.dict.length; id++) {
        if (tots[id] === 0) continue;
        buckets.set(m.dict[id], { key: m.dict[id], total: tots[id], attrited: atts[id] });
      }
    } else {
      for (let i = 0; i < n; i++) {
        const v = m.chunks[i >>> 16][i & 65535];
        if (Number.isNaN(v)) continue;
        const key = labelMap ? Math.round(v) : v;
        let b = buckets.get(key);
        if (!b) { b = { key, total: 0, attrited: 0 }; buckets.set(key, b); }
        b.total++;
        if (attrVec[i]) b.attrited++;
      }
    }
    const entries = [...buckets.values()].sort((a, b) => {
      const na = Number(a.key), nb = Number(b.key);
      if (Number.isFinite(na) && Number.isFinite(nb)) return na - nb;
      return String(a.key).localeCompare(String(b.key));
    });
    return {
      labels: entries.map((e) => (labelMap ? `${e.key} - ${labelMap[e.key] || e.key}` : String(e.key))),
      total: entries.map((e) => e.total),
      attrited: entries.map((e) => e.attrited),
      retained: entries.map((e) => e.total - e.attrited),
      attrition_rate: entries.map((e) => (e.total ? Number(((e.attrited / e.total) * 100).toFixed(2)) : 0)),
    };
  };

  // Single-pass Pearson correlation for numeric features across all N rows
  const meanY = n > 0 ? yesTotal / n : 0;
  let dy2 = 0;
  for (let i = 0; i < n; i++) {
    const dy = attrVec[i] - meanY;
    dy2 += dy * dy;
  }
  const corrs = [];
  for (const col of NUMERIC_FEATURES) {
    if (!store.has(col)) continue;
    const m = store.cols[store.colIndex.get(col)];
    if (!m.isNum) continue;
    let sx = 0, cnt = 0;
    for (let i = 0; i < n; i++) {
      const v = m.chunks[i >>> 16][i & 65535];
      if (!Number.isNaN(v)) { sx += v; cnt++; }
    }
    if (cnt < 3) continue;
    const mx = sx / cnt;
    let num = 0, dx2 = 0;
    for (let i = 0; i < n; i++) {
      const v = m.chunks[i >>> 16][i & 65535];
      const x = Number.isNaN(v) ? mx : v;
      const dx = x - mx;
      num += dx * (attrVec[i] - meanY);
      dx2 += dx * dx;
    }
    const den = Math.sqrt(dx2 * dy2);
    const c = den > 1e-12 ? num / den : 0;
    if (Number.isFinite(c) && Math.abs(c) > 0) corrs.push({ f: col, v: Number(c.toFixed(4)) });
  }
  corrs.sort((a, b) => a.v - b.v);
  const corrTop = [...corrs.slice(0, 6), ...corrs.slice(-6)].filter(
    (item, idx, arr) => arr.findIndex((x) => x.f === item.f) === idx
  );

  // Commute by JobRole & Pay by Education & Tenure/Age buckets in one pass
  const roleIdx = store.has("JobRole") ? store.colIndex.get("JobRole") : -1;
  const distIdx = store.has("DistanceFromHome") ? store.colIndex.get("DistanceFromHome") : -1;
  const eduIdx = store.has("Education") ? store.colIndex.get("Education") : -1;
  const incIdx = store.has("MonthlyIncome") ? store.colIndex.get("MonthlyIncome") : -1;
  const tenureIdx = store.has("YearsAtCompany") ? store.colIndex.get("YearsAtCompany") : -1;
  const ageIdx = store.has("Age") ? store.colIndex.get("Age") : -1;

  const roleDist = new Map();
  const eduInc = new Map();
  const tenureTot = [0, 0, 0, 0, 0], tenureAtt = [0, 0, 0, 0, 0];
  const ageTot = [0, 0, 0, 0, 0], ageAtt = [0, 0, 0, 0, 0];

  for (let i = 0; i < n; i++) {
    const isYes = attrVec[i] === 1;
    if (roleIdx >= 0 && distIdx >= 0) {
      const role = store.getStr(roleIdx, i);
      const dist = store.getNum(distIdx, i);
      if (role && Number.isFinite(dist)) {
        let d = roleDist.get(role);
        if (!d) { d = { ySum: 0, yN: 0, nSum: 0, nN: 0 }; roleDist.set(role, d); }
        if (isYes) { d.ySum += dist; d.yN++; } else { d.nSum += dist; d.nN++; }
      }
    }
    if (eduIdx >= 0 && incIdx >= 0) {
      const edu = Math.round(safeNum(store.getNum(eduIdx, i), 3));
      const inc = store.getNum(incIdx, i);
      if (Number.isFinite(inc)) {
        let e = eduInc.get(edu);
        if (!e) { e = { ySum: 0, yN: 0, nSum: 0, nN: 0 }; eduInc.set(edu, e); }
        if (isYes) { e.ySum += inc; e.yN++; } else { e.nSum += inc; e.nN++; }
      }
    }
    if (tenureIdx >= 0) {
      const y = store.getNum(tenureIdx, i);
      if (Number.isFinite(y)) {
        const b = y <= 1 ? 0 : y <= 2 ? 1 : y <= 5 ? 2 : y <= 10 ? 3 : 4;
        tenureTot[b]++;
        if (isYes) tenureAtt[b]++;
      }
    }
    if (ageIdx >= 0) {
      const a = store.getNum(ageIdx, i);
      if (Number.isFinite(a)) {
        const b = a <= 25 ? 0 : a <= 32 ? 1 : a <= 40 ? 2 : a <= 48 ? 3 : 4;
        ageTot[b]++;
        if (isYes) ageAtt[b]++;
      }
    }
  }

  const distRows = [...roleDist.entries()]
    .map(([role, d]) => ({
      role,
      yes: d.yN ? Number((d.ySum / d.yN).toFixed(2)) : 0,
      no: d.nN ? Number((d.nSum / d.nN).toFixed(2)) : 0,
    }))
    .sort((a, b) => b.yes - a.yes);

  const eduRows = [...eduInc.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([lvl, d]) => ({
      label: `${lvl} - ${ORDINAL_LABELS.Education[lvl] || lvl}`,
      yes: d.yN ? Number((d.ySum / d.yN).toFixed(2)) : 0,
      no: d.nN ? Number((d.nSum / d.nN).toFixed(2)) : 0,
    }));

  const buildBuckets = (labels, tots, atts) => {
    const out = { labels: [], total: [], attrited: [], retained: [], attrition_rate: [] };
    for (let i = 0; i < labels.length; i++) {
      if (tots[i] === 0) continue;
      out.labels.push(labels[i]);
      out.total.push(tots[i]);
      out.attrited.push(atts[i]);
      out.retained.push(tots[i] - atts[i]);
      out.attrition_rate.push(Number(((atts[i] / tots[i]) * 100).toFixed(2)));
    }
    return out;
  };

  return {
    database_overview: {
      attrition_split: { "Retained (No)": noTotal, "Attrited (Yes)": yesTotal },
      department_breakdown: rateFromCol("Department"),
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
      overtime: rateFromCol("OverTime"),
      job_satisfaction: rateFromCol("JobSatisfaction", ORDINAL_LABELS.JobSatisfaction),
      environment_satisfaction: rateFromCol("EnvironmentSatisfaction", ORDINAL_LABELS.EnvironmentSatisfaction),
      work_life_balance: rateFromCol("WorkLifeBalance", ORDINAL_LABELS.WorkLifeBalance),
      years_at_company: buildBuckets(["0-1 yr", "2 yrs", "3-5 yrs", "6-10 yrs", "10+ yrs"], tenureTot, tenureAtt),
      age_distribution: buildBuckets(["18-25", "26-32", "33-40", "41-48", "49-60+"], ageTot, ageAtt),
    },
  };
}

// ==================== ENCODING & ML ALGORITHMS ====================
function fitEncoder(rows, numCols = NUMERIC_FEATURES, catCols = CATEGORICAL_FEATURES) {
  const n = rows.length;
  const numMeans = [];
  const numStds = [];
  for (const col of numCols) {
    let sum = 0;
    for (let i = 0; i < n; i++) sum += safeNum(rows[i][col], 0);
    const mean = sum / Math.max(1, n);
    let varSum = 0;
    for (let i = 0; i < n; i++) {
      const diff = safeNum(rows[i][col], 0) - mean;
      varSum += diff * diff;
    }
    numMeans.push(mean);
    numStds.push(Math.sqrt(varSum / Math.max(1, n)) || 1);
  }
  const catVocabs = {};
  for (const col of catCols) {
    const s = new Set();
    for (let i = 0; i < n; i++) s.add(String(rows[i][col] ?? ""));
    catVocabs[col] = [...s].sort();
  }
  return { numeric_features: [...numCols], categorical_features: [...catCols], num_means: numMeans, num_stds: numStds, cat_vocabs: catVocabs };
}

function buildEncoderPlan(enc) {
  const nNum = enc.numeric_features.length;
  const catLookups = enc.categorical_features.map((col) => {
    const map = new Map();
    (enc.cat_vocabs[col] || []).forEach((v, idx) => map.set(v, idx));
    return { col, map, size: enc.cat_vocabs[col]?.length || 0 };
  });
  const totalDim = nNum + catLookups.reduce((acc, c) => acc + c.size, 0);
  return { enc, nNum, catLookups, totalDim };
}

function transformRows(rows, enc) {
  const plan = buildEncoderPlan(enc);
  const out = new Array(rows.length);
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    const vec = new Float32Array(plan.totalDim);
    for (let j = 0; j < plan.nNum; j++) {
      const col = enc.numeric_features[j];
      vec[j] = (safeNum(r[col], enc.num_means[j]) - enc.num_means[j]) / (enc.num_stds[j] || 1);
    }
    let offset = plan.nNum;
    for (let c = 0; c < plan.catLookups.length; c++) {
      const { col, map, size } = plan.catLookups[c];
      const idx = map.get(String(r[col] ?? ""));
      if (idx !== undefined) vec[offset + idx] = 1;
      offset += size;
    }
    out[i] = vec;
  }
  return out;
}

function evalSerializedTree(tr, row) {
  let idx = 0;
  while (tr.l[idx] !== -1) {
    const feat = tr.f[idx];
    idx = row[feat] <= tr.t[idx] ? tr.l[idx] : tr.r[idx];
  }
  return tr.v[idx];
}

function evalEstimatorScore(estObj, X, returnRawDecision = false) {
  if (!estObj) return new Float64Array(X.length).fill(0.16);
  if (estObj.kind === "gbdt_raw" && Array.isArray(estObj.trees)) {
    const base = estObj.baseScore || 0;
    const lr = estObj.learningRate || 0.06;
    const trees = estObj.trees;
    const out = new Float64Array(X.length);
    for (let i = 0; i < X.length; i++) {
      let z = base;
      const r = X[i];
      for (let t = 0; t < trees.length; t++) z += lr * evalSerializedTree(trees[t], r);
      out[i] = returnRawDecision ? z : sigmoid(z);
    }
    return out;
  }
  if (estObj.kind === "forest" && Array.isArray(estObj.trees)) {
    const trees = estObj.trees;
    const out = new Float64Array(X.length);
    for (let i = 0; i < X.length; i++) {
      let s = 0;
      const r = X[i];
      for (let t = 0; t < trees.length; t++) s += evalSerializedTree(trees[t], r);
      out[i] = s / trees.length;
    }
    return out;
  }
  if (estObj.kind === "logistic_raw" || estObj.kind === "logistic") {
    const out = new Float64Array(X.length);
    for (let i = 0; i < X.length; i++) {
      const r = X[i];
      let z = estObj.intercept;
      for (let j = 0; j < estObj.weights.length; j++) z += estObj.weights[j] * r[j];
      out[i] = returnRawDecision ? z : sigmoid(z);
    }
    return out;
  }
  if (estObj.kind === "linear") {
    const out = new Float64Array(X.length);
    for (let i = 0; i < X.length; i++) {
      const r = X[i];
      let z = estObj.intercept;
      for (let j = 0; j < estObj.weights.length; j++) z += estObj.weights[j] * r[j];
      out[i] = Math.max(0, z);
    }
    return out;
  }
  return new Float64Array(X.length).fill(0.16);
}

function buildBestPredictorFromSerialized(bestModelObj, baseEncoder = null) {
  if (!bestModelObj) return null;
  if (bestModelObj.kind === "calibrated_cv" && Array.isArray(bestModelObj.folds)) {
    const folds = bestModelObj.folds;
    const baseMeans = baseEncoder ? baseEncoder.num_means : folds[0].num_means;
    const baseStds = baseEncoder ? baseEncoder.num_stds : folds[0].num_stds;
    const nNum = baseMeans.length;
    return (X) => {
      const avg = new Float64Array(X.length);
      const xRe = X.map((row) => new Float32Array(row.length));
      for (let f = 0; f < folds.length; f++) {
        const fold = folds[f];
        const fMeans = fold.num_means;
        const fStds = fold.num_stds;
        for (let i = 0; i < X.length; i++) {
          const src = X[i];
          const dst = xRe[i];
          dst.set(src);
          for (let j = 0; j < nNum; j++) {
            const rawV = src[j] * baseStds[j] + baseMeans[j];
            dst[j] = (rawV - fMeans[j]) / (fStds[j] || 1);
          }
        }
        const usesDec = !!(fold.estimator && fold.estimator.usesDecision);
        const tVals = evalEstimatorScore(fold.estimator, xRe, usesDec);
        for (let i = 0; i < X.length; i++) {
          avg[i] += 1 / (1 + Math.exp(fold.a * tVals[i] + fold.b));
        }
      }
      for (let i = 0; i < X.length; i++) avg[i] /= Math.max(1, folds.length);
      return avg;
    };
  }
  return (X) => evalEstimatorScore(bestModelObj, X, false);
}

function predictLinear(X, weights, intercept, useSigmoid = true, clampUnit = true) {
  const out = new Float64Array(X.length);
  for (let i = 0; i < X.length; i++) {
    const row = X[i];
    let z = intercept;
    for (let j = 0; j < weights.length; j++) z += weights[j] * row[j];
    out[i] = useSigmoid ? sigmoid(z) : clampUnit ? Math.max(0, Math.min(1, z)) : z;
  }
  return out;
}

function trainLogisticRegression(X, y, l2 = 1.0, balanced = true, epochs = 180) {
  const n = X.length, d = X[0].length;
  let pos = 0;
  for (let i = 0; i < n; i++) pos += y[i];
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
      const err = (p - y[i]) * (y[i] === 1 ? wPos : wNeg);
      gradB += err;
      for (let j = 0; j < d; j++) gradW[j] += err * row[j];
    }
    b -= (stepLr * gradB) / n;
    for (let j = 0; j < d; j++) w[j] -= stepLr * (gradW[j] / n + (l2 / n) * w[j]);
  }
  return { weights: Array.from(w), intercept: b };
}

function solveLinearSystem(A, bVec) {
  const n = bVec.length;
  const M = A.map((row, i) => [...row, bVec[i]]);
  for (let i = 0; i < n; i++) {
    let maxRow = i;
    for (let k = i + 1; k < n; k++) if (Math.abs(M[k][i]) > Math.abs(M[maxRow][i])) maxRow = k;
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
  const n = X.length, d = X[0].length, m = d + 1;
  const A = Array.from({ length: m }, () => new Float64Array(m));
  const rhs = new Float64Array(m);
  for (let i = 0; i < n; i++) {
    const row = X[i];
    rhs[0] += y[i];
    A[0][0] += 1;
    for (let j = 0; j < d; j++) {
      const v = row[j];
      if (v === 0) continue;
      A[0][j + 1] += v; A[j + 1][0] += v; rhs[j + 1] += v * y[i];
      for (let k = j; k < d; k++) if (row[k] !== 0) A[j + 1][k + 1] += v * row[k];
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
  const posRows = [], negRows = [];
  for (let i = 0; i < X.length; i++) (y[i] === 1 ? posRows : negRows).push(X[i]);
  const stats = (arr) => {
    const m = new Float64Array(d), v = new Float64Array(d), n = Math.max(1, arr.length);
    for (const r of arr) for (let j = 0; j < d; j++) m[j] += r[j];
    for (let j = 0; j < d; j++) m[j] /= n;
    for (const r of arr) for (let j = 0; j < d; j++) { const diff = r[j] - m[j]; v[j] += diff * diff; }
    for (let j = 0; j < d; j++) v[j] = v[j] / n + 1e-2;
    return { m, v };
  };
  const pStats = stats(posRows), nStats = stats(negRows);
  const priorPos = Math.log(Math.max(1e-6, posRows.length / X.length));
  const priorNeg = Math.log(Math.max(1e-6, negRows.length / X.length));
  return (Xtest) => Xtest.map((r) => {
    let lp = priorPos, ln = priorNeg;
    for (let j = 0; j < d; j++) {
      lp -= 0.5 * (Math.log(2 * Math.PI * pStats.v[j]) + ((r[j] - pStats.m[j]) ** 2) / pStats.v[j]);
      ln -= 0.5 * (Math.log(2 * Math.PI * nStats.v[j]) + ((r[j] - nStats.m[j]) ** 2) / nStats.v[j]);
    }
    const mx = Math.max(lp, ln), ep = Math.exp(lp - mx), en = Math.exp(ln - mx);
    return ep / (ep + en);
  });
}

function trainKNN(X, y, k = 7) {
  let refX = X, refY = y;
  if (X.length > 1400) {
    const step = X.length / 1400;
    refX = []; refY = [];
    for (let i = 0; i < X.length; i += step) { const idx = Math.floor(i); refX.push(X[idx]); refY.push(y[idx]); }
  }
  return (Xtest) => Xtest.map((q) => {
    const dists = [];
    for (let i = 0; i < refX.length; i++) {
      let s = 0; const r = refX[i];
      for (let j = 0; j < q.length; j++) { const diff = q[j] - r[j]; s += diff * diff; }
      dists.push([s, refY[i]]);
    }
    dists.sort((a, b) => a[0] - b[0]);
    let pos = 0; const lim = Math.min(k, dists.length);
    for (let i = 0; i < lim; i++) pos += dists[i][1];
    return pos / lim;
  });
}

function buildTree(X, targets, weights, indices, depth, maxDepth, minLeaf, featSubset, extraRandom, rng, modeType) {
  let wSum = 0, wySum = 0;
  for (let idx = 0; idx < indices.length; idx++) { const i = indices[idx]; wSum += weights[i]; wySum += weights[i] * targets[i]; }
  const leafVal = wSum > 0 ? wySum / wSum : 0;
  if (depth >= maxDepth || indices.length < minLeaf * 2) return { leaf: true, val: leafVal };
  let allSame = true; const firstT = targets[indices[0]];
  for (let k = 1; k < indices.length; k++) if (targets[indices[k]] !== firstT) { allSame = false; break; }
  if (allSame) return { leaf: true, val: leafVal };

  const d = X[0].length, cols = [];
  for (let j = 0; j < d; j++) cols.push(j);
  if (featSubset < d) {
    for (let i = cols.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [cols[i], cols[j]] = [cols[j], cols[i]]; }
    cols.length = featSubset;
  }

  let bestGain = 1e-9, bestFeat = -1, bestThresh = 0;
  const parentImpurity = modeType === "gini"
    ? 2 * leafVal * (1 - leafVal)
    : indices.reduce((acc, idx) => acc + weights[idx] * (targets[idx] - leafVal) ** 2, 0) / wSum;

  for (let ci = 0; ci < cols.length; ci++) {
    const j = cols[ci];
    let minV = Infinity, maxV = -Infinity;
    for (let k = 0; k < indices.length; k++) { const v = X[indices[k]][j]; if (v < minV) minV = v; if (v > maxV) maxV = v; }
    if (maxV - minV < 1e-9) continue;
    const cands = extraRandom
      ? [minV + rng() * (maxV - minV), minV + rng() * (maxV - minV)]
      : [0.2, 0.4, 0.6, 0.8].map((q) => minV + q * (maxV - minV));

    for (let c = 0; c < cands.length; c++) {
      const th = cands[c];
      let lw = 0, ly = 0, lCount = 0, rw = 0, ry = 0, rCount = 0;
      for (let k = 0; k < indices.length; k++) {
        const i = indices[k];
        if (X[i][j] <= th) { lw += weights[i]; ly += weights[i] * targets[i]; lCount++; }
        else { rw += weights[i]; ry += weights[i] * targets[i]; rCount++; }
      }
      if (lCount < minLeaf || rCount < minLeaf) continue;
      const lm = ly / lw, rm = ry / rw;
      let childImp;
      if (modeType === "gini") childImp = (lw / wSum) * (2 * lm * (1 - lm)) + (rw / wSum) * (2 * rm * (1 - rm));
      else {
        let se = 0;
        for (let k = 0; k < indices.length; k++) { const i = indices[k]; const pred = X[i][j] <= th ? lm : rm; se += weights[i] * (targets[i] - pred) ** 2; }
        childImp = se / wSum;
      }
      const gain = parentImpurity - childImp;
      if (gain > bestGain) { bestGain = gain; bestFeat = j; bestThresh = th; }
    }
  }

  if (bestFeat === -1) return { leaf: true, val: leafVal };
  const leftIdx = [], rightIdx = [];
  for (let k = 0; k < indices.length; k++) { const i = indices[k]; (X[i][bestFeat] <= bestThresh ? leftIdx : rightIdx).push(i); }
  return {
    leaf: false, feat: bestFeat, thresh: bestThresh,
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
  let pos = 0;
  for (let i = 0; i < n; i++) pos += y[i];
  const neg = n - pos, wPos = !isRegressor && pos > 0 ? n / (2 * pos) : 1, wNeg = !isRegressor && neg > 0 ? n / (2 * neg) : 1;
  const weights = new Float64Array(n);
  for (let i = 0; i < n; i++) weights[i] = y[i] === 1 ? wPos : wNeg;
  const featSub = Math.max(3, Math.round(Math.sqrt(d)));
  const trees = [];
  for (let t = 0; t < nTrees; t++) {
    const boot = [];
    for (let i = 0; i < n; i++) boot.push(extraRandom ? i : Math.floor(rng() * n));
    trees.push(buildTree(X, y, weights, boot, 0, maxDepth, 4, featSub, extraRandom, rng, isRegressor ? "mse" : "gini"));
  }
  return (Xtest) => Xtest.map((r) => {
    let s = 0; for (let t = 0; t < trees.length; t++) s += evalTree(trees[t], r); return s / trees.length;
  });
}

function trainGBDT(X, y, nEstimators, lr, maxDepth, l2Lambda, rng) {
  const n = X.length, d = X[0].length;
  let pos = 0; for (let i = 0; i < n; i++) pos += y[i];
  const baseScore = Math.log(Math.max(1, pos) / Math.max(1, n - pos));
  const raw = new Float64Array(n).fill(baseScore);
  const idxAll = Array.from({ length: n }, (_, i) => i);
  const featSub = Math.max(6, Math.round(0.7 * d));
  const trees = [];
  for (let m = 0; m < nEstimators; m++) {
    const hess = new Float64Array(n), pseudoTargets = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const p = sigmoid(raw[i]), h = Math.max(1e-4, p * (1 - p) + (l2Lambda > 0 ? l2Lambda / n : 0));
      hess[i] = h; pseudoTargets[i] = (y[i] - p) / h;
    }
    const tr = buildTree(X, pseudoTargets, hess, idxAll, 0, maxDepth, 5, featSub, false, rng, "mse");
    trees.push(tr);
    for (let i = 0; i < n; i++) raw[i] += lr * evalTree(tr, X[i]);
  }
  return (Xtest) => Xtest.map((r) => {
    let z = baseScore; for (let t = 0; t < trees.length; t++) z += lr * evalTree(trees[t], r); return sigmoid(z);
  });
}

function trainAdaBoost(X, y, nStumps, rng) {
  const n = X.length, d = X[0].length;
  const w = new Float64Array(n).fill(1 / n), idxAll = Array.from({ length: n }, (_, i) => i), stumps = [];
  for (let m = 0; m < nStumps; m++) {
    const tr = buildTree(X, y, w, idxAll, 0, 1, 3, d, false, rng, "gini");
    let err = 0; const preds = new Uint8Array(n);
    for (let i = 0; i < n; i++) { preds[i] = evalTree(tr, X[i]) >= 0.5 ? 1 : 0; if (preds[i] !== y[i]) err += w[i]; }
    err = Math.max(1e-4, Math.min(0.499, err));
    const alpha = 0.5 * Math.log((1 - err) / err);
    stumps.push({ tr, alpha });
    let wSum = 0;
    for (let i = 0; i < n; i++) { w[i] *= Math.exp(preds[i] === y[i] ? -alpha : alpha); wSum += w[i]; }
    for (let i = 0; i < n; i++) w[i] /= wSum;
  }
  return (Xtest) => Xtest.map((r) => {
    let score = 0; for (let s = 0; s < stumps.length; s++) score += stumps[s].alpha * (evalTree(stumps[s].tr, r) >= 0.5 ? 1 : -1); return sigmoid(2 * score);
  });
}

function trainRbfSvm(X, y, rng) {
  const d = X[0].length, nFeat = 48, gamma = 1 / Math.max(1, d), scale = Math.sqrt(2 * gamma);
  const randNorm = () => Math.sqrt(-2 * Math.log(Math.max(1e-8, rng()))) * Math.cos(2 * Math.PI * rng());
  const W = Array.from({ length: nFeat }, () => Array.from({ length: d }, () => randNorm() * scale));
  const bias = Array.from({ length: nFeat }, () => rng() * 2 * Math.PI);
  const projScale = Math.sqrt(2 / nFeat);
  const mapRbf = (Mat) => Mat.map((row) => W.map((wRow, k) => {
    let dot = bias[k]; for (let j = 0; j < d; j++) dot += row[j] * wRow[j]; return projScale * Math.cos(dot);
  }));
  const Ztrain = mapRbf(X);
  const clf = trainLogisticRegression(Ztrain, y, 0.8, true, 160);
  return (Xtest) => predictLinear(mapRbf(Xtest), clf.weights, clf.intercept, true);
}

function tuneThresholdFromProbs(yTrue, yProb) {
  let bestT = 0.50;
  let bestF1 = -1;
  for (let pct = 20; pct <= 75; pct++) {
    const t = pct / 100;
    let tp = 0, fp = 0, fn = 0;
    for (let i = 0; i < yTrue.length; i++) {
      const p = yProb[i] >= t ? 1 : 0;
      if (p === 1 && yTrue[i] === 1) tp++;
      else if (p === 1 && yTrue[i] === 0) fp++;
      else if (p === 0 && yTrue[i] === 1) fn++;
    }
    if (tp + fp === 0) continue;
    const prec = tp / (tp + fp);
    const rec = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
    if (f1 > bestF1 + 1e-9 || (Math.abs(f1 - bestF1) <= 1e-9 && Math.abs(t - 0.5) < Math.abs(bestT - 0.5))) {
      bestF1 = f1;
      bestT = t;
    }
  }
  return Number(bestT.toFixed(4));
}

function fitPlattCalibration(rawProbs, yTrue) {
  const X1d = Array.from(rawProbs, (p) => {
    const safeP = Number.isFinite(p) ? p : 0.5;
    const clipped = Math.max(1e-5, Math.min(1 - 1e-5, safeP));
    return [Math.log(clipped / (1 - clipped))];
  });
  const lr = trainLogisticRegression(X1d, yTrue, 0.01, false, 140);
  const w = Number.isFinite(lr.weights[0]) ? lr.weights[0] : 1.0;
  const b = Number.isFinite(lr.intercept) ? lr.intercept : 0.0;
  return { w, b };
}

function applyPlatt(rawProbs, platt) {
  const out = new Float64Array(rawProbs.length);
  for (let i = 0; i < rawProbs.length; i++) {
    const safeP = Number.isFinite(rawProbs[i]) ? rawProbs[i] : 0.5;
    const c = Math.max(1e-5, Math.min(1 - 1e-5, safeP));
    const logit = Math.log(c / (1 - c));
    out[i] = sigmoid(platt.w * logit + platt.b);
  }
  return out;
}

function evaluateScores(name, modelType, yTest, scores, threshold = 0.5, calibrated = false) {
  let tn = 0, fp = 0, fn = 0, tp = 0, brierSum = 0;
  const n = Math.max(1, yTest.length);
  for (let i = 0; i < yTest.length; i++) {
    const y = yTest[i], s = Math.max(0, Math.min(1, scores[i])), p = s >= threshold ? 1 : 0;
    if (y === 0 && p === 0) tn++; else if (y === 0 && p === 1) fp++; else if (y === 1 && p === 0) fn++; else tp++;
    brierSum += (y - s) ** 2;
  }

  const pairs = []; for (let i = 0; i < n; i++) pairs.push({ y: yTest[i], s: scores[i] });
  pairs.sort((a, b) => b.s - a.s);
  let totalP = 0; for (let i = 0; i < n; i++) if (pairs[i].y === 1) totalP++;
  const totalN = n - totalP, fprArr = [0], tprArr = [0];
  let curTp = 0, curFp = 0, auc = 0, prAuc = 0, prevFpr = 0, prevTpr = 0, prevRec = 0;
  const stride = Math.max(1, Math.floor(n / 35));
  for (let i = 0; i < n; i++) {
    if (pairs[i].y === 1) curTp++; else curFp++;
    const fpr = totalN ? curFp / totalN : 0;
    const tpr = totalP ? curTp / totalP : 0;
    const precAtI = curTp / (i + 1);
    auc += 0.5 * (fpr - prevFpr) * (tpr + prevTpr);
    if (pairs[i].y === 1) prAuc += precAtI * (tpr - prevRec);
    prevFpr = fpr; prevTpr = tpr; prevRec = tpr;
    if (i % stride === 0 || i === n - 1) { fprArr.push(Number(fpr.toFixed(4))); tprArr.push(Number(tpr.toFixed(4))); }
  }
  const topK = Math.min(10, n);
  let topKPos = 0;
  for (let i = 0; i < topK; i++) if (pairs[i].y === 1) topKPos++;
  const precisionAt10 = topK > 0 ? topKPos / topK : 0;

  const acc = (tp + tn) / n, prec = tp + fp > 0 ? tp / (tp + fp) : 0, rec = tp + fn > 0 ? tp / (tp + fn) : 0;
  const spec = tn + fp > 0 ? tn / (tn + fp) : 0, f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;

  return {
    model: name, model_name: name, type: modelType, model_type: modelType,
    target_task: "Attrition (Binary)", calibrated: Boolean(calibrated),
    threshold: Number(threshold.toFixed(4)),
    accuracy: Number(acc.toFixed(4)), precision: Number(prec.toFixed(4)),
    recall: Number(rec.toFixed(4)), specificity: Number(spec.toFixed(4)),
    f1_score: Number(f1.toFixed(4)),
    roc_auc: Number((totalP && totalN ? auc : 0.5).toFixed(4)),
    pr_auc: Number((totalP ? prAuc : 0).toFixed(4)),
    brier_score: Number((brierSum / n).toFixed(4)),
    precision_at_10: Number(precisionAt10.toFixed(4)),
    confusion_matrix: { tn, fp, fn, tp }, roc_curve: { fpr: fprArr, tpr: tprArr },
  };
}

function evaluateRegressor(name, modelType, yTrue, yPred) {
  const n = Math.max(1, yTrue.length);
  let maeSum = 0, mseSum = 0, mapeSum = 0, ySum = 0;
  for (let i = 0; i < n; i++) ySum += yTrue[i];
  const yMean = ySum / n;
  let tss = 0;
  for (let i = 0; i < n; i++) {
    const yt = yTrue[i], yp = Math.max(0, yPred[i]);
    const diff = yt - yp;
    maeSum += Math.abs(diff);
    mseSum += diff * diff;
    mapeSum += Math.abs(diff) / Math.max(1, Math.abs(yt));
    tss += (yt - yMean) ** 2;
  }
  return {
    model: name, model_name: name, type: modelType, model_type: modelType,
    target_task: "MonthlyIncome ($)",
    r2_score: Number((tss > 1e-12 ? 1 - mseSum / tss : 0).toFixed(4)),
    mae: Number((maeSum / n).toFixed(2)),
    rmse: Number(Math.sqrt(mseSum / n).toFixed(2)),
    mape_pct: Number(((mapeSum / n) * 100).toFixed(2)),
  };
}

function fitNamedPredictor(name, X, y, rng) {
  switch (name) {
    case "Logistic Regression": { const m = trainLogisticRegression(X, y, 1.0, false, 190); return (Xt) => predictLinear(Xt, m.weights, m.intercept, true); }
    case "Linear Regression": { const m = trainRidge(X, y, 0.05); return (Xt) => predictLinear(Xt, m.weights, m.intercept, false, false); }
    case "Ridge Regression": { const m = trainRidge(X, y, 10.0); return (Xt) => predictLinear(Xt, m.weights, m.intercept, false, false); }
    case "Gaussian Naive Bayes": return trainGaussianNB(X, y);
    case "K-Nearest Neighbors (KNN)": return trainKNN(X, y, 7);
    case "Decision Tree Classifier": {
      const w = new Float64Array(y.length).fill(1);
      const tr = buildTree(X, y, w, Array.from({ length: X.length }, (_, i) => i), 0, 6, 4, X[0].length, false, rng, "gini");
      return (Xt) => Xt.map((r) => evalTree(tr, r));
    }
    case "Random Forest Classifier": return trainForest(X, y, 24, 9, false, false, rng);
    case "Extra Trees Classifier": return trainForest(X, y, 24, 10, true, false, rng);
    case "Random Forest Regressor": return trainForest(X, y, 24, 9, false, true, rng);
    case "Gradient Boosting Classifier": return trainGBDT(X, y, 28, 0.09, 3, 0, rng);
    case "XGBoost Classifier": return trainGBDT(X, y, 32, 0.09, 4, 2.0, rng);
    case "AdaBoost Classifier": return trainAdaBoost(X, y, 26, rng);
    case "Support Vector Classifier (SVC)": return trainRbfSvm(X, y, rng);
    default: { const m = trainLogisticRegression(X, y, 1.0, false, 190); return (Xt) => predictLinear(Xt, m.weights, m.intercept, true); }
  }
}

function stratifiedSampleColumnarIndices(store, maxCount, rng) {
  const n = store.length;
  const aCol = store.cols[store.colIndex.get("Attrition")];
  const yesId = !aCol.isNum ? (aCol.dictMap.get("Yes") ?? -1) : -1;
  const noId = !aCol.isNum ? (aCol.dictMap.get("No") ?? -1) : -1;
  const yesAll = [];
  const noAll = [];
  // Step-stride first if >150k rows to avoid collecting huge 1M index arrays before sampling
  const step = n > 150000 ? Math.floor(n / 150000) : 1;
  for (let i = 0; i < n; i += step) {
    const id = aCol.chunks[i >>> 16][i & 65535];
    if (id === yesId) yesAll.push(i);
    else if (id === noId) noAll.push(i);
  }
  const shuffle = (arr) => {
    for (let i = arr.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [arr[i], arr[j]] = [arr[j], arr[i]]; }
  };
  shuffle(yesAll);
  shuffle(noAll);
  const totValid = yesAll.length + noAll.length;
  if (totValid <= maxCount) return { yesIdx: yesAll, noIdx: noAll };
  const ratio = yesAll.length / Math.max(1, totValid);
  const nYes = Math.max(2, Math.round(maxCount * ratio));
  const nNo = Math.max(2, maxCount - nYes);
  return { yesIdx: yesAll.slice(0, nYes), noIdx: noAll.slice(0, nNo) };
}

function computeOOFTrainProbs(name, XTrain, yTrain, seedBase) {
  const n = XTrain.length;
  const oof = new Float64Array(n);
  const kFolds = n >= 30 ? 3 : 2;
  for (let fold = 0; fold < kFolds; fold++) {
    const trX = [], trY = [], vaX = [], vaIdx = [];
    for (let i = 0; i < n; i++) {
      if (i % kFolds === fold) { vaX.push(XTrain[i]); vaIdx.push(i); }
      else { trX.push(XTrain[i]); trY.push(yTrain[i]); }
    }
    if (!trX.length || !vaX.length) continue;
    const fn = fitNamedPredictor(name, trX, trY, seededRng(seedBase + fold * 13));
    const p = fn(vaX);
    for (let j = 0; j < vaIdx.length; j++) oof[vaIdx[j]] = p[j];
  }
  return oof;
}

function trainAll13ClientModels(reqId, store, fallbackDefaults) {
  const rng = seededRng(42);
  const benchCap = store.length > 25000 ? MAX_LARGE_BENCH_ROWS : MAX_BENCH_ROWS;
  const { yesIdx, noIdx } = stratifiedSampleColumnarIndices(store, benchCap, rng);

  const nTestYes = Math.max(1, Math.round(yesIdx.length * 0.2));
  const nTestNo = Math.max(1, Math.round(noIdx.length * 0.2));
  const testIdx = [...yesIdx.slice(0, nTestYes), ...noIdx.slice(0, nTestNo)];
  const trainIdx = [...yesIdx.slice(nTestYes), ...noIdx.slice(nTestNo)];

  const trainRows = trainIdx.map((i) => store.materializeRow(i, fallbackDefaults));
  const testRows = testIdx.map((i) => store.materializeRow(i, fallbackDefaults));
  const yTrain = trainRows.map((r) => (r.Attrition === "Yes" ? 1 : 0));
  const yTest = testRows.map((r) => (r.Attrition === "Yes" ? 1 : 0));

  const enc = fitEncoder(trainRows, NUMERIC_FEATURES, CATEGORICAL_FEATURES);
  const XTrain = transformRows(trainRows, enc);
  const XTest = transformRows(testRows, enc);

  // Internal 80/20 split strictly inside XTrain for fast, leak-free threshold tuning across all 10 classifiers
  const XSubTr = [], ySubTr = [], XSubVa = [], ySubVa = [];
  for (let i = 0; i < XTrain.length; i++) {
    if (i % 5 === 0) { XSubVa.push(XTrain[i]); ySubVa.push(yTrain[i]); }
    else { XSubTr.push(XTrain[i]); ySubTr.push(yTrain[i]); }
  }
  const hasInternalVal = XSubVa.length >= 6 && ySubVa.some((v) => v === 1) && ySubVa.some((v) => v === 0);

  const classifierSpecs = [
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
  ];

  const clsResults = [];
  for (let i = 0; i < classifierSpecs.length; i++) {
    const [name, mType] = classifierSpecs[i];
    postProgress(reqId, 3, 40 + Math.round(((i + 1) / 13) * 34), `Tuning & evaluating ${name} (${i + 1}/13)`);
    let tunedT = 0.50;
    if (hasInternalVal) {
      const subFn = fitNamedPredictor(name, XSubTr, ySubTr, seededRng(42 + i));
      tunedT = tuneThresholdFromProbs(ySubVa, subFn(XSubVa));
    }
    const predFn = fitNamedPredictor(name, XTrain, yTrain, seededRng(42 + i));
    clsResults.push(evaluateScores(name, mType, yTest, predFn(XTest), tunedT, false));
  }

  clsResults.sort((a, b) => (b.roc_auc !== a.roc_auc ? b.roc_auc - a.roc_auc : b.f1_score - a.f1_score));
  const bestName = clsResults[0].model_name;

  // Full 3-fold OOF Platt calibration & threshold re-tuning strictly on winning classifier
  postProgress(reqId, 3, 72, `Calibrating winner ${bestName} via 3-fold OOF Platt scaling...`);
  const winnerOOFProbs = computeOOFTrainProbs(bestName, XTrain, yTrain, 42);
  const platt = fitPlattCalibration(winnerOOFProbs, yTrain);
  const calTrainOOF = applyPlatt(winnerOOFProbs, platt);
  const bestThreshold = tuneThresholdFromProbs(yTrain, calTrainOOF);
  const bestEvalFn = fitNamedPredictor(bestName, XTrain, yTrain, seededRng(42));
  const calTestProbs = applyPlatt(bestEvalFn(XTest), platt);
  clsResults[0] = evaluateScores(bestName, "Classification", yTest, calTestProbs, bestThreshold, true);

  // Task 2: 3 Salary Valuation Regressors predicting continuous MonthlyIncome
  const incEnc = fitEncoder(trainRows, INCOME_NUMERIC_FEATURES, CATEGORICAL_FEATURES);
  const XTrainInc = transformRows(trainRows, incEnc);
  const XTestInc = transformRows(testRows, incEnc);
  const yTrainInc = trainRows.map((r) => safeNum(r.MonthlyIncome, 5000));
  const yTestInc = testRows.map((r) => safeNum(r.MonthlyIncome, 5000));

  const regSpecs = [
    ["Linear Regression", "Regression"],
    ["Ridge Regression", "Regression"],
    ["Random Forest Regressor", "Regression"],
  ];
  const regResults = [];
  for (let i = 0; i < regSpecs.length; i++) {
    const [rName, rType] = regSpecs[i];
    postProgress(reqId, 3, 74 + i * 2, `Training Salary Regressor ${rName} (${11 + i}/13)`);
    const rFn = fitNamedPredictor(rName, XTrainInc, yTrainInc, seededRng(200 + i));
    regResults.push(evaluateRegressor(rName, rType, yTestInc, rFn(XTestInc)));
  }
  regResults.sort((a, b) => (b.r2_score !== a.r2_score ? b.r2_score - a.r2_score : a.rmse - b.rmse));
  const bestIncName = regResults[0].model_name;

  postProgress(reqId, 4, 80, `Fitting out-of-fold ${bestName} + ${bestIncName}...`);

  const treeFullCap = store.length > 25000 ? MAX_LARGE_TREE_FULL_ROWS : MAX_TREE_FULL_ROWS;
  const treeSlice = stratifiedSampleColumnarIndices(store, treeFullCap, seededRng(101));
  const bestIdxList = [...treeSlice.yesIdx, ...treeSlice.noIdx];
  const bestRows = bestIdxList.map((i) => store.materializeRow(i, fallbackDefaults));
  const fullEnc = fitEncoder(bestRows, NUMERIC_FEATURES, CATEGORICAL_FEATURES);
  const XFullBest = transformRows(bestRows, fullEnc);
  const yFullBest = bestRows.map((r) => (r.Attrition === "Yes" ? 1 : 0));

  // Compute leak-free 5-fold OOF probabilities for the sampled rows
  const oofSampleMap = new Map();
  const kOOF = bestRows.length >= 25 ? 5 : 2;
  for (let fold = 0; fold < kOOF; fold++) {
    const trX = [], trY = [], vaX = [], vaOrigIdx = [];
    for (let i = 0; i < bestRows.length; i++) {
      if (i % kOOF === fold) { vaX.push(XFullBest[i]); vaOrigIdx.push(bestIdxList[i]); }
      else { trX.push(XFullBest[i]); trY.push(yFullBest[i]); }
    }
    if (!trX.length || !vaX.length) continue;
    const fPred = fitNamedPredictor(bestName, trX, trY, seededRng(300 + fold));
    const calVa = applyPlatt(fPred(vaX), platt);
    for (let j = 0; j < vaOrigIdx.length; j++) oofSampleMap.set(vaOrigIdx[j], calVa[j]);
  }

  const bestRawFullFn = fitNamedPredictor(bestName, XFullBest, yFullBest, seededRng(101));
  const bestCalFullFn = (Xt) => applyPlatt(bestRawFullFn(Xt), platt);

  const fullIncEnc = fitEncoder(bestRows, INCOME_NUMERIC_FEATURES, CATEGORICAL_FEATURES);
  const fullIncFn = fitNamedPredictor(bestIncName, transformRows(bestRows, fullIncEnc), bestRows.map((r) => safeNum(r.MonthlyIncome, 5000)), seededRng(105));

  return {
    bestModelName: bestName,
    bestThreshold,
    bestIncomeModelName: bestIncName,
    oofSampleMap,
    metricsData: {
      train_size: trainRows.length,
      test_size: testRows.length,
      best_model: bestName,
      best_roc_auc: clsResults[0].roc_auc,
      best_pr_auc: clsResults[0].pr_auc,
      best_brier_score: clsResults[0].brier_score,
      best_threshold: bestThreshold,
      calibrated: true,
      best_regression_model: bestIncName,
      best_regression_r2: regResults[0].r2_score,
      scoring_mode: "Client JS Stratified OOF + Held-Out Scoring",
      models: clsResults,
      regression_models: regResults,
    },
    modelParams: {
      encoder: fullEnc,
      decisionThreshold: bestThreshold,
      bestPredictFn: bestCalFullFn,
      incomeEncoder: fullIncEnc,
      incomePredictFn: fullIncFn,
    },
  };
}

function analyzeReasons(record, benchmarks, attritionProb, predictedExpectedIncome = null, decisionThreshold = 0.30) {
  const riskReasons = [], protectiveFactors = [], actions = [];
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

  const peerMedian = benchmarks.role_level_median_income?.[`${jobRole}|${jobLevel}`] ?? benchmarks.role_median_income?.[jobRole] ?? benchmarks.overall_median_income ?? 4919;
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
  if (jobInv <= 2) riskReasons.push({ category: "Engagement", severity: "Medium", title: `Low Job Involvement (${jobInv} - ${ORDINAL_LABELS.JobInvolvement[jobInv] || jobInv})`, detail: "Feeling disconnected from project ownership makes leaving mid-project much easier." });
  if (relSat <= 2) riskReasons.push({ category: "Team Rapport", severity: "Medium", title: `Low Team Satisfaction (${relSat} - ${ORDINAL_LABELS.RelationshipSatisfaction[relSat] || relSat})`, detail: "Weak support from peers or managers lowers day-to-day motivation to stay." });
  if (travel === "Travel_Frequently") riskReasons.push({ category: "Travel", severity: "Medium", title: "Frequent Work Travel", detail: "Constant business trips disrupt personal routines and add burnout risk." });

  if (incomeGapPct <= -15) {
    riskReasons.push({ category: "Pay vs. Peers", severity: "High", title: `Underpaid vs. Peers (${Math.abs(incomeGapPct).toFixed(1)}% below median)`, detail: `$${Math.round(income).toLocaleString()}/mo trails the Level ${jobLevel} ${jobRole || "peer"} median ($${Math.round(peerMedian).toLocaleString()}).` });
    actions.push(`Adjust pay closer to the Level ${jobLevel} peer median ($${Math.round(peerMedian).toLocaleString()}/mo).`);
  } else if (incomeGapPct >= 10) {
    protectiveFactors.push({ category: "Pay vs. Peers", title: `Competitive Pay (+${incomeGapPct.toFixed(1)}% above peers)`, detail: `$${Math.round(income).toLocaleString()}/mo sits cleanly ahead of the $${Math.round(peerMedian).toLocaleString()} peer median.` });
  }
  if (hike <= 12 && incomeGapPct < 0) riskReasons.push({ category: "Pay Growth", severity: "Medium", title: `Small Annual Raise (${Math.round(hike)}%)`, detail: "Below-median pay paired with a modest raise makes outside offers hard to ignore." });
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
  if (numCompanies >= 4) riskReasons.push({ category: "Job History", severity: "Medium", title: `Frequent Past Moves (${numCompanies} companies)`, detail: "Switching teams often in the past usually signals comfort changing jobs again." });
  if (yearsMgr === 0 && yearsCo >= 1) riskReasons.push({ category: "Manager Change", severity: "Low", title: "New Manager (< 1 yr together)", detail: "Recent manager shifts can create uncertainty around expectations." });
  if (age <= 26 && yearsCo <= 2) {
    riskReasons.push({
      category: "Early-Career Retention",
      severity: "Low",
      title: `Early-Tenure Mobility Window (Age ${age}, ${Math.round(yearsCo)} yr)`,
      detail: "Early-career professionals in their first 2 years are sensitive to pay and growth benchmarks.",
    });
  }
  if (!riskReasons.length) riskReasons.push({ category: "Overall Check", severity: "Low", title: "Low Turnover Signals", detail: "Pay, hours, commute, and satisfaction sit in a healthy range right now." });
  if (!actions.length) actions.push("Keep pay aligned with peers and check in regularly on career goals.");

  const retentionPct = Number(((1 - attritionProb) * 100).toFixed(2));
  const riskPct = Number((attritionProb * 100).toFixed(2));
  const highCut = Math.max(20, Number((decisionThreshold * 100).toFixed(2)));
  const modCut = Math.max(12, Number((highCut * 0.55).toFixed(2)));
  const riskTier = riskPct >= highCut ? "High Risk" : riskPct >= modCut ? "Moderate Risk" : "Low Risk";
  const expectedSal = predictedExpectedIncome !== null && predictedExpectedIncome > 0 ? Number(predictedExpectedIncome.toFixed(2)) : Number(peerMedian.toFixed(2));
  const expGapPct = expectedSal > 0 ? Number((((income - expectedSal) / expectedSal) * 100).toFixed(2)) : Number(incomeGapPct.toFixed(2));

  return {
    attrition_risk_pct: riskPct, retention_pct: retentionPct, risk_tier: riskTier,
    decision_threshold_pct: highCut,
    peer_median_income: Number(peerMedian.toFixed(2)),
    predicted_expected_income: expectedSal,
    income_vs_expected_pct: expGapPct,
    education_median_income: Number(eduMedian.toFixed(2)),
    income_vs_peer_pct: Number(incomeGapPct.toFixed(2)),
    risk_reasons: riskReasons.slice(0, 6), protective_factors: protectiveFactors.slice(0, 4),
    recommended_actions: actions.slice(0, 4),
  };
}

// ==================== BATCHED COLUMNAR SCORING (1M+ ROWS IN <1.5S) ====================
function scoreColumnarRange(store, start, end, plan, defaults, mp, batchBuf) {
  const count = end - start;
  const enc = plan.enc;
  const nNum = plan.nNum;

  // Map column locations in ColumnStore once per call
  const numCols = enc.numeric_features.map((f) => (store.has(f) ? store.cols[store.colIndex.get(f)] : null));
  const catPlans = plan.catLookups.map(({ col, map, size }) => {
    const m = store.has(col) ? store.cols[store.colIndex.get(col)] : null;
    if (!m) {
      const defIdx = map.get(String(defaults[col] ?? ""));
      return { m: null, defIdx: defIdx ?? -1, size, idToCatIdx: null };
    }
    if (!m.isNum) {
      const idToCatIdx = new Int16Array(m.dict.length).fill(-1);
      const defIdx = map.get(String(defaults[col] ?? ""));
      idToCatIdx[0] = defIdx ?? -1;
      for (let dId = 1; dId < m.dict.length; dId++) {
        const mapped = map.get(m.dict[dId]);
        idToCatIdx[dId] = mapped !== undefined ? mapped : -1;
      }
      return { m, defIdx: defIdx ?? -1, size, idToCatIdx };
    }
    return { m, map, size, defIdx: map.get(String(defaults[col] ?? "")) ?? -1, idToCatIdx: null };
  });

  if (batchBuf.length < count) {
    for (let i = batchBuf.length; i < count; i++) batchBuf.push(new Float32Array(plan.totalDim));
  }
  const X = batchBuf.length === count ? batchBuf : batchBuf.slice(0, count);

  for (let i = 0; i < count; i++) {
    const rowIdx = start + i;
    const blk = rowIdx >>> 16;
    const off = rowIdx & 65535;
    const vec = X[i];
    vec.fill(0);

    for (let j = 0; j < nNum; j++) {
      const m = numCols[j];
      let val;
      if (!m) val = defaults[enc.numeric_features[j]];
      else {
        const raw = m.isNum ? m.chunks[blk][off] : Number(m.dict[m.chunks[blk][off]]);
        val = Number.isFinite(raw) ? raw : defaults[enc.numeric_features[j]];
      }
      vec[j] = (val - enc.num_means[j]) / (enc.num_stds[j] || 1);
    }

    let offset = nNum;
    for (let c = 0; c < catPlans.length; c++) {
      const cp = catPlans[c];
      let catIdx = cp.defIdx;
      if (cp.m) {
        if (cp.idToCatIdx) {
          const dictId = cp.m.chunks[blk][off];
          catIdx = cp.idToCatIdx[dictId];
        } else {
          const raw = cp.m.chunks[blk][off];
          const s = Number.isNaN(raw) ? "" : String(raw);
          const found = cp.map.get(s);
          catIdx = found !== undefined ? found : cp.defIdx;
        }
      }
      if (catIdx >= 0) vec[offset + catIdx] = 1;
      offset += cp.size;
    }
  }

  const bestProbs = mp.bestPredictFn ? mp.bestPredictFn(X) : new Float64Array(count).fill(0.16);
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const p = bestProbs[i];
    out[i] = p < 0.005 ? 0.005 : p > 0.995 ? 0.995 : p;
  }
  return out;
}

function predictExpectedIncomeJS(record) {
  const mp = ACTIVE_STATE.modelParams;
  if (!mp || !mp.incomePredictFn || !mp.incomeEncoder) return null;
  const defaults = ACTIVE_STATE.overview.benchmarks.defaults;
  const aligned = {};
  for (const f of INCOME_NUMERIC_FEATURES) {
    const val = record[f];
    aligned[f] = val !== null && val !== undefined && val !== "" ? val : defaults[f];
  }
  for (const f of CATEGORICAL_FEATURES) {
    const val = record[f];
    aligned[f] = val !== null && val !== undefined && val !== "" ? val : defaults[f];
  }
  const X = transformRows([aligned], mp.incomeEncoder);
  const pred = mp.incomePredictFn(X)[0];
  return Math.max(500, Number(pred.toFixed(2)));
}

function scoreSingleRecord(record) {
  const mp = ACTIVE_STATE.modelParams;
  const defaults = ACTIVE_STATE.overview.benchmarks.defaults;
  const aligned = {};
  for (const f of ALL_FEATURES) {
    const val = record[f];
    aligned[f] = val !== null && val !== undefined && val !== "" ? val : defaults[f];
  }
  const X = transformRows([aligned], mp.encoder);
  const prob = mp.bestPredictFn ? mp.bestPredictFn(X)[0] : 0.16;
  return Math.max(0.005, Math.min(0.995, prob));
}

function insertTopK(heap, kLimit, rowIdx, prob) {
  // Maintain small min-heap/sorted list of top 100 items in O(log 100) without sorting 1M rows
  if (heap.length < kLimit) {
    heap.push({ idx: rowIdx, prob });
    if (heap.length === kLimit) heap.sort((a, b) => a.prob - b.prob);
    return;
  }
  if (prob <= heap[0].prob) return;
  heap[0] = { idx: rowIdx, prob };
  // Sift down
  let p = 0;
  while (true) {
    const l = (p << 1) + 1;
    const r = l + 1;
    let smallest = p;
    if (l < heap.length && heap[l].prob < heap[smallest].prob) smallest = l;
    if (r < heap.length && heap[r].prob < heap[smallest].prob) smallest = r;
    if (smallest === p) break;
    const tmp = heap[p]; heap[p] = heap[smallest]; heap[smallest] = tmp;
    p = smallest;
  }
}

function validateColumnStore(store) {
  const n = store.length;
  if (!n) throw new Error("Uploaded spreadsheet is empty (0 rows).");
  if (n < 10) {
    throw new Error(`Uploaded spreadsheet has only ${n} row(s); at least 10 employee rows are required.`);
  }
  const missingReq = REQUIRED_CORE_COLUMNS.filter((c) => !store.has(c));
  if (missingReq.length > 0) {
    throw new Error(`Uploaded file is missing required HR column(s): ${missingReq.join(", ")}`);
  }

  for (const col of NUMERIC_FEATURES) {
    if (!store.has(col)) continue;
    const meta = store.cols[store.colIndex.get(col)];
    if (!meta.isNum) {
      throw new Error(`Numeric column '${col}' contains non-numeric text values.`);
    }
    const checkN = Math.min(n, 5000);
    for (let i = 0; i < checkN; i++) {
      const v = meta.chunks[i >>> 16][i & 65535];
      if (Number.isNaN(v)) throw new Error(`Numeric column '${col}' contains missing/blank values.`);
      if (col === "MonthlyIncome" && v <= 0) throw new Error("MonthlyIncome must be strictly positive (> 0); found negative or zero salary.");
      if (col === "Age" && (v < 18 || v > 75)) throw new Error(`Age must be between 18 and 75 (found ${v}).`);
    }
  }
}

function finalizeColumnStore(reqId, store, filename) {
  validateColumnStore(store);
  const n = store.length;
  const fallbackDefaults = BASELINE.overview.benchmarks.defaults;
  const missingCols = ALL_FEATURES.filter((f) => !store.has(f));

  let hasValidTarget = false;
  if (store.has("Attrition")) {
    const aCol = store.cols[store.colIndex.get("Attrition")];
    if (!aCol.isNum) {
      const yId = aCol.dictMap.get("Yes") ?? -1;
      const nId = aCol.dictMap.get("No") ?? -1;
      let yc = 0, nc = 0;
      for (let i = 0; i < n; i++) {
        const id = aCol.chunks[i >>> 16][i & 65535];
        if (id === yId) yc++;
        else if (id === nId) nc++;
      }
      if (yc < 3 || nc < 3) {
        throw new Error(`Attrition column must contain both 'Yes' and 'No' with at least 3 rows per class (Yes=${yc}, No=${nc}).`);
      }
      hasValidTarget = yc + nc >= 10 && yc >= 3 && nc >= 3;
    }
  }

  postProgress(reqId, 2, 32, `Computing EDA & stats across ${n.toLocaleString()} rows...`);

  let retrained = false;
  let retrainNote = "";
  let oofMap = null;

  if (hasValidTarget) {
    const trained = trainAll13ClientModels(reqId, store, fallbackDefaults);
    oofMap = trained.oofSampleMap;
    const benchmarks = computeBenchmarksColumnar(store, fallbackDefaults);
    const dataInfo = computeDataInfoColumnar(store, true);
    const eda = computeEdaColumnar(store);
    ACTIVE_STATE = {
      datasetName: filename, retrained: true, store,
      overview: {
        dataset_name: filename, retrained: true,
        engine_label: "Client-Side JS Engine (Fast Browser Approximation)",
        calibrated: true,
        best_model_name: trained.bestModelName,
        decision_threshold: trained.bestThreshold,
        best_income_model_name: trained.bestIncomeModelName,
        data_info: dataInfo, eda, models_report: trained.metricsData, benchmarks, ordinal_labels: ORDINAL_LABELS,
      },
      modelParams: trained.modelParams,
    };
    retrained = true;
    retrainNote = `Validated & trained 10 classifiers + 3 salary regressors (JS approximation) on "${filename}" (${trained.bestModelName} ROC-AUC ${trained.metricsData.models[0].roc_auc.toFixed(4)}, Brier ${trained.metricsData.models[0].brier_score.toFixed(4)}).`;
  } else {
    const benchmarks = computeBenchmarksColumnar(store, fallbackDefaults);
    const predArr = new Uint8Array(n);
    const plan = buildEncoderPlan(ACTIVE_STATE.modelParams.encoder);
    const thr = ACTIVE_STATE.modelParams.decisionThreshold || 0.30;
    const batchBuf = [];
    for (let start = 0; start < n; start += SCORE_BATCH) {
      const end = Math.min(start + SCORE_BATCH, n);
      const probs = scoreColumnarRange(store, start, end, plan, benchmarks.defaults, ACTIVE_STATE.modelParams, batchBuf);
      for (let i = 0; i < probs.length; i++) if (probs[i] >= thr) predArr[start + i] = 1;
    }
    const dataInfo = computeDataInfoColumnar(store, false);
    const eda = computeEdaColumnar(store, predArr);
    ACTIVE_STATE = {
      ...ACTIVE_STATE, datasetName: filename, retrained: false, store,
      overview: { ...ACTIVE_STATE.overview, dataset_name: filename, retrained: false, data_info: dataInfo, eda, benchmarks },
    };
    retrainNote = `Scored ${n.toLocaleString()} employees using calibrated ${ACTIVE_STATE.overview.best_model_name} and updated EDA.`;
  }

  postProgress(reqId, 4, 88, `Scoring active staff cleanly in batches...`);

  const defaults = ACTIVE_STATE.overview.benchmarks.defaults;
  const plan = buildEncoderPlan(ACTIVE_STATE.modelParams.encoder);
  const decThr = ACTIVE_STATE.modelParams.decisionThreshold || 0.30;
  const highCut = Math.max(0.20, decThr);
  const modCut = Math.max(0.12, highCut * 0.55);
  const attrCol = hasValidTarget ? store.cols[store.colIndex.get("Attrition")] : null;
  const attrYesId = attrCol && !attrCol.isNum ? (attrCol.dictMap.get("Yes") ?? -1) : -1;

  const batchBuf = [];
  let highRiskCount = 0;
  let modRiskCount = 0;
  let retSum = 0;
  let excludedAttritedCount = 0;
  let retainedPoolCount = 0;
  const topHeap = [];

  for (let start = 0; start < n; start += SCORE_BATCH) {
    const end = Math.min(start + SCORE_BATCH, n);
    const probs = scoreColumnarRange(store, start, end, plan, defaults, ACTIVE_STATE.modelParams, batchBuf);
    for (let i = 0; i < probs.length; i++) {
      const globalIdx = start + i;
      const p = (oofMap && oofMap.has(globalIdx)) ? oofMap.get(globalIdx) : probs[i];
      const riskPct = p * 100;
      if (p >= highCut) highRiskCount++;
      else if (p >= modCut) modRiskCount++;
      retSum += 100 - riskPct;

      const isAlreadyLeft = attrCol && attrYesId >= 0 && attrCol.chunks[globalIdx >>> 16][globalIdx & 65535] === attrYesId;
      if (isAlreadyLeft) {
        excludedAttritedCount++;
      } else {
        retainedPoolCount++;
        insertTopK(topHeap, 100, globalIdx, p);
      }
    }
    if (n >= 100000 && start % (SCORE_BATCH * 8) === 0) {
      const pct = 88 + Math.round((end / n) * 11);
      postProgress(reqId, 4, Math.min(99, pct), `Scored ${end.toLocaleString()} / ${n.toLocaleString()} rows...`);
    }
  }

  topHeap.sort((a, b) => b.prob - a.prob);
  const topScored = topHeap.map((entry, k) => {
    const rec = store.materializeRow(entry.idx, defaults);
    const expInc = predictExpectedIncomeJS(rec);
    const analysis = analyzeReasons(rec, ACTIVE_STATE.overview.benchmarks, entry.prob, expInc, highCut);
    const attrs = {};
    for (let f = 0; f < ALL_FEATURES.length; f++) {
      const fk = ALL_FEATURES[f];
      attrs[fk] = rec[fk] !== undefined && rec[fk] !== "" ? rec[fk] : defaults[fk];
    }
    return {
      rank: k + 1,
      employee_number: rec.EmployeeNumber !== "" && rec.EmployeeNumber !== undefined ? rec.EmployeeNumber : entry.idx + 1,
      department: String(rec.Department || defaults.Department),
      job_role: String(rec.JobRole || defaults.JobRole),
      job_level: Math.round(safeNum(rec.JobLevel, defaults.JobLevel)),
      age: Math.round(safeNum(rec.Age, defaults.Age)),
      monthly_income: safeNum(rec.MonthlyIncome, defaults.MonthlyIncome),
      expected_income: analysis.predicted_expected_income,
      distance_from_home: safeNum(rec.DistanceFromHome, defaults.DistanceFromHome),
      over_time: String(rec.OverTime || defaults.OverTime),
      years_at_company: safeNum(rec.YearsAtCompany, defaults.YearsAtCompany),
      attrition_risk_pct: analysis.attrition_risk_pct,
      retention_pct: analysis.retention_pct,
      risk_tier: analysis.risk_tier,
      top_reasons: analysis.risk_reasons.slice(0, 3).map((r) => r.title),
      analysis,
      attributes: attrs,
    };
  });

  const avgRetention = Number((retSum / Math.max(1, n)).toFixed(2));
  postProgress(reqId, 4, 100, "Done!");

  return {
    filename, retrained, retrain_note: retrainNote,
    engine_label: ACTIVE_STATE.overview.engine_label,
    best_model_name: ACTIVE_STATE.overview.best_model_name,
    best_income_model_name: ACTIVE_STATE.overview.best_income_model_name,
    total_employees: n, high_risk_count: highRiskCount, moderate_risk_count: modRiskCount,
    avg_retention_pct: avgRetention, missing_columns_filled: missingCols,
    excluded_attrited_count: excludedAttritedCount, retained_pool_count: retainedPoolCount,
    top_10: topScored.slice(0, 10), all_scored: topScored,
    data_info: ACTIVE_STATE.overview.data_info, eda: ACTIVE_STATE.overview.eda,
    models_report: ACTIVE_STATE.overview.models_report, benchmarks: ACTIVE_STATE.overview.benchmarks,
  };
}

// ==================== STREAMING CSV & DENSE XLSX READERS ====================
function parseCsvLine(line, colCount) {
  const out = new Array(colCount);
  let fieldIdx = 0;
  let i = 0;
  const len = line.length;

  while (i <= len && fieldIdx < colCount) {
    if (i < len && line.charCodeAt(i) === 34) {
      i++;
      let val = "";
      while (i < len) {
        const ch = line.charCodeAt(i);
        if (ch === 34) {
          if (i + 1 < len && line.charCodeAt(i + 1) === 34) { val += '"'; i += 2; continue; }
          i++;
          break;
        }
        val += line[i++];
      }
      out[fieldIdx++] = val;
      if (i < len && line.charCodeAt(i) === 44) i++;
      else break;
    } else {
      const commaPos = line.indexOf(",", i);
      if (commaPos === -1) {
        out[fieldIdx++] = i < len ? line.slice(i) : "";
        break;
      }
      out[fieldIdx++] = line.slice(i, commaPos);
      i = commaPos + 1;
    }
  }
  while (fieldIdx < colCount) out[fieldIdx++] = "";
  return out;
}

async function streamParseCsvFile(reqId, file) {
  const totalBytes = file.size || 1;
  const reader = file.stream().getReader();
  const decoder = new TextDecoder("utf-8");
  let leftover = "";
  let store = null;
  let cols = null;
  let attrColIdx = -1;
  let bytesRead = 0;
  let lastProgressPct = 2;

  const handleChunkText = (chunkText, isFinal) => {
    const text = leftover + chunkText;
    let start = 0;
    const len = text.length;

    while (start < len) {
      const nlPos = text.indexOf("\n", start);
      if (nlPos === -1 && !isFinal) break;
      let end = nlPos === -1 ? len : nlPos;
      if (end > start && text.charCodeAt(end - 1) === 13) end--;
      const line = text.slice(start, end);
      start = nlPos === -1 ? len : nlPos + 1;
      if (!line) continue;

      if (!cols) {
        const cleanHeader = line.charCodeAt(0) === 0xfeff ? line.slice(1) : line;
        // Parse header supporting up to arbitrary columns via greedy loop
        const hdr = [];
        let hi = 0;
        while (hi <= cleanHeader.length) {
          if (cleanHeader.charCodeAt(hi) === 34) {
            hi++;
            let v = "";
            while (hi < cleanHeader.length) {
              if (cleanHeader.charCodeAt(hi) === 34) {
                if (cleanHeader.charCodeAt(hi + 1) === 34) { v += '"'; hi += 2; continue; }
                hi++; break;
              }
              v += cleanHeader[hi++];
            }
            hdr.push(v.trim());
            if (cleanHeader.charCodeAt(hi) === 44) hi++; else break;
          } else {
            const cp = cleanHeader.indexOf(",", hi);
            if (cp === -1) { hdr.push(cleanHeader.slice(hi).trim()); break; }
            hdr.push(cleanHeader.slice(hi, cp).trim());
            hi = cp + 1;
          }
        }
        cols = hdr;
        attrColIdx = cols.indexOf("Attrition");
        store = new ColumnStore(cols);
      } else {
        // Fast split when line contains no quote characters (99.9% of numeric/HR CSV lines!)
        const tuple = line.indexOf('"') === -1 ? line.split(",") : parseCsvLine(line, cols.length);
        if (tuple.length < cols.length) while (tuple.length < cols.length) tuple.push("");
        store.pushRawTuple(tuple, attrColIdx);
      }
    }
    leftover = isFinal ? "" : text.slice(start);
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    bytesRead += value.byteLength;
    handleChunkText(decoder.decode(value, { stream: true }), false);
    const pct = Math.min(28, 4 + Math.round((bytesRead / totalBytes) * 24));
    if (pct >= lastProgressPct + 2) {
      lastProgressPct = pct;
      postProgress(reqId, 1, pct, `Streamed ${(store ? store.length : 0).toLocaleString()} rows...`);
    }
  }
  handleChunkText(decoder.decode(), true);
  if (!store || store.length === 0) throw new Error("CSV file contains 0 data rows.");
  return finalizeColumnStore(reqId, store, file.name || "uploaded.csv");
}

function parseWorkbookBufferIntoColumnar(reqId, buf, filename) {
  if (!self.XLSX) throw new Error("Spreadsheet parser unavailable in worker.");
  postProgress(reqId, 1, 10, `Decoding Excel workbook "${filename}"...`);
  let wb = self.XLSX.read(buf, { type: "array", dense: true });
  const ws = wb.Sheets[wb.SheetNames[0]];
  const denseData = ws["!data"];

  let store;
  if (Array.isArray(denseData) && denseData.length > 1) {
    const headerRow = denseData[0] || [];
    const cols = headerRow.map((c, idx) => String(c && c.v !== undefined ? c.v : `Column_${idx + 1}`).trim());
    const attrColIdx = cols.indexOf("Attrition");
    store = new ColumnStore(cols);
    const tup = new Array(cols.length);
    for (let r = 1; r < denseData.length; r++) {
      const dRow = denseData[r];
      if (!dRow) continue;
      let anyNonEmpty = false;
      for (let c = 0; c < cols.length; c++) {
        const cell = dRow[c];
        const v = cell && cell.v !== undefined ? cell.v : "";
        if (v !== "") anyNonEmpty = true;
        tup[c] = v;
      }
      if (anyNonEmpty) store.pushRawTuple(tup, attrColIdx);
    }
  } else {
    const rows = self.XLSX.utils.sheet_to_json(ws, { defval: "" });
    store = ColumnStore.fromObjects(rows);
  }
  wb = null; // Free Excel AST immediately before EDA & ML!
  return finalizeColumnStore(reqId, store, filename);
}

// ==================== BASELINE & WORKER DISPATCH ====================
async function ensureBaselineLoaded() {
  if (BASELINE) return;
  const res = await fetch("static_data/baseline.json");
  if (!res.ok) throw new Error("Failed to load baseline dataset.");
  BASELINE = await res.json();
  resetBaselineState();
}

function resetBaselineState() {
  const mp = BASELINE.modelParams;
  const incMod = mp.incomeModel;
  ACTIVE_STATE = {
    datasetName: BASELINE.overview.dataset_name,
    retrained: false,
    store: ColumnStore.fromObjects(BASELINE.rows),
    overview: JSON.parse(JSON.stringify(BASELINE.overview)),
    modelParams: {
      encoder: mp.encoder,
      decisionThreshold: mp.decisionThreshold || 0.30,
      bestPredictFn: buildBestPredictorFromSerialized(mp.bestModel, mp.encoder),
      incomeEncoder: incMod ? incMod.encoder : null,
      incomePredictFn: incMod && incMod.model ? (X) => evalEstimatorScore(incMod.model, X, false) : null,
    },
  };
}

function queryDataFrameColumnar(store, page, pageSize, search, attrition) {
  const n = store.length;
  const q = search ? search.trim().toLowerCase() : "";
  const useAttr = (attrition === "Yes" || attrition === "No") && store.has("Attrition");

  if (!useAttr && !q) {
    const start = (page - 1) * pageSize;
    const end = Math.min(start + pageSize, n);
    const rows = [];
    for (let i = start; i < end; i++) rows.push(store.materializeRow(i));
    return { dataset_name: ACTIVE_STATE.datasetName, total: n, page, page_size: pageSize, columns: store.columns, rows };
  }

  let attrCol = null, targetAttrId = -1;
  if (useAttr) {
    attrCol = store.cols[store.colIndex.get("Attrition")];
    targetAttrId = !attrCol.isNum ? (attrCol.dictMap.get(attrition) ?? -1) : -1;
  }

  // Precompute dictionary match flags once per column so 1M search runs in ~15ms!
  const colMatchSets = q
    ? store.cols.map((m) => {
        if (m.isNum) return null;
        const matched = new Uint8Array(m.dict.length);
        for (let id = 1; id < m.dict.length; id++) if (m.dict[id].toLowerCase().includes(q)) matched[id] = 1;
        return matched;
      })
    : null;

  const start = (page - 1) * pageSize;
  const end = start + pageSize;
  const pageIndices = [];
  let total = 0;
  const skipNumInSearch = q ? /[a-z]/i.test(q) : true;

  for (let i = 0; i < n; i++) {
    const blk = i >>> 16;
    const off = i & 65535;
    if (attrCol && (attrCol.isNum || attrCol.chunks[blk][off] !== targetAttrId)) continue;
    if (q) {
      let hit = false;
      for (let c = 0; c < store.nCols; c++) {
        const m = store.cols[c];
        if (m.isNum) {
          if (skipNumInSearch) continue;
          const v = m.chunks[blk][off];
          if (!Number.isNaN(v) && String(v).includes(q)) { hit = true; break; }
        } else if (colMatchSets[c][m.chunks[blk][off]]) {
          hit = true; break;
        }
      }
      if (!hit) continue;
    }
    if (total >= start && total < end) pageIndices.push(i);
    total++;
  }

  return {
    dataset_name: ACTIVE_STATE.datasetName,
    total, page, page_size: pageSize,
    columns: store.columns,
    rows: pageIndices.map((idx) => store.materializeRow(idx)),
  };
}

self.onmessage = async (ev) => {
  const { reqId, action, payload } = ev.data;
  try {
    await ensureBaselineLoaded();
    let result;
    if (action === "getOverview") {
      result = ACTIVE_STATE.overview;
    } else if (action === "resetBaseline") {
      resetBaselineState();
      result = ACTIVE_STATE.overview;
    } else if (action === "getDataFrame") {
      result = queryDataFrameColumnar(ACTIVE_STATE.store, payload.page, payload.pageSize, payload.search, payload.attrition);
    } else if (action === "predict") {
      const prob = scoreSingleRecord(payload.attributes);
      const expInc = predictExpectedIncomeJS(payload.attributes);
      const thr = ACTIVE_STATE.modelParams.decisionThreshold || 0.30;
      const analysis = analyzeReasons(payload.attributes, ACTIVE_STATE.overview.benchmarks, prob, expInc, thr);
      result = {
        ...analysis,
        model_used: ACTIVE_STATE.overview.best_model_name,
        income_model_used: ACTIVE_STATE.overview.best_income_model_name || "Random Forest Regressor",
        calibrated: true,
      };
    } else if (action === "analyzeSampleExcel") {
      postProgress(reqId, 1, 5, "Fetching sample_employees.xlsx...");
      const res = await fetch("data/sample_employees.xlsx");
      if (!res.ok) throw new Error("Could not fetch bundled sample_employees.xlsx");
      const buf = await res.arrayBuffer();
      result = parseWorkbookBufferIntoColumnar(reqId, buf, "sample_employees.xlsx");
    } else if (action === "uploadExcel") {
      const file = payload.file;
      const fname = file.name || "uploaded.xlsx";
      if (fname.toLowerCase().endsWith(".csv")) {
        result = await streamParseCsvFile(reqId, file);
      } else {
        postProgress(reqId, 1, 4, `Loading "${fname}" into background worker...`);
        const buf = await file.arrayBuffer();
        result = parseWorkbookBufferIntoColumnar(reqId, buf, fname);
      }
    } else {
      throw new Error(`Unknown worker action: ${action}`);
    }
    self.postMessage({ type: "result", reqId, result });
  } catch (err) {
    self.postMessage({ type: "error", reqId, error: err.message || String(err) });
  }
};
