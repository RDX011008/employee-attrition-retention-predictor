/* TalentGuard Client Bridge — Dispatches heavy parsing, ML training & 20k+ row scoring to ml_worker.js */

(function () {
  const scriptSrc = document.currentScript ? document.currentScript.src : "client_engine.js";
  const basePath = scriptSrc.replace(/[^/]+$/, "");
  const WORKER_URL = `${basePath}ml_worker.js`;

  let worker = null;
  let seqId = 1;
  const pending = new Map();

  function getWorker() {
    if (!worker) {
      worker = new Worker(WORKER_URL);
      worker.onmessage = (ev) => {
        const msg = ev.data;
        const job = pending.get(msg.reqId);
        if (!job) return;
        if (msg.type === "progress") {
          if (job.onProgress) job.onProgress(msg);
          return;
        }
        pending.delete(msg.reqId);
        if (msg.type === "result") job.resolve(msg.result);
        else job.reject(new Error(msg.error || "Worker task failed"));
      };
      worker.onerror = (err) => {
        pending.forEach((job) => job.reject(new Error(err.message || "Worker execution error")));
        pending.clear();
        worker = null;
      };
    }
    return worker;
  }

  function callWorker(action, payload = {}, onProgress = null, transferList = []) {
    return new Promise((resolve, reject) => {
      const reqId = seqId++;
      pending.set(reqId, { resolve, reject, onProgress });
      getWorker().postMessage({ reqId, action, payload }, transferList);
    });
  }

  window.TalentGuardClient = {
    getOverview() {
      return callWorker("getOverview");
    },
    resetBaseline() {
      return callWorker("resetBaseline");
    },
    getDataFrame(page, pageSize, search, attrition) {
      return callWorker("getDataFrame", { page, pageSize, search, attrition });
    },
    predict(attributes) {
      return callWorker("predict", { attributes });
    },
    analyzeSampleExcel(onProgress) {
      return callWorker("analyzeSampleExcel", {}, onProgress);
    },
    async uploadExcel(file, onProgress) {
      if (onProgress) onProgress({ stage: 1, progress: 4, label: `Loading "${file.name}" into background worker...` });
      const buffer = await file.arrayBuffer();
      return callWorker(
        "uploadExcel",
        { buffer, filename: file.name || "uploaded.xlsx" },
        onProgress,
        [buffer]
      );
    },
  };
})();
