const $ = (selector) => document.querySelector(selector);
const format = (value) => JSON.stringify(value, null, 2);

const analysisConfig = {
  schema_version: "1",
  split_random_state: 123,
  treatment: { mode: "quantile", source_column: "", quantile: 0.5, treated_when: "ge" },
  outcome: { column: "", levels: [], scores: [] },
  segment: { column: "", missing_values: [] },
  covariates: { columns: [], categorical_columns: [] },
  missing: { strategy: "drop" }
};
const predictionConfig = {
  target_column: "",
  feature_columns: [],
  categorical_columns: [],
  random_state: 123
};

$("#analysis-config").value = format(analysisConfig);
$("#training-config").value = format(predictionConfig);
$("#records").value = format({ records: [{}] });

function parseCsvHeader(text) {
  const fields = [];
  let field = "";
  let quoted = false;
  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    if (char === '"') {
      if (quoted && text[index + 1] === '"') {
        field += '"';
        index += 1;
      } else {
        quoted = !quoted;
      }
    } else if (!quoted && char === ",") {
      fields.push(field);
      field = "";
    } else if (!quoted && (char === "\n" || char === "\r")) {
      break;
    } else {
      field += char;
    }
  }
  fields.push(field);
  if (fields.length) fields[0] = fields[0].replace(/^\uFEFF/, "");
  return fields;
}

async function showCsvColumns(inputSelector, outputSelector) {
  const file = $(inputSelector).files[0];
  const output = $(outputSelector);
  output.replaceChildren();
  if (!file) {
    output.textContent = "CSVを選択すると列名を表示します。";
    return;
  }
  try {
    const headerText = await file.slice(0, 65536).text();
    const columns = parseCsvHeader(headerText).filter((name) => name.length > 0);
    if (!columns.length) throw new Error("ヘッダー行から列名を取得できませんでした。");
    const intro = document.createElement("span");
    intro.textContent = "検出した列名（JSON設定にコピーして使用）: ";
    output.append(intro);
    columns.forEach((column) => {
      const chip = document.createElement("code");
      chip.className = "column-chip";
      chip.textContent = column;
      output.append(chip);
    });
  } catch (error) {
    output.textContent = `列名を読み込めませんでした: ${error.message}`;
  }
}

$("#analysis-file").addEventListener("change", () => showCsvColumns("#analysis-file", "#analysis-columns"));
$("#training-file").addEventListener("change", () => showCsvColumns("#training-file", "#training-columns"));

document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((node) => node.classList.toggle("active", node === tab));
    document.querySelectorAll(".tab-panel").forEach((panel) => panel.classList.toggle("active", panel.id === tab.dataset.target));
  });
});

async function request(url, options) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = data.detail;
    throw new Error(typeof detail === "string" ? detail : format(detail ?? data));
  }
  return data;
}

function setJob(prefix, status, message) {
  const badge = $(`#${prefix}-state`);
  badge.className = `badge ${status || "idle"}`;
  badge.textContent = ({ idle: "待機中", queued: "受付済み", running: "実行中", succeeded: "完了", failed: "失敗" })[status] || status;
  $(`#${prefix}-message`).textContent = message || "";
}

async function waitForJob(type, jobId) {
  const prefix = type === "analysis" ? "analysis" : "training";
  const endpoint = type === "analysis" ? `/api/jobs/${jobId}` : `/api/prediction/jobs/${jobId}`;
  for (let attempt = 0; attempt < 180; attempt += 1) {
    await new Promise((resolve) => window.setTimeout(resolve, 3000));
    const job = await request(endpoint);
    setJob(prefix, job.status, `ジョブID: ${job.job_id}`);
    if (job.status === "succeeded") return job;
    if (job.status === "failed") throw new Error(job.error_message || "ジョブが失敗しました。");
  }
  throw new Error("状態確認がタイムアウトしました。ジョブIDから状態を確認してください。");
}

function makeTable(headers, rows) {
  const wrap = document.createElement("div");
  wrap.className = "table-wrap";
  const table = document.createElement("table");
  const head = document.createElement("thead");
  const headRow = document.createElement("tr");
  headers.forEach((label) => {
    const th = document.createElement("th");
    th.textContent = label;
    headRow.append(th);
  });
  head.append(headRow);
  const body = document.createElement("tbody");
  rows.forEach((row) => {
    const tr = document.createElement("tr");
    row.forEach((value) => {
      const td = document.createElement("td");
      td.textContent = value === null || value === undefined ? "—" : String(value);
      tr.append(td);
    });
    body.append(tr);
  });
  table.append(head, body);
  wrap.append(table);
  return wrap;
}

function metric(label, value, note = "") {
  const item = document.createElement("div");
  item.className = "metric";
  const title = document.createElement("span");
  title.className = "metric-label";
  title.textContent = label;
  const main = document.createElement("strong");
  main.className = "metric-value";
  main.textContent = value === null || value === undefined ? "—" : (typeof value === "number" ? value.toFixed(4) : String(value));
  item.append(title, main);
  if (note) {
    const caption = document.createElement("span");
    caption.className = "metric-note";
    caption.textContent = note;
    item.append(caption);
  }
  return item;
}

function jsonDetails(label, data) {
  const details = document.createElement("details");
  const summary = document.createElement("summary");
  summary.textContent = label;
  const pre = document.createElement("pre");
  pre.className = "json-view";
  pre.textContent = format(data);
  details.append(summary, pre);
  return details;
}

function renderAnalysis(result) {
  const root = $("#analysis-result");
  root.replaceChildren();
  const cards = document.createElement("div");
  cards.className = "metrics";
  cards.append(
    metric("セグメント境界 1", result.segment?.cut1),
    metric("セグメント境界 2", result.segment?.cut2),
  );
  root.append(cards);

  if (Array.isArray(result.ate) && result.ate.length) {
    const title = document.createElement("h4");
    title.className = "subsection-title";
    title.textContent = "セグメント別 ATE";
    root.append(title, makeTable(
      ["セグメント", "対象数", "ATE", "95% CI"],
      result.ate.map((row) => [row.cls, row.clsnum, Number(row.ate).toFixed(4), `${Number(row.ci_low).toFixed(4)} 〜 ${Number(row.ci_high).toFixed(4)}`])
    ));
  }
  if (Array.isArray(result.drcdf) && result.drcdf.length) {
    const title = document.createElement("h4");
    title.className = "subsection-title";
    title.textContent = "DR-CDF";
    root.append(title, makeTable(
      ["セグメント", "閾値", "効果", "95% CI"],
      result.drcdf.slice(0, 12).map((row) => [row.seg, row.threshold, Number(row.tau_c).toFixed(4), `${Number(row.ci_low).toFixed(4)} 〜 ${Number(row.ci_high).toFixed(4)}`])
    ));
  }
  root.append(jsonDetails("分析結果JSON", result));
}

function renderImportance(rows, root) {
  if (!Array.isArray(rows) || !rows.length) return;
  const title = document.createElement("h4");
  title.className = "subsection-title";
  title.textContent = "Permutation Feature Importance（MAE増加量）";
  root.append(title);
  const max = Math.max(...rows.map((row) => Math.abs(Number(row.mae_increase_mean) || 0)), 0.000001);
  rows.forEach((row) => {
    const value = Number(row.mae_increase_mean) || 0;
    const line = document.createElement("div");
    line.className = "importance-row";
    const name = document.createElement("span");
    name.className = "importance-name";
    name.textContent = row.feature;
    name.title = row.feature;
    const background = document.createElement("span");
    background.className = "bar-bg";
    const bar = document.createElement("span");
    bar.className = "bar-fill";
    bar.style.width = `${Math.max(2, Math.abs(value) / max * 100)}%`;
    if (value < 0) bar.style.background = "#dc8c75";
    background.append(bar);
    const score = document.createElement("span");
    score.className = "importance-value";
    score.textContent = value.toFixed(4);
    line.append(name, background, score);
    root.append(line);
  });
}

function renderTraining(job) {
  const result = job.result || {};
  const metrics = result.metrics || {};
  const root = $("#training-result");
  root.replaceChildren();
  const cards = document.createElement("div");
  cards.className = "metrics";
  cards.append(
    metric("MAE", metrics.mae, `平均値ベースライン: ${Number.isFinite(metrics.baseline_mae) ? metrics.baseline_mae.toFixed(4) : "—"}`),
    metric("RMSE", metrics.rmse, `平均値ベースライン: ${Number.isFinite(metrics.baseline_rmse) ? metrics.baseline_rmse.toFixed(4) : "—"}`),
    metric("R²", metrics.r2),
    metric("学習 / 評価行数", `${metrics.train_rows ?? "—"} / ${metrics.test_rows ?? "—"}`));
  root.append(cards);
  $("#model-id").value = result.model_id || job.job_id;
  const config = JSON.parse($("#training-config").value);
  const rowTemplate = Object.fromEntries((config.feature_columns || []).map((column) => [column, null]));
  $("#records").value = format({ records: [rowTemplate] });
  renderImportance(result.feature_importance, root);
  root.append(jsonDetails("学習結果JSON", job));
}

async function submitJob({ form, fileSelector, configSelector, endpoint, type, resultSelector, render }) {
  const button = form.querySelector("button[type=submit]");
  button.disabled = true;
  $(resultSelector).replaceChildren();
  const prefix = type === "analysis" ? "analysis" : "training";
  try {
    JSON.parse($(configSelector).value);
    const file = $(fileSelector).files[0];
    if (!file) throw new Error("CSVファイルを選択してください。");
    const body = new FormData();
    body.append("file", file);
    body.append("config", $(configSelector).value);
    const accepted = await request(endpoint, { method: "POST", body });
    setJob(prefix, "queued", `ジョブID: ${accepted.job_id}`);
    const job = await waitForJob(type, accepted.job_id);
    setJob(prefix, "succeeded", `ジョブID: ${job.job_id}`);
    render(job);
  } catch (error) {
    setJob(prefix, "failed", error.message);
  } finally {
    button.disabled = false;
  }
}

$("#analysis-form").addEventListener("submit", (event) => {
  event.preventDefault();
  submitJob({
    form: event.currentTarget,
    fileSelector: "#analysis-file",
    configSelector: "#analysis-config",
    endpoint: "/api/estimate",
    type: "analysis",
    resultSelector: "#analysis-result",
    render: (job) => renderAnalysis(job.result || {})
  });
});

$("#training-form").addEventListener("submit", (event) => {
  event.preventDefault();
  submitJob({
    form: event.currentTarget,
    fileSelector: "#training-file",
    configSelector: "#training-config",
    endpoint: "/api/prediction/train",
    type: "prediction",
    resultSelector: "#training-result",
    render: renderTraining
  });
});

$("#predict-button").addEventListener("click", async (event) => {
  const button = event.currentTarget;
  const output = $("#inference-result");
  button.disabled = true;
  try {
    const modelId = $("#model-id").value.trim();
    if (!modelId) throw new Error("学習済みモデルIDを入力してください。");
    const body = JSON.parse($("#records").value);
    const result = await request(`/api/prediction/models/${encodeURIComponent(modelId)}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body)
    });
    output.textContent = format(result);
  } catch (error) {
    output.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});