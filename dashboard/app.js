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

function renderConfusionMatrix(confusion, root) {
  if (!confusion || !Array.isArray(confusion.labels) || !Array.isArray(confusion.matrix)) return;

  const labels = confusion.labels;
  const matrix = confusion.matrix;
  if (matrix.length !== labels.length || matrix.some((row) => !Array.isArray(row) || row.length !== labels.length)) return;

  const title = document.createElement("h4");
  title.className = "subsection-title";
  title.textContent = "混同行列（評価データ）";
  root.append(title);

  const note = document.createElement("p");
  note.className = "chart-note";
  note.textContent = "縦が実際の水準、横が予測水準です。セルは「件数／行内割合」で、色は行内割合を示します。";
  root.append(note);

  const wrap = document.createElement("div");
  wrap.className = "confusion-wrap";
  const table = document.createElement("table");
  table.className = "confusion-table";

  const caption = document.createElement("caption");
  caption.textContent = "行：実際の水準、列：予測水準";
  table.append(caption);

  const head = document.createElement("thead");
  const headRow = document.createElement("tr");
  const corner = document.createElement("th");
  corner.scope = "col";
  corner.textContent = "実際 ↓ ／ 予測 →";
  headRow.append(corner);
  labels.forEach((label) => {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = String(label);
    headRow.append(th);
  });
  head.append(headRow);

  const body = document.createElement("tbody");
  matrix.forEach((row, rowIndex) => {
    const tr = document.createElement("tr");
    const rowHeader = document.createElement("th");
    rowHeader.scope = "row";
    rowHeader.textContent = String(labels[rowIndex]);
    tr.append(rowHeader);

    const support = row.reduce((sum, value) => sum + (Number(value) || 0), 0);
    row.forEach((rawCount, columnIndex) => {
      const count = Number(rawCount) || 0;
      const share = support > 0 ? count / support : null;
      const td = document.createElement("td");
      td.className = "confusion-cell";
      if (share !== null) {
        const alpha = 0.06 + 0.76 * share;
        td.style.backgroundColor = `rgba(49, 86, 201, ${alpha})`;
        if (share >= 0.75) td.classList.add("confusion-cell-strong");
      } else {
        td.classList.add("confusion-cell-empty");
      }
      td.setAttribute(
        "aria-label",
        share === null
          ? `実際 ${labels[rowIndex]}、予測 ${labels[columnIndex]}：評価データなし`
          : `実際 ${labels[rowIndex]}、予測 ${labels[columnIndex]}：${count}件、${(share * 100).toFixed(1)}%`,
      );
      const countText = document.createElement("span");
      countText.className = "confusion-count";
      countText.textContent = String(count);
      const shareText = document.createElement("span");
      shareText.className = "confusion-share";
      shareText.textContent = share === null ? "—" : `${(share * 100).toFixed(1)}%`;
      td.append(countText, shareText);
      tr.append(td);
    });
    body.append(tr);
  });

  table.append(head, body);
  wrap.append(table);
  root.append(wrap);
}

function renderPerClassRecall(rows, root) {
  if (!Array.isArray(rows) || !rows.length) return;

  const title = document.createElement("h4");
  title.className = "subsection-title";
  title.textContent = "水準別再現率";
  root.append(title);

  const note = document.createElement("p");
  note.className = "chart-note";
  note.textContent = "実際にその水準だったデータのうち、正しく予測できた割合です。評価件数も併記しています。";
  root.append(note);

  const list = document.createElement("div");
  list.className = "recall-list";
  rows.forEach((item) => {
    const row = document.createElement("div");
    row.className = "recall-row";

    const label = document.createElement("span");
    label.className = "recall-label";
    label.textContent = String(item.level);

    const track = document.createElement("span");
    track.className = "recall-track";
    const fill = document.createElement("span");
    fill.className = "recall-fill";
    const hasRecall = item.recall !== null && item.recall !== undefined && Number.isFinite(Number(item.recall));
    const recall = hasRecall ? Math.min(1, Math.max(0, Number(item.recall))) : 0;
    fill.style.width = `${recall * 100}%`;
    track.setAttribute("role", "progressbar");
    track.setAttribute("aria-label", `水準 ${item.level} の再現率`);
    track.setAttribute("aria-valuemin", "0");
    track.setAttribute("aria-valuemax", "100");
    if (hasRecall) track.setAttribute("aria-valuenow", String((recall * 100).toFixed(1)));
    track.append(fill);

    const value = document.createElement("strong");
    value.className = "recall-value";
    value.textContent = hasRecall ? `${(recall * 100).toFixed(1)}%` : "—";

    const support = document.createElement("span");
    support.className = "recall-support";
    support.textContent = `n=${Number(item.support) || 0}`;
    row.append(label, track, value, support);
    list.append(row);
  });
  root.append(list);
}


function renderWeightingComparison(comparison, root) {
  if (!comparison || !comparison.holdout) return;

  const title = document.createElement("h4");
  title.className = "subsection-title";
  title.textContent = "水準別の重み付け比較";
  root.append(title);

  const note = document.createElement("p");
  note.className = "chart-note";
  const selected = comparison.selected === "weighted" ? "重み付き" : "重みなし";
  const criterion = comparison.selection_reason === "training_cv_mae_then_macro_recall"
    ? "学習データ内の交差検証でMAEを優先し、同点なら平均再現率で選びます。"
    : "学習データ内の交差検証で平均再現率を優先し、同点ならMAEで選びます。";
  note.textContent = comparison.cv_folds > 0
    ? "採用モデル " + selected + "。" + criterion
    : "交差検証に必要な件数が不足しているため、重みなしモデルを採用しました。";
  root.append(note);

  const percent = (value) => Number.isFinite(value) ? (value * 100).toFixed(1) + "%" : "—";
  const decimal = (value) => Number.isFinite(value) ? value.toFixed(4) : "—";
  const cv = Array.isArray(comparison.cross_validation) ? comparison.cross_validation : [];
  const rows = [
    ["重みなし", 0, comparison.holdout.unweighted],
    ["重み付き", comparison.weighted_power, comparison.holdout.weighted]
  ].filter((row) => row[2]).map(([name, power, metrics]) => {
    const validation = cv.find((item) => item.weight_power === power);
    return [
      name, String(power), percent(validation?.macro_recall),
      decimal(metrics.mae), decimal(metrics.rmse),
      percent(metrics.accuracy), percent(metrics.macro_recall)
    ];
  });
  root.append(makeTable(
    ["モデル", "重み指数", "CV平均再現率", "評価MAE", "評価RMSE", "評価正解率", "評価平均再現率"],
    rows
  ));

  if (cv.length && cv.some((item) => item.min_child_samples != null)) {
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = "交差検証の全候補";
    details.append(summary, makeTable(
      ["重み指数", "最小葉件数", "CV MAE", "MAE標準偏差", "CV平均再現率"],
      cv.map((item) => [String(item.weight_power), String(item.min_child_samples),
        decimal(item.mae), decimal(item.mae_std), percent(item.macro_recall)])
    ));
    root.append(details);
  }

  const plainRecall = comparison.holdout.unweighted?.per_class_recall;
  const weightedRecall = comparison.holdout.weighted?.per_class_recall;
  if (Array.isArray(plainRecall) && Array.isArray(weightedRecall)) {
    const recallRows = plainRecall.map((item, index) => [
      String(item.level), String(item.support),
      percent(item.recall), percent(weightedRecall[index]?.recall)
    ]);
    root.append(makeTable(
      ["水準", "評価件数", "重みなしの再現率", "重み付きの再現率"],
      recallRows
    ));
  }
}

function renderTraining(job) {
  const result = job.result || {};
  const metrics = result.metrics || {};
  const root = $("#training-result");
  root.replaceChildren();
  const cards = document.createElement("div");
  cards.className = "metrics";
    const isOrdinal = metrics.metric_scale === "ordinal_level_steps";
  if (isOrdinal) {
    cards.append(
      metric("MAE", metrics.mae, "水準間の平均段階数"),
      metric("RMSE", metrics.rmse, "水準間の二乗平均平方根"),
      metric("正解率", Number.isFinite(metrics.accuracy) ? `${(metrics.accuracy * 100).toFixed(1)}%` : "—", "水準が完全一致した割合"),
    );
  } else {
    cards.append(
      metric("MAE", metrics.mae, Number.isFinite(metrics.baseline_mae) ? `平均値ベースライン: ${metrics.baseline_mae.toFixed(4)}` : ""),
      metric("RMSE", metrics.rmse, Number.isFinite(metrics.baseline_rmse) ? `平均値ベースライン: ${metrics.baseline_rmse.toFixed(4)}` : ""),
      metric("R²", metrics.r2),
    );
  }
  if (metrics.train_rows !== undefined || metrics.test_rows !== undefined) {
    cards.append(metric("学習 / 評価行数", `${metrics.train_rows ?? "—"} / ${metrics.test_rows ?? "—"}`));
  }
  root.append(cards);
  if (isOrdinal) {
    if (metrics.weighting_comparison) {
      renderWeightingComparison(metrics.weighting_comparison, root);
    } else {
      const note = document.createElement("p");
      note.className = "chart-note";
      note.textContent = "このジョブには重み付け比較結果が保存されていません。";
      root.append(note);
    }
    const holdout = metrics.weighting_comparison?.holdout;
    if (holdout?.unweighted?.confusion_matrix && holdout?.weighted?.confusion_matrix) {
      renderConfusionMatrix(holdout.unweighted.confusion_matrix, root, "混同行列（重みなし・評価データ）");
      renderConfusionMatrix(holdout.weighted.confusion_matrix, root, "混同行列（重み付き・評価データ）");
    } else {
      renderConfusionMatrix(metrics.confusion_matrix, root);
      renderPerClassRecall(metrics.per_class_recall, root);
    }
  }

  $("#model-id").value = result.model_id || job.job_id;
  let featureColumns = [];
  try {
    const config = JSON.parse($("#training-config").value);
    if (Array.isArray(config.feature_columns)) featureColumns = config.feature_columns;
  } catch {
    // Saved results can be displayed even if the current form is incomplete.
  }
  const recordsTemplate = Object.fromEntries(featureColumns.map((column) => [column, null]));
  $("#records").value = format({ records: [recordsTemplate] });
  renderImportance(result.feature_importance, root);
  root.append(jsonDetails("学習結果JSON", job));
}

async function submitJob({ form, fileSelector, configSelector, endpoint, type, resultSelector, render }) {
  const button = form.querySelector("button[type=submit]");
  button.disabled = true;
  $(resultSelector).replaceChildren();
  const prefix = type === "analysis" ? "analysis" : "training";
  let jobId = null;
  try {
    JSON.parse($(configSelector).value);
    const file = $(fileSelector).files[0];
    if (!file) throw new Error("CSVファイルを選択してください。");
    const body = new FormData();
    body.append("file", file);
    body.append("config", $(configSelector).value);
    const accepted = await request(endpoint, { method: "POST", body });
    jobId = accepted.job_id;
    setJob(prefix, "queued", "ジョブID: " + jobId);
    const job = await waitForJob(type, jobId);
    setJob(prefix, "succeeded", "ジョブID: " + job.job_id);
    try {
      render(job);
    } catch (error) {
      const message = error.message || String(error);
      setJob(prefix, "succeeded", "ジョブは完了しましたが、結果を表示できませんでした。ジョブID: " + job.job_id + " / " + message);
    }
  } catch (error) {
    const message = error.message || String(error);
    setJob(prefix, "failed", message + (jobId ? " / ジョブID: " + jobId : ""));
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

async function loadSavedTrainingResult(jobId) {
  const tab = document.querySelector('.tab[data-target="prediction"]');
  if (tab) tab.click();
  setJob("training", "running", "保存済みの学習結果を読み込んでいます。");
  try {
    const job = await request("/api/prediction/jobs/" + encodeURIComponent(jobId));
    if (job.status !== "succeeded") {
      setJob("training", job.status, job.error_message || "ジョブID: " + job.job_id);
      return;
    }
    setJob("training", "succeeded", "ジョブID: " + job.job_id);
    try {
      renderTraining(job);
    } catch (error) {
      setJob("training", "succeeded", "学習は完了しています。結果表示エラー " + error.message);
    }
  } catch (error) {
    setJob("training", "failed", error.message || String(error));
  }
}

const savedTrainingId = new URLSearchParams(window.location.search).get("job_id");
if (savedTrainingId) loadSavedTrainingResult(savedTrainingId);
