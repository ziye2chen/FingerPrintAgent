"use strict";

const $ = (id) => document.getElementById(id);
const escapeHtml = (value) =>
  String(value).replace(
    /[&<>"']/g,
    (c) =>
      ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;",
      })[c],
  );
const percent = (x) => (100 * x).toFixed(1) + "%";
const number = (x) => Number(x).toFixed(2);
const integer = (x) => Number(x).toLocaleString("en-US");
const toolNames = { light: "轻量分类器", strong: "增强分类器", retrieval: "相似指纹检索" };
const variantNames = {
  adaptive: "自适应归因",
  fixed: "固定工具顺序",
  light: "轻量分类器",
  strong: "增强分类器",
  no_retrieval: "移除检索",
  no_strong: "移除增强分类器",
};
const strategyNames = {
  guided: "验证反馈驱动",
  fixed: "预定义顺序",
  no_memory: "关闭试验去重",
  llm: "语言模型规划",
};
const pages = {
  attribution: ["文本来源归因", "输入一段英文模型输出，查看来源预测、相似样本与工具调用过程。"],
  research: ["研究实验", "用开发集错误选择下一项实验，追踪每次取舍和部署结果。"],
  evaluation: ["留出集评测", "在未参与开发决策的提示词上，对照归因质量与实际调用开销。"],
};
let state, report, currentResult, displayedRun;
let page = "attribution",
  inputVersion = 0,
  initialRun = false,
  running = false;
const titleOf = (key) => state.policies[key]?.title || key;

async function api(url, body) {
  const options =
    body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        };
  const response = await fetch(url, options);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "本地服务请求失败。");
  return payload;
}
function showError(error) {
  $("error").textContent = error ? error.message : "";
  $("error").hidden = !error;
}
function metric(label, value) {
  return `<div class="metric"><small>${escapeHtml(label)}</small><strong>${escapeHtml(value)}</strong></div>`;
}
function table(headings, rows) {
  return `<table class="data"><thead><tr>${headings.map((h) => `<th scope="col">${escapeHtml(h)}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table>`;
}
function safeWordCount(text) {
  return (text.match(/[A-Za-z]+(?:['’][A-Za-z]+)?|\d+(?:\.\d+)?/g) || []).length;
}
function drawContour() {
  const canvas = $("contour");
  const box = canvas.getBoundingClientRect();
  if (!box.width || !box.height) return;
  const deviceScale = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = box.width * deviceScale;
  canvas.height = box.height * deviceScale;
  const ctx = canvas.getContext("2d");
  ctx.scale(deviceScale, deviceScale);
  if (page !== "attribution" && report) {
    const values =
      page === "research" && displayedRun
        ? [
            displayedRun.initial.balanced_accuracy,
            ...displayedRun.trials.map((t) => t.after.balanced_accuracy),
          ]
        : Object.values(report.heldout[$("eval-variant").value || "adaptive"].per_class_recall);
    const left = box.width * 0.1,
      top = box.height * 0.2;
    const width = box.width * 0.8,
      height = box.height * 0.58;
    const max = Math.max(...values, 0.01);
    const min = page === "research" ? Math.max(0, Math.min(...values) - 0.025) : 0;
    const y = (value) => top + height * (1 - (value - min) / (max - min));
    ctx.strokeStyle = "#abcbb36b";
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.moveTo(left, top + height);
    ctx.lineTo(left + width, top + height);
    ctx.stroke();
    ctx.setLineDash([]);
    if (page === "research") {
      const x = (i) => left + (width * i) / Math.max(1, values.length - 1);
      ctx.strokeStyle = "#b2dfa9";
      ctx.lineWidth = 2;
      ctx.beginPath();
      values.forEach((v, i) => (i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v))));
      ctx.stroke();
      ctx.font = "11px Inter, sans-serif";
      ctx.textAlign = "center";
      values.forEach((v, i) => {
        ctx.fillStyle = "#b2dfa9";
        ctx.beginPath();
        ctx.arc(x(i), y(v), 3.5, 0, 2 * Math.PI);
        ctx.fill();
        if (box.width > 210) {
          ctx.fillStyle = "#e1efe3";
          ctx.fillText(percent(v), x(i), y(v) - 9);
        }
      });
      $("contour-caption").textContent = "各轮候选配置 · 开发集平衡准确率";
    } else {
      const step = width / values.length;
      values.forEach((v, i) => {
        ctx.fillStyle = v === max ? "#c1e6a7" : "#7db596";
        ctx.fillRect(left + i * step, y(v), Math.max(1, step * 0.66), top + height - y(v));
      });
      $("contour-caption").textContent = "各候选模型 · 留出集召回率";
    }
    return;
  }
  const text = $("passage").value;
  const tokens = text.toLowerCase().match(/[a-z]+|\d+/g) || [];
  const f = currentResult?.fingerprint || {
    words: safeWordCount(text),
    unique_ratio: new Set(tokens).size / Math.max(1, tokens.length),
    commas: (text.match(/,/g) || []).length,
    em_dashes: (text.match(/—/g) || []).length,
  };
  if (!text.trim()) {
    $("contour-caption").textContent = "";
    return;
  }
  const cx = box.width * 0.57,
    cy = box.height * 0.53;
  const scale = Math.min(box.width / 275, box.height / 190);
  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(scale, scale);
  ctx.rotate(-0.34);
  const diversity = f?.unique_ratio ?? 0.66;
  const bend = 0.07 + diversity * 0.1;
  const phase = (f?.commas ?? 4) * 0.18;
  const squash = 0.69 + Math.min(f?.words ?? 100, 300) / 1500;
  for (let ring = 1; ring <= 28; ring++) {
    ctx.beginPath();
    const radius = 3 + ring * 3.45;
    const gap = 0.21 + Math.max(0, Math.sin(ring * 0.38 + phase)) * 0.47;
    const start = 1.08 + Math.sin(ring * 0.17) * 0.37;
    for (let i = 0; i <= 190; i++) {
      const angle = start + gap + ((Math.PI * 2 - gap) * i) / 190;
      const displacement =
        1 +
        bend * Math.sin(angle * 2 + phase + ring * 0.018) +
        0.055 * Math.cos(angle * 3 - 0.45) +
        0.022 * Math.sin(angle * 5 + (f?.em_dashes ?? 1));
      const x = Math.cos(angle) * radius * displacement * squash + 0.11 * radius * Math.sin(angle);
      const y = Math.sin(angle) * radius * displacement * 1.12 + Math.cos(ring * 0.13) * 5;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.lineWidth = ring % 6 === 0 ? 1.9 : 1.15;
    ctx.strokeStyle = `rgba(${165 + ring}, 225, ${164 + ring}, ${0.66 - ring * 0.009})`;
    ctx.stroke();
  }
  ctx.restore();
  $("contour-caption").textContent = `文本特征轮廓  /  ${f.words} 词`;
}

function route() {
  const target = location.hash.slice(1);
  page = Object.hasOwn(pages, target) ? target : "attribution";
  for (const key of Object.keys(pages)) $(key).hidden = key !== page;
  for (const link of document.querySelectorAll("[data-tab]")) {
    const selected = link.dataset.tab === page;
    link.classList.toggle("active", selected);
    if (selected) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  [$("hero-title").textContent, $("hero-desc").textContent] = pages[page];
  document.title = $("hero-title").textContent + " · FingerprintAgent";
  if (state) {
    const m = state.manifest;
    const parts =
      page === "attribution"
        ? [`<b>${m.labels.length}</b> 个候选模型`, "<b>3</b> 项归因工具", "本地推理"]
        : page === "research"
          ? [
              `<b>${m.splits.development.passages}</b> 篇开发样本`,
              `<b>${m.splits.development.prompts}</b> 个提示词`,
              "按验证结果采用配置",
            ]
          : [
              `<b>${m.splits.heldout.passages}</b> 篇留出样本`,
              `<b>${m.splits.heldout.prompts}</b> 个提示词`,
              "冻结策略评测",
            ];
    $("hero-meta").innerHTML = parts.map((v) => `<span>${v}</span>`).join("");
    if (page === "attribution" && !initialRun) {
      initialRun = true;
      runAttribution();
    }
  }
  drawContour();
}

function dirty() {
  inputVersion++;
  currentResult = undefined;
  $("result-state").textContent = "待运行";
  $("result-state").className = "tag neutral";
  $("prediction").innerHTML = '<p class="empty">运行归因，查看这段文本的候选来源和得分。</p>';
  $("trace").innerHTML = '<p class="empty">归因完成后显示每次决策。</p>';
  $("trace-count").textContent = $("evidence-count").textContent = "";
  $("evidence").innerHTML = '<p class="empty">调用检索时将显示训练参考段落。</p>';
  const words = safeWordCount($("passage").value);
  $("word-count").textContent = `${words} 词 · ${integer($("passage").value.length)} 字符`;
  $("input-note").textContent =
    words < 15 && $("passage").value.trim()
      ? "训练数据为英文段落。当前可识别的英文词较少，请谨慎解读排序。"
      : "";
  const sample = $("sample").value !== "" && state?.examples[Number($("sample").value)];
  $("answer").hidden = !sample?.label;
  if (sample?.kind === "public") $("input-note").textContent = "官方公开测试输入，未提供真实标签。";
  $("answer").textContent = "查看示例标签";
  drawContour();
}
function sampleChange() {
  const index = $("sample").value;
  $("passage").value = index === "" ? "" : state.examples[Number(index)].text;
  dirty();
}
function rankRow(entry, i, maximum) {
  return `<div class="rank ${i === 0 ? "top-rank" : ""}"><span>${escapeHtml(entry.model)}</span>
    <span class="bar"><i style="width:${(100 * entry.score) / maximum}%"></i></span><span>${percent(entry.score)}</span></div>`;
}
function reasonText(result) {
  if (result.stop === "margin") return "前两名分差达到本步门槛，提前结束。";
  if (result.stop === "budget") return "工具预算已用完，采用当前排序。";
  if (result.stop === "single_tool") return "已完成所选的单分类器预测。";
  return "已执行此配置的全部工具，采用融合得分。";
}
function showPrediction(result) {
  $("result-state").className = "tag";
  $("result-state").textContent = variantNames[result.variant];
  const ranks = result.ranking.map((r, i) => rankRow(r, i, result.ranking[0].score));
  $("prediction").innerHTML =
    `<div class="pred-head"><div class="pred-name">${escapeHtml(result.model)}</div></div>
    ${ranks.slice(0, 3).join("")}<details class="rank-more"><summary>查看其余 ${ranks.length - 3} 个候选</summary>${ranks.slice(3).join("")}</details>
    <div class="score-note">归一化相对得分，条长以首选为基准。<br>部署策略「${escapeHtml(titleOf(result.policy))}」 · ${result.calls} 次调用 · ${number(result.elapsed_ms)} ms</div>`;
  $("trace-count").textContent = `${result.calls} / ${result.budget} 次调用`;
  $("trace").innerHTML =
    '<ol class="trace-list">' +
    result.trace
      .map((step, i) => {
        const gap = (step.margin * 100).toFixed(1),
          threshold = (step.threshold * 100).toFixed(1);
        const thresholdText = result.variant === "adaptive" && i < 2 ? `，门槛 ${threshold}` : "";
        return `<li><span class="step">${i + 1}</span><div><div class="step-head"><b>${toolNames[step.tool]}</b>
      <small>${number(step.ms)} ms</small></div><small>${escapeHtml(step.leader)} 领先 · 前两名相差 ${gap} 个百分点${thresholdText}</small></div></li>`;
      })
      .join("") +
    `</ol><div class="note">${reasonText(result)}</div>`;
  $("evidence-count").textContent = result.evidence.length
    ? `训练库 · ${result.evidence.length} 篇`
    : "";
  $("evidence").innerHTML = result.evidence.length
    ? result.evidence
        .map(
          (ref, i) => `<details class="ref" ${i === 0 ? "open" : ""}>
    <summary><span>${escapeHtml(ref.model)}</span><span>相似度 ${number(ref.similarity)}</span></summary>
    <p lang="en">${escapeHtml(ref.text)}</p><small>样本 ${escapeHtml(ref.id)} · 提示词 ${escapeHtml(ref.prompt_id)}</small></details>`,
        )
        .join("")
    : `<p class="empty">本次未调用检索工具。${reasonText(result)}</p>`;
  drawContour();
}
async function runAttribution() {
  if (running) return;
  if (!$("passage").value.trim()) {
    $("input-note").textContent = "请先输入英文段落，或从上方选择示例。";
    $("passage").focus();
    return;
  }
  const version = inputVersion;
  running = true;
  $("run-attribute").disabled = true;
  $("run-attribute").textContent = "归因中…";
  showError(null);
  try {
    const result = await api("/api/attribute", {
      text: $("passage").value,
      budget: Number($("tool-budget").value),
      variant: $("variant").value,
    });
    if (version === inputVersion) {
      currentResult = result;
      showPrediction(result);
    }
    await refreshHistory();
  } catch (error) {
    showError(error);
  } finally {
    running = false;
    $("run-attribute").disabled = false;
    $("run-attribute").innerHTML = '开始归因 <span aria-hidden="true">→</span>';
  }
}

function showResearch(run, source) {
  displayedRun = run;
  $("research-source").textContent = source;
  const diag = run.initial_diagnosis;
  const change = (run.final.balanced_accuracy - run.initial.balanced_accuracy) * 100;
  const trials = run.trials
    .map(
      (t) => `<li><span class="step">${t.index}</span><div>
    <div class="step-head"><b>${escapeHtml(titleOf(t.candidate))}</b><span class="tag ${t.adopted ? "" : "neutral"}">${t.adopted ? "采用" : "保留原配置"}</span></div>
    <small>${escapeHtml(t.reason)}</small><small>平衡准确率 ${percent(t.before.balanced_accuracy)} → ${percent(t.after.balanced_accuracy)}
    · 平均调用 ${number(t.after.avg_calls)} · 目标值 ${t.after.objective.toFixed(4)}</small></div></li>`,
    )
    .join("");
  const info = run.planner_model
    ? ` · ${escapeHtml(run.planner_model)} · ${escapeHtml(run.device || "")}`
    : "";
  const publish = Object.hasOwn(run, "published")
    ? run.published
      ? `本次结果已部署。后续归因使用「${escapeHtml(titleOf(run.active))}」。`
      : `当前部署仍为「${escapeHtml(titleOf(run.active))}」，本轮最佳目标值未超过该配置。`
    : "";
  $("research-result").innerHTML = `<div class="metrics three research-score">
    ${metric("开发集平衡准确率", percent(run.final.balanced_accuracy))}${metric("较起点变化（百分点）", (change >= 0 ? "+" : "") + change.toFixed(1))}${metric("每篇调用", number(run.final.avg_calls))}</div>
    <p class="fine">${escapeHtml(strategyNames[run.strategy])} · ${run.budget} 轮${info}。起点共误判 ${diag.errors} 篇，召回率最低的是 ${escapeHtml(diag.weakest)}（${percent(diag.weakest_recall)}）。</p>
    <ol class="trials">${trials}</ol><div class="note">本轮胜出配置为「${escapeHtml(titleOf(run.winner))}」。${publish}
    ${run.comparison ? `同起点、同预算的预定义顺序获得 ${percent(run.comparison.balanced_accuracy)} 平衡准确率。` : ""}</div>`;
  drawContour();
}
function renderComparisons() {
  const runs = report.research;
  $("research-compare-caption").textContent = `开发集 · 各 ${state.manifest.research_budget} 轮`;
  const rows = Object.entries(runs).map(
    ([
      key,
      run,
    ]) => `<tr><td><button class="text-action" data-run="${key}">${escapeHtml(strategyNames[key])} ↗</button></td>
    <td>${escapeHtml(titleOf(run.winner))}</td><td>${percent(run.final.balanced_accuracy)}</td><td>${number(run.final.avg_calls)}</td><td>${run.final.objective.toFixed(4)}</td><td>${run.unique_trials}</td></tr>`,
  );
  $("research-comparison").innerHTML = table(
    ["实验选择策略", "胜出配置", "平衡准确率", "每篇调用", "目标值", "不同试验数"],
    rows,
  );
}
async function runResearch() {
  const button = $("run-research");
  button.disabled = true;
  button.textContent = "运行中…";
  showError(null);
  try {
    const run = await api("/api/research", {
      strategy: $("research-strategy").value,
      start: $("research-start").value,
      budget: Number($("research-budget").value),
    });
    showResearch(run, `本机实验 #${run.run_id}`);
    await refreshHistory();
  } catch (error) {
    showError(error);
  } finally {
    button.disabled = false;
    button.innerHTML = '运行实验 <span aria-hidden="true">→</span>';
  }
}

function renderEvaluation() {
  const config = $("eval-variant").value;
  const selected = report.heldout[config];
  $("eval-metrics").innerHTML =
    metric("平衡准确率", percent(selected.balanced_accuracy)) +
    metric("Macro-F1", selected.macro_f1.toFixed(3)) +
    metric("每篇工具调用", number(selected.avg_calls)) +
    metric("平均归因耗时", number(selected.avg_ms) + " ms");
  $("eval-protocol").textContent =
    `冻结配置「${titleOf(report.policy)}」 · 同一留出集逐篇实测 · 单进程 CPU · P95 耗时 ${number(selected.p95_ms)} ms。`;
  $("eval-table").innerHTML = table(
    ["配置", "平衡准确率", "Macro-F1", "工具调用 / 篇", "平均耗时"],
    Object.entries(report.heldout).map(
      ([key, v]) =>
        `<tr class="${config === key ? "selected-row" : ""}"><td><button class="text-action" data-variant="${key}">${variantNames[key]}</button></td><td>${percent(v.balanced_accuracy)}</td><td>${v.macro_f1.toFixed(3)}</td><td>${number(v.avg_calls)}</td><td>${number(v.avg_ms)} ms</td></tr>`,
    ),
  );
  const labels = report.labels;
  const header = labels
    .map(
      (s) =>
        `<th title="${escapeHtml(s)}" scope="col">${escapeHtml(s.replace("claude-", "C ").replace("gemini-", "G ").replace("-preview", "").replace("-flash", " F").replace("gpt-", "GPT "))}</th>`,
    )
    .join("");
  const rows = selected.confusion
    .map((row, i) => {
      const total = row.reduce((a, b) => a + b, 0);
      const cells = row
        .map((n, j) => {
          const intensity = n ? Math.min(0.88, 0.16 + (n / total) * 0.9) : 0;
          const color = i === j ? "28,113,77" : "181,111,63";
          const style = n
            ? `background:rgba(${color},${intensity});color:${intensity > 0.61 ? "white" : "#29382c"}`
            : "";
          return `<td title="${escapeHtml(labels[i])} → ${escapeHtml(labels[j])} · ${n} 篇" class="${n ? "" : "zero"}" style="${style}">${n || "·"}</td>`;
        })
        .join("");
      return `<tr><th scope="row" class="model-axis">${escapeHtml(labels[i])}</th>${cells}<td>${percent(selected.per_class_recall[labels[i]])}</td></tr>`;
    })
    .join("");
  $("matrix").innerHTML =
    `<table class="matrix" aria-label="真实来源与预测来源的混淆矩阵"><thead><tr><th class="model-axis">真实 ↓ / 预测 →</th>${header}<th>召回率</th></tr></thead><tbody>${rows}</tbody></table>`;
  const pair = selected.errors.confused_pairs[0];
  $("confusion-note").textContent = pair
    ? `最常见的误判方向为 ${pair.actual} → ${pair.predicted}，共 ${pair.count} 篇。`
    : "此配置在本次留出集上全部识别正确。";
  drawContour();
}

function historyTables() {
  $("active-policy").textContent =
    `当前部署「${titleOf(state.active)}」。采用标准为开发集平衡准确率减去每次额外工具调用的 0.01 成本。`;
  const attributionRows = state.recent_attributions.map(
    (r) =>
      `<tr><td>#${r.id}</td><td>${escapeHtml(r.model)}</td><td>${variantNames[r.variant]}</td><td>${r.calls} / ${r.budget}</td><td>${number(r.elapsed_ms)} ms</td></tr>`,
  );
  $("history-attribution").innerHTML = attributionRows.length
    ? '<div class="scroll">' +
      table(["运行", "预测来源", "模式", "调用 / 预算", "耗时"], attributionRows) +
      "</div>"
    : '<p class="fine">还没有本机归因记录。</p>';
  const researchRows = state.recent_research.map(
    (r) =>
      `<tr><td><button class="text-action" data-history="${r.id}">#${r.id} ↗</button></td><td>${strategyNames[r.strategy]}</td><td>${r.budget}</td><td>${escapeHtml(titleOf(r.winner))}</td><td>${percent(r.final.balanced_accuracy)}</td></tr>`,
  );
  $("history-research").innerHTML = researchRows.length
    ? '<div class="scroll">' +
      table(["运行", "方式", "轮数", "配置", "开发集 BA"], researchRows) +
      "</div>"
    : '<p class="fine">运行研究实验后，结果将保存在本机。</p>';
}
async function refreshHistory() {
  state = await api("/api/state");
  historyTables();
}
function methods() {
  const m = state.manifest;
  $("method-body").innerHTML =
    `<h3>数据分组</h3><p>官方训练文件含 ${integer(m.official_rows)} 篇英文模型输出，同一提示词的回答始终在同一组。训练 / 开发 / 留出分别为 ${["train", "development", "heldout"].map((k) => integer(m.splits[k].passages)).join(" / ")} 篇。增强分类器另用 ${integer(m.support_rows)} 篇公开训练文本。</p>
    <h3>归因与证据</h3><p>轻量模型使用单词 TF-IDF 和线性分类器。增强模型结合字符片段、功能词及标点特征。检索在官方训练样本中查找相近文体。图形轮廓根据当前段落的词数、词汇多样性和标点计数绘制。</p>
    <h3>如何解读分数</h3><p>排名限定在这 ${m.labels.length} 个候选中。得分表示模型之间的相对支持度，未经概率校准。人工写作、候选集外模型、翻译和改写均超出此次评测范围。</p>
    <h3>研究与留出评测</h3><p>研究仅回放开发集上的真实工具输出。验证目标变优才会采用配置。评测页保存发布时冻结策略的逐篇计时与混淆矩阵。归因历史仅保存运行摘要。</p>
    <div class="tagline"><a href="https://www.kaggle.com/competitions/name-that-llm/data" target="_blank" rel="noreferrer">官方数据 ↗</a> <a href="https://www.kaggle.com/datasets/willrice/name-that-llm-openrouter-harvest" target="_blank" rel="noreferrer">OpenRouter Harvest ↗</a> <a href="https://www.kaggle.com/datasets/seyitkaangunes/ntl-extra-api-passages" target="_blank" rel="noreferrer">Extra API Passages ↗</a></div>`;
  $("methods").showModal();
}
async function init() {
  try {
    [state, report] = await Promise.all([api("/api/state"), api("/api/report")]);
    for (const [kind, label] of [
      ["development", "开发集示例"],
      ["public", "官方无标签示例"],
    ]) {
      const group = document.createElement("optgroup");
      group.label = label;
      state.examples.forEach((example, i) => {
        if (example.kind === kind)
          group.append(new Option(`${label} ${group.children.length + 1}`, String(i)));
      });
      if (group.children.length) $("sample").append(group);
    }
    $("sample").value = "0";
    sampleChange();
    if (state.planner) $("research-strategy").add(new Option("语言模型 · " + state.planner, "llm"));
    for (const k of Object.keys(report.heldout)) $("eval-variant").add(new Option(variantNames[k], k));
    historyTables();
    renderComparisons();
    renderEvaluation();
    showResearch(report.research.guided, "发布时实验");
    $("release-footer").textContent = `本地工作台 · ${state.manifest.release}`;
    route();
  } catch (error) {
    showError(error);
  }
}
$("passage").addEventListener("input", () => {
  $("sample").value = "";
  dirty();
});
$("sample").addEventListener("change", sampleChange);
for (const id of ["variant", "tool-budget"]) $(id).addEventListener("change", dirty);
$("answer").addEventListener("click", () => {
  const item = state.examples[Number($("sample").value)];
  $("answer").textContent =
    $("answer").textContent === "查看示例标签" ? "真实标签 · " + item.label : "查看示例标签";
});
$("run-attribute").addEventListener("click", runAttribution);
$("run-research").addEventListener("click", runResearch);
$("eval-variant").addEventListener("change", renderEvaluation);
$("eval-table").addEventListener("click", (event) => {
  const key = event.target.closest("[data-variant]")?.dataset.variant;
  if (key) {
    $("eval-variant").value = key;
    renderEvaluation();
  }
});
$("research-comparison").addEventListener("click", (event) => {
  const key = event.target.closest("[data-run]")?.dataset.run;
  if (key) {
    showResearch(report.research[key], key === "llm" ? "HPC 实测" : "发布时实验");
    $("research-result").scrollIntoView({ block: "center" });
  }
});
$("history-research").addEventListener("click", (event) => {
  const id = Number(event.target.closest("[data-history]")?.dataset.history);
  const run = state.recent_research.find((r) => r.id === id);
  if (run) {
    showResearch(run, `本机实验 #${id}`);
    $("research-result").scrollIntoView({ block: "center" });
  }
});
$("methods-open").addEventListener("click", () => {
  if (state) methods();
});
$("close-methods").addEventListener("click", () => $("methods").close());
window.addEventListener("hashchange", route);
new ResizeObserver(drawContour).observe($("contour").parentElement);
init();
