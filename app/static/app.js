"use strict";

const $ = (id) => document.getElementById(id);

const state = {
  meta: null,
  inventoryDirty: false,
  contextSeq: 0,
  quoteBusy: false,
};

function fmt(value, digits = 2) {
  if (value === null || value === undefined) return "—";
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return number.toFixed(digits);
}

function pct(value, digits = 1) {
  if (value === null || value === undefined) return "—";
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return `${(number * 100).toFixed(digits)}%`;
}

function multiplierText(multiplier) {
  const value = Number(multiplier);
  if (!Number.isFinite(value)) return "—";
  if (Math.abs(value - 1) < 1e-6) return "原价";
  if (value < 1) return `${Number((value * 10).toFixed(2))} 折`;
  return `加价 ${((value - 1) * 100).toFixed(1)}%`;
}

function seriesKey(storeId, productId) {
  return `${storeId}::${productId}`;
}

function parseSeriesKey(key) {
  const index = key.indexOf("::");
  return { store_id: key.slice(0, index), product_id: key.slice(index + 2) };
}

function showError(message) {
  const element = $("global-error");
  element.textContent = message;
  element.classList.remove("hidden");
  element.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function clearError() {
  const element = $("global-error");
  element.textContent = "";
  element.classList.add("hidden");
}

function closeSettingsMenu() {
  $("settings-menu").classList.add("hidden");
  $("settings-btn").setAttribute("aria-expanded", "false");
}

function toggleSettingsMenu() {
  const menu = $("settings-menu");
  const willOpen = menu.classList.contains("hidden");
  menu.classList.toggle("hidden", !willOpen);
  $("settings-btn").setAttribute("aria-expanded", String(willOpen));
}

function openModelModal() {
  const modal = $("model-modal");
  closeSettingsMenu();
  modal.classList.remove("hidden");
  modal.setAttribute("aria-hidden", "false");
  document.body.classList.add("modal-open");
  $("close-model-btn").focus();
}

function closeModelModal() {
  const modal = $("model-modal");
  modal.classList.add("hidden");
  modal.setAttribute("aria-hidden", "true");
  document.body.classList.remove("modal-open");
  $("settings-btn").focus();
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, options);
  let data = null;
  try {
    data = await response.json();
  } catch {
    throw new Error(`服务器返回了无法解析的内容（HTTP ${response.status}）`);
  }
  if (!response.ok) {
    throw new Error(data && data.error ? data.error : `请求失败（HTTP ${response.status}）`);
  }
  return data;
}

function readNumber(id, label, options = {}) {
  const raw = $(id).value.trim();
  if (raw === "") throw new Error(`${label}不能为空`);
  const value = Number(raw);
  if (!Number.isFinite(value)) throw new Error(`${label}必须是数字`);
  if (options.integer && !Number.isInteger(value)) throw new Error(`${label}必须是整数`);
  if (options.min !== undefined && value < options.min) {
    throw new Error(`${label}不能小于 ${options.min}`);
  }
  if (options.max !== undefined && value > options.max) {
    throw new Error(`${label}不能大于 ${options.max}`);
  }
  return value;
}

function buildTable(headers, rows, options = {}) {
  const table = document.createElement("table");
  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  for (const header of headers) {
    const th = document.createElement("th");
    th.textContent = header;
    headRow.appendChild(th);
  }
  thead.appendChild(headRow);
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  if (rows.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = headers.length;
    td.textContent = options.emptyText || "暂无数据";
    tr.appendChild(td);
    tbody.appendChild(tr);
  } else {
    rows.forEach((cells, index) => {
      const tr = document.createElement("tr");
      const rowClass = options.rowClass ? options.rowClass(index) : null;
      if (rowClass) tr.className = rowClass;
      for (const cell of cells) {
        const td = document.createElement("td");
        if (cell instanceof Node) {
          td.appendChild(cell);
        } else {
          td.textContent = cell === null || cell === undefined ? "—" : String(cell);
        }
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    });
  }
  table.appendChild(tbody);
  return table;
}

function toPercentInput(rate) {
  return String(Number((Number(rate) * 100).toFixed(4)));
}

function applyDefaults(meta) {
  const defaults = meta.defaults;
  $("regular-price").value = String(defaults.regular_price);
  $("cost-ratio").value = toPercentInput(defaults.cost_ratio);
  $("min-margin").value = toPercentInput(defaults.min_gross_margin_rate);
  $("holding-rate").value = toPercentInput(defaults.holding_cost_rate_per_day);
  $("horizon").value = String(defaults.planning_horizon_days);
  state.inventoryDirty = false;
}

function populateSelectors(meta) {
  const seriesSelect = $("series-select");
  seriesSelect.replaceChildren();
  for (const item of meta.series) {
    const option = document.createElement("option");
    option.value = seriesKey(item.store_id, item.product_id);
    option.textContent = `门店 ${item.store_id} · 商品 ${item.product_id}`;
    seriesSelect.appendChild(option);
  }

  const dateSelect = $("date-select");
  dateSelect.replaceChildren();
  for (const date of meta.dates) {
    const option = document.createElement("option");
    option.value = date;
    option.textContent = date;
    dateSelect.appendChild(option);
  }

  if (meta.series.length > 0) seriesSelect.selectedIndex = 0;
  if (meta.dates.length > 0) dateSelect.selectedIndex = 0;
}

function currentBasePayload() {
  const key = $("series-select").value;
  if (!key) throw new Error("请选择商品");
  const date = $("date-select").value;
  if (!date) throw new Error("请选择日期");
  const horizon = readNumber("horizon", "计划期", { integer: true, min: 1, max: 14 });
  return {
    ...parseSeriesKey(key),
    date,
    planning_horizon_days: horizon,
  };
}

function renderContext(data) {
  const strip = $("context-strip");
  strip.replaceChildren();
  const context = data.context;
  const chips = [
    context.holiday_flag ? "节假日" : "非节假日",
    context.activity_flag ? "有活动" : "无活动",
    `折扣：${context.historical_discount < 1 - 1e-9 ? multiplierText(context.historical_discount) : "原价"}`,
    `温度 ${fmt(context.avg_temperature, 1)}℃`,
    `降水 ${fmt(context.precpt, 1)}`,
    `湿度 ${fmt(context.avg_humidity, 0)}%`,
    `风力 ${fmt(context.avg_wind_level, 1)}`,
  ];
  for (const text of chips) {
    const span = document.createElement("span");
    span.className = "context-chip";
    span.textContent = text;
    strip.appendChild(span);
  }
  $("forecast-line").textContent =
    `原价下未来 ${data.base_forecast.length} 天预计销量：` +
    data.base_forecast.map((value) => fmt(value, 2)).join(" → ");

  if (!state.inventoryDirty) {
    $("on-hand").value = String(data.defaults.on_hand ?? 0);
    $("remaining-days").value = String(data.defaults.remaining_days ?? 3);
  }
}

async function refreshContext() {
  if (!state.meta) return;
  clearError();

  let base;
  try {
    base = currentBasePayload();
  } catch (error) {
    showError(error.message);
    return;
  }

  const seq = ++state.contextSeq;
  const params = new URLSearchParams({
    store_id: base.store_id,
    product_id: base.product_id,
    date: base.date,
    planning_horizon_days: String(base.planning_horizon_days),
  });

  try {
    const data = await fetchJson(`/api/context?${params.toString()}`);
    if (seq !== state.contextSeq) return;
    renderContext(data);
  } catch (error) {
    if (seq !== state.contextSeq) return;
    $("context-strip").replaceChildren();
    $("forecast-line").textContent = "";
    showError(`读取上下文失败：${error.message}`);
  }
}

function renderQuote(data) {
  $("result-empty").classList.add("hidden");
  $("result-body").classList.remove("hidden");
  $("result-time").textContent =
    `门店 ${data.store_id} · 商品 ${data.product_id} · ${data.date}`;

  const decision = data.decision;
  $("suggested-price").textContent = `¥ ${fmt(decision.price)}`;
  $("suggested-multiplier").textContent = multiplierText(decision.multiplier);

  const reason = $("suggested-reason");
  reason.textContent = decision.reason_label || decision.reason;
  reason.className = "badge subtle";
  if (decision.reason === "markdown") reason.classList.add("markdown");
  if (decision.reason === "markup") reason.classList.add("markup");

  $("expected-demand").textContent = fmt(decision.expected_demand_today, 2);
  $("expected-value").textContent = fmt(decision.expected_value, 2);
  $("min-price").textContent =
    `¥ ${fmt(data.constraints.minimum_price)}（${multiplierText(data.constraints.minimum_price_multiplier)}）`;

  const candidates = data.candidates;
  $("candidate-hint").textContent =
    `共 ${data.candidate_count} 个候选价，按预计价值展示前 ${candidates.length} 个，高亮为建议方案`;
  const rows = candidates.map((candidate) => [
    fmt(candidate.price),
    multiplierText(candidate.multiplier),
    fmt(candidate.expected_demand_today, 2),
    fmt(candidate.expected_value, 2),
    candidate.is_selected ? "建议" : "",
  ]);
  const table = buildTable(
    ["售价", "价格倍数", "今日预计销量", "计划期预计价值", "结果"],
    rows,
    { rowClass: (index) => (candidates[index].is_selected ? "highlight" : null) },
  );
  $("candidate-table").replaceChildren(table);
}

async function handleQuote(event) {
  event.preventDefault();
  if (state.quoteBusy) return;
  if (!state.meta) {
    showError("页面还在加载，请稍后再试");
    return;
  }
  clearError();

  let payload;
  try {
    payload = {
      ...currentBasePayload(),
      regular_price: readNumber("regular-price", "原价", { min: 0.0001 }),
      cost_ratio: readNumber("cost-ratio", "进价占比", { min: 0, max: 99.9 }) / 100,
      min_gross_margin_rate: readNumber("min-margin", "最低毛利率", { min: 0, max: 99 }) / 100,
      holding_cost_rate_per_day:
        readNumber("holding-rate", "每日持有成本", { min: 0 }) / 100,
      on_hand: readNumber("on-hand", "现有库存", { min: 0 }),
      remaining_days: readNumber("remaining-days", "库存还能卖的天数", {
        integer: true,
        min: 1,
        max: 365,
      }),
    };
  } catch (error) {
    showError(error.message);
    return;
  }

  state.quoteBusy = true;
  const button = $("submit-btn");
  const originalText = button.textContent;
  button.disabled = true;
  button.textContent = "计算中…";
  try {
    const data = await fetchJson("/api/quote", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderQuote(data);
  } catch (error) {
    showError(`计算失败：${error.message}`);
  } finally {
    state.quoteBusy = false;
    button.disabled = false;
    button.textContent = originalText;
  }
}

function renderMeta(meta) {
  const chips = $("model-chips");
  chips.replaceChildren();
  const model = meta.model;
  const chipTexts = [
    `模型 ${model.model_type || "LightGBMRegressor"}`,
    `${model.best_iteration ?? "—"} 棵树`,
    `测试 MAE ${fmt(model.test_mae, 3)}`,
    `测试 WMAPE ${pct(model.test_wmape, 1)}`,
  ];
  for (const text of chipTexts) {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = text;
    chips.appendChild(chip);
  }
}

async function handleReset() {
  if (!state.meta) return;
  clearError();
  applyDefaults(state.meta);
  await refreshContext();
}

function bindEvents() {
  $("quote-form").addEventListener("submit", handleQuote);
  $("reset-btn").addEventListener("click", () => {
    handleReset();
  });
  $("series-select").addEventListener("change", () => {
    state.inventoryDirty = false;
    refreshContext();
  });
  $("date-select").addEventListener("change", () => {
    state.inventoryDirty = false;
    refreshContext();
  });
  $("horizon").addEventListener("change", () => {
    refreshContext();
  });
  $("on-hand").addEventListener("input", () => {
    state.inventoryDirty = true;
  });
  $("remaining-days").addEventListener("input", () => {
    state.inventoryDirty = true;
  });

  $("settings-btn").addEventListener("click", (event) => {
    event.stopPropagation();
    toggleSettingsMenu();
  });
  $("open-model-btn").addEventListener("click", () => {
    openModelModal();
  });
  $("close-model-btn").addEventListener("click", closeModelModal);
  $("model-backdrop").addEventListener("click", closeModelModal);
  document.addEventListener("click", (event) => {
    const root = $("settings-root");
    if (event.target instanceof Node && root.contains(event.target)) return;
    closeSettingsMenu();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    if (!$("model-modal").classList.contains("hidden")) {
      closeModelModal();
    } else {
      closeSettingsMenu();
    }
  });
}

async function init() {
  bindEvents();
  try {
    const meta = await fetchJson("/api/meta");
    state.meta = meta;
    const rules = meta.price_rules;
    $("grid-note").textContent =
      `${multiplierText(rules.min_multiplier)} ～ ${multiplierText(rules.max_multiplier)}，` +
      `候选价按 ${rules.price_step} 元一档枚举`;
    populateSelectors(meta);
    applyDefaults(meta);
    renderMeta(meta);
    await refreshContext();
  } catch (error) {
    showError(`初始化失败：${error.message}`);
  }
}

document.addEventListener("DOMContentLoaded", init);
