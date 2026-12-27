/**
 * ECharts hydration for fenced `echarts` blocks in Markdown answers.
 *
 * ECharts itself is vendored at /vendor/echarts.min.js and loaded lazily on
 * first use, so non-chart sessions pay no bundle cost. Config is strict JSON
 * parsed from the answer and sanitized before rendering.
 */

import { copyText, toast } from "./ui.js";

const MAX_CONFIG_LENGTH = 512 * 1024;
const EXTERNAL_SYMBOL = /^image:\/\//i;
const resizeObservers = new WeakMap();

let echartsPromise = null;
let chartEventsBound = false;

function loadECharts() {
  if (window.echarts) return Promise.resolve(window.echarts);
  if (!echartsPromise) {
    echartsPromise = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = "/vendor/echarts.min.js";
      script.async = true;
      script.onload = () => {
        if (window.echarts) resolve(window.echarts);
        else reject(new Error("ECharts 未能初始化"));
      };
      script.onerror = () => reject(new Error("ECharts 资源加载失败"));
      document.head.appendChild(script);
    }).catch((error) => {
      echartsPromise = null;
      throw error;
    });
  }
  return echartsPromise;
}

function isDarkTheme() {
  return document.documentElement.dataset.theme === "dark";
}

/* -------------------------------------------------------------------------
   Option parsing & sanitization
   ------------------------------------------------------------------------- */
function scrubExternalResources(node) {
  if (Array.isArray(node)) {
    node.forEach(scrubExternalResources);
    return;
  }
  if (!node || typeof node !== "object") return;
  Object.keys(node).forEach((key) => {
    const value = node[key];
    if (key === "image" && typeof value === "string") {
      delete node[key];
      return;
    }
    if ((key === "symbol" || key === "icon") && typeof value === "string" && EXTERNAL_SYMBOL.test(value)) {
      node[key] = "circle";
      return;
    }
    if (key === "graphic") {
      sanitizeGraphic(value);
      return;
    }
    scrubExternalResources(value);
  });
}

function sanitizeGraphic(graphic) {
  const elements = Array.isArray(graphic) ? graphic : [graphic];
  elements.forEach((element) => {
    if (!element || typeof element !== "object") return;
    if (element.type === "image") {
      element.type = "group";
      element.children = [];
    }
    if (element.style && typeof element.style === "object" && "image" in element.style) {
      delete element.style.image;
    }
    if (element.children) sanitizeGraphic(element.children);
  });
}

function sanitizeOption(raw) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    throw new Error("图表配置必须是 JSON 对象");
  }
  if (raw.tooltip) {
    const tooltips = Array.isArray(raw.tooltip) ? raw.tooltip : [raw.tooltip];
    tooltips.forEach((tooltip) => {
      if (!tooltip || typeof tooltip !== "object") return;
      // String tooltip formatters are rendered as HTML by ECharts; drop them
      // and let ECharts use its default escaped formatter.
      if (typeof tooltip.formatter === "string") delete tooltip.formatter;
      if (typeof tooltip.extraCssText === "string") delete tooltip.extraCssText;
    });
  }
  scrubExternalResources(raw);
  return raw;
}

function extractTitle(option) {
  const title = Array.isArray(option.title) ? option.title[0] : option.title;
  if (title && typeof title === "object") {
    for (const key of ["text", "subtext"]) {
      if (typeof title[key] === "string" && title[key].trim()) return title[key].trim();
    }
  }
  return "";
}

/* -------------------------------------------------------------------------
   Lifecycle helpers
   ------------------------------------------------------------------------- */
function disposeCanvas(canvasEl) {
  if (!canvasEl) return;
  const observer = resizeObservers.get(canvasEl);
  if (observer) {
    observer.disconnect();
    resizeObservers.delete(canvasEl);
  }
  if (window.echarts) {
    const instance = window.echarts.getInstanceByDom(canvasEl);
    if (instance) instance.dispose();
  }
}

export function disposeCharts(root) {
  if (!root) return;
  if (root.matches?.("[data-echarts-canvas]")) disposeCanvas(root);
  root.querySelectorAll?.("[data-echarts-canvas]").forEach(disposeCanvas);
}

function observeSize(canvasEl, chart) {
  if (typeof ResizeObserver === "undefined") {
    const onResize = () => {
      if (canvasEl.isConnected) chart.resize();
    };
    window.addEventListener("resize", onResize);
    resizeObservers.set(canvasEl, { disconnect: () => window.removeEventListener("resize", onResize) });
    return;
  }
  const target = canvasEl.closest("[data-echarts-card]") || canvasEl;
  let frame = 0;
  const observer = new ResizeObserver(() => {
    window.cancelAnimationFrame(frame);
    frame = window.requestAnimationFrame(() => {
      if (!canvasEl.isConnected) return;
      if (canvasEl.clientWidth > 0 && canvasEl.clientHeight > 0) chart.resize();
    });
  });
  observer.observe(target);
  resizeObservers.set(canvasEl, observer);
}

function showCardError(card, message, showConfig = true) {
  const canvasEl = card.querySelector("[data-echarts-canvas]");
  if (canvasEl) {
    disposeCanvas(canvasEl);
    canvasEl.hidden = true;
  }
  const statusEl = card.querySelector("[data-echarts-status]");
  if (statusEl) {
    statusEl.hidden = false;
    statusEl.className = "echarts-status is-error";
    statusEl.textContent = message;
  }
  const configEl = card.querySelector("[data-echarts-config]");
  if (configEl && showConfig) {
    configEl.hidden = false;
    const toggle = card.querySelector("[data-echarts-toggle]");
    if (toggle) {
      toggle.setAttribute("aria-expanded", "true");
      const label = toggle.querySelector("span");
      if (label) label.textContent = "收起配置";
    }
  }
  card.dataset.echartsState = "error";
}

function renderChartCard(echarts, card) {
  if (!card.isConnected) return;
  if (card.dataset.echartsState === "loading" || card.dataset.echartsState === "ready") return;
  card.dataset.echartsState = "loading";

  const canvasEl = card.querySelector("[data-echarts-canvas]");
  const configEl = card.querySelector("[data-echarts-config]");
  const statusEl = card.querySelector("[data-echarts-status]");
  const raw = (configEl?.textContent || "").trim();

  let option;
  try {
    if (!raw) throw new Error("配置为空");
    if (raw.length > MAX_CONFIG_LENGTH) throw new Error("配置体积超出上限");
    option = sanitizeOption(JSON.parse(raw));
  } catch (error) {
    showCardError(card, `图表配置解析失败：${error?.message || "无效的 JSON"}`);
    return;
  }

  if (!canvasEl) return;
  try {
    disposeCanvas(canvasEl);
    const dark = isDarkTheme();
    const chart = echarts.init(canvasEl, dark ? "dark" : null, { renderer: "canvas" });
    if (!("backgroundColor" in option)) option.backgroundColor = "transparent";
    chart.setOption(option, true);
    canvasEl.hidden = false;
    if (statusEl) statusEl.hidden = true;
    const titleEl = card.querySelector("[data-echarts-title]");
    const title = extractTitle(option);
    if (titleEl && title) titleEl.textContent = title;
    if (title) canvasEl.setAttribute("aria-label", `ECharts 图表：${title}`);
    observeSize(canvasEl, chart);
    card.dataset.echartsState = "ready";
  } catch (error) {
    showCardError(card, `图表渲染失败：${error?.message || "配置不受支持"}`);
  }
}

/* -------------------------------------------------------------------------
   Public API
   ------------------------------------------------------------------------- */
function bindChartEvents() {
  if (chartEventsBound) return;
  chartEventsBound = true;
  document.addEventListener("click", async (event) => {
    const copyBtn = event.target.closest?.("[data-echarts-copy]");
    if (copyBtn) {
      const card = copyBtn.closest("[data-echarts-card]");
      const raw = card?.querySelector("[data-echarts-config]")?.textContent || "";
      if (raw) {
        const ok = await copyText(raw);
        toast(ok ? "图表配置已复制" : "复制失败", ok ? "success" : "danger", 1800);
      }
      return;
    }
    const toggleBtn = event.target.closest?.("[data-echarts-toggle]");
    if (toggleBtn) {
      const card = toggleBtn.closest("[data-echarts-card]");
      const configEl = card?.querySelector("[data-echarts-config]");
      if (!configEl) return;
      const willOpen = configEl.hidden;
      configEl.hidden = !willOpen;
      toggleBtn.setAttribute("aria-expanded", willOpen ? "true" : "false");
      const label = toggleBtn.querySelector("span");
      if (label) label.textContent = willOpen ? "收起配置" : "查看配置";
    }
  });
}

export function hydrateCharts(root) {
  if (!root) return;
  bindChartEvents();
  const cards = Array.from(root.querySelectorAll?.("[data-echarts-card]:not([data-echarts-state])") || []);
  if (!cards.length) return;
  cards.forEach((card) => {
    card.dataset.echartsState = "loading";
    const statusEl = card.querySelector("[data-echarts-status]");
    if (statusEl) statusEl.hidden = false;
  });
  loadECharts()
    .then((echarts) => {
      cards.forEach((card) => {
        if (!card.isConnected) return;
        card.dataset.echartsState = "";
        renderChartCard(echarts, card);
      });
    })
    .catch((error) => {
      cards.forEach((card) => {
        if (card.isConnected) showCardError(card, error?.message || "ECharts 加载失败");
      });
    });
}

export function refreshCharts(root = document) {
  if (!window.echarts || !root) return;
  const cards = Array.from(root.querySelectorAll?.("[data-echarts-card]") || []).filter(
    (card) => card.isConnected && card.dataset.echartsState === "ready"
  );
  cards.forEach((card) => {
    const canvasEl = card.querySelector("[data-echarts-canvas]");
    const statusEl = card.querySelector("[data-echarts-status]");
    disposeCanvas(canvasEl);
    if (canvasEl) canvasEl.hidden = false;
    if (statusEl) {
      statusEl.hidden = false;
      statusEl.className = "echarts-status";
      statusEl.textContent = "正在渲染图表…";
    }
    card.dataset.echartsState = "";
    renderChartCard(window.echarts, card);
  });
}
