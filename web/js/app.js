/**
 * Dawu Agent workbench application shell.
 */

import {
  apiGet,
  clearSession,
  confirmAnswer,
  downloadUrl,
  getAgentInfo,
  getDataOverview,
  getSession,
  getSessions,
  logout,
  respondPermission,
  streamChat,
} from "./api.js";
import { refreshCharts } from "./charts.js";
import { DataView } from "./data-view.js";
import { openPreview } from "./preview.js";
import { Transcript } from "./transcript.js";
import {
  confirmDialog,
  copyText,
  dateGroup,
  debounce,
  escapeHtml,
  formatNumber,
  formatRelativeTime,
  hydrateIcons,
  icon,
  storageGet,
  storageSet,
  toast,
  truncate,
} from "./ui.js";

const els = {
  appShell: document.getElementById("app-shell"),
  sidebar: document.getElementById("sidebar"),
  sidebarBackdrop: document.getElementById("sidebar-backdrop"),
  rightPanelBackdrop: document.getElementById("right-panel-backdrop"),
  sessionList: document.getElementById("session-list"),
  sessionSearch: document.getElementById("session-search"),
  chatView: document.getElementById("chat-view"),
  chatScroll: document.getElementById("chat-scroll"),
  chatThread: document.getElementById("chat-thread"),
  dataView: document.getElementById("data-view"),
  dataViewRoot: document.getElementById("data-view-root"),
  chatInput: document.getElementById("chat-input"),
  sendBtn: document.getElementById("send-btn"),
  stopBtn: document.getElementById("stop-btn"),
  composer: document.getElementById("composer"),
  runStatus: document.getElementById("run-status"),
  runStatusText: document.getElementById("run-status-text"),
  topbarEyebrow: document.getElementById("topbar-eyebrow"),
  topbarTitle: document.getElementById("topbar-title"),
  rightPanelBody: document.getElementById("right-panel-body"),
  artifactCount: document.getElementById("artifact-count"),
  rpTabs: Array.from(document.querySelectorAll(".rp-tab")),
  navItems: Array.from(document.querySelectorAll(".nav-item")),
};

const state = {
  activeSessionId: "",
  activeView: "chat",
  isStreaming: false,
  abortController: null,
  sessions: [],
  sessionSearch: "",
  agentInfo: null,
  agentInfoError: "",
  dataOverview: null,
  dataOverviewError: "",
  artifacts: [],
  rightPanelTab: "overview",
  currentTitle: "新会话",
  sessionMeta: null,
  openSeq: 0,
  sessionLoaded: false,
  isComposing: false,
  lastStatus: "idle",
};

const isMobile = () => window.innerWidth <= 1080;

function generateSessionId() {
  const uuid =
    typeof crypto !== "undefined" && crypto.randomUUID
      ? crypto.randomUUID()
      : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
  return `web-${uuid}`;
}

function isValidSessionId(id) {
  return /^web-[A-Za-z0-9_-]{6,64}$/.test(String(id || ""));
}

function setActiveSessionId(id) {
  state.activeSessionId = id;
  storageSet("dawu.activeSession", id);
  const url = new URL(window.location.href);
  if (state.activeView === "data") {
    url.searchParams.delete("session");
  } else {
    url.searchParams.set("session", id);
  }
  window.history.replaceState(null, "", url);
}

function initIcons() {
  hydrateIcons();
  const map = {
    "sidebar-close-btn": ["x", 16],
    "refresh-sessions-btn": ["refresh", 13],
    "sidebar-toggle-btn": ["panel-left", 17],
    "right-panel-toggle-btn": ["panel-right", 17],
    "right-panel-close-btn": ["x", 15],
    "clear-session-btn": ["trash", 16],
  };
  Object.entries(map).forEach(([id, [name, size]]) => {
    const node = document.getElementById(id);
    if (node) node.innerHTML = icon(name, size);
  });
  const newIcon = document.querySelector(".new-session-icon");
  if (newIcon) newIcon.innerHTML = icon("plus", 16);
}

/* ---------------------------------------------------------------------------
   Theme & layout
   --------------------------------------------------------------------------- */
function applyTheme(theme) {
  const resolved = theme === "dark" ? "dark" : "light";
  document.documentElement.dataset.theme = resolved;
  storageSet("dawu.theme", resolved);
  const btn = document.getElementById("theme-toggle-btn");
  if (btn) {
    const iconWrap = btn.querySelector(".foot-icon");
    const label = btn.querySelector(".foot-label");
    if (iconWrap) iconWrap.innerHTML = icon(resolved === "dark" ? "sun" : "moon", 15);
    if (label) label.textContent = resolved === "dark" ? "浅色模式" : "深色模式";
  }
  refreshCharts(document);
}

function initTheme() {
  const stored = storageGet("dawu.theme");
  if (stored === "dark" || stored === "light") {
    applyTheme(stored);
    return;
  }
  const prefersDark =
    window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  applyTheme(prefersDark ? "dark" : "light");
}

function toggleTheme() {
  const current = document.documentElement.dataset.theme === "dark" ? "dark" : "light";
  applyTheme(current === "dark" ? "light" : "dark");
}

function toggleSidebar() {
  if (isMobile()) {
    els.appShell.classList.toggle("sidebar-open");
  } else {
    const collapsed = els.appShell.classList.toggle("sidebar-collapsed");
    storageSet("dawu.sidebarCollapsed", collapsed ? "1" : "0");
  }
}

function closeSidebar() {
  els.appShell.classList.remove("sidebar-open");
}

function toggleRightPanel(forceOpen = null) {
  if (isMobile()) {
    const open =
      forceOpen !== null
        ? forceOpen
        : !els.appShell.classList.contains("right-panel-open");
    els.appShell.classList.toggle("right-panel-open", open);
  } else {
    const collapsed = els.appShell.classList.contains("right-panel-collapsed");
    const shouldOpen = forceOpen !== null ? forceOpen : collapsed;
    els.appShell.classList.toggle("right-panel-collapsed", !shouldOpen);
    storageSet("dawu.rightPanelCollapsed", shouldOpen ? "0" : "1");
  }
}

function closeRightPanel() {
  els.appShell.classList.remove("right-panel-open");
}

function initLayout() {
  if (!isMobile() && storageGet("dawu.sidebarCollapsed") === "1") {
    els.appShell.classList.add("sidebar-collapsed");
  }
  if (!isMobile() && storageGet("dawu.rightPanelCollapsed") === "1") {
    els.appShell.classList.add("right-panel-collapsed");
  }
  window.addEventListener("resize", () => {
    if (!isMobile()) {
      els.appShell.classList.remove("sidebar-open", "right-panel-open");
    }
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      closeSidebar();
      closeRightPanel();
    }
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
      event.preventDefault();
      startNewSession();
    }
  });
}

/* ---------------------------------------------------------------------------
   Run status & right panel
   --------------------------------------------------------------------------- */
function setRunStatus(kind, text) {
  state.lastStatus = kind;
  if (els.runStatus) els.runStatus.dataset.state = kind;
  if (els.runStatusText) els.runStatusText.textContent = text;
}

function handleTranscriptStatus(kind, reason) {
  if (kind === "running") setRunStatus("running", "运行中");
  else if (kind === "permission") setRunStatus("permission", "等待授权");
  else if (kind === "error" || kind === "expired") setRunStatus("error", reason || "已结束");
  else if (kind === "paused") setRunStatus("idle", "已暂停");
  else if (kind === "idle") {
    if (state.isStreaming) setRunStatus("running", "收尾中");
    else setRunStatus("idle", "就绪");
  }
  renderRightPanel();
}

function permissionModeLabel(mode) {
  const labels = {
    default: "默认（写入/执行需确认）",
    ask: "每次调用均需确认",
    accept_edits: "自动接受文件编辑",
    plan: "仅只读，禁止写入与执行",
    accept_all: "允许全部工具",
    bypass_permissions: "绕过权限（硬编码拒绝除外）",
  };
  return labels[mode] || mode || "default";
}

function renderRightPanel() {
  if (!els.rightPanelBody) return;
  const stats = transcript ? transcript.getStats() : { turns: 0, toolCalls: 0, artifacts: state.artifacts };
  if (els.artifactCount) els.artifactCount.textContent = String(state.artifacts.length);
  els.rpTabs.forEach((tab) => {
    tab.classList.toggle("active", tab.dataset.rpTab === state.rightPanelTab);
  });

  if (state.rightPanelTab === "overview") {
    els.rightPanelBody.innerHTML = renderRightOverview(stats);
  } else if (state.rightPanelTab === "artifacts") {
    els.rightPanelBody.innerHTML = renderRightArtifacts(stats);
  } else {
    els.rightPanelBody.innerHTML = renderRightData();
  }
}

function renderRightOverview(stats) {
  const info = state.agentInfo;
  const sessionTitle = state.currentTitle || "新会话";
  const modelName = info?.model || "未配置";
  const skills = info?.skills || [];
  const features = info?.features || {};
  const featureTags = [
    ["多 Agent", features.multi_agent],
    ["向量记忆", features.vector_memory],
    ["沙箱", features.sandbox],
    ["审计日志", features.audit_log],
  ]
    .filter(([, enabled]) => enabled)
    .map(([label]) => `<span class="tag">${label}</span>`)
    .join("");
  const skillHtml = skills.length
    ? `<div class="capability-list">${skills
        .slice(0, 5)
        .map(
          (skill) => `
            <div class="capability-item">
              ${icon("sparkles", 14)}
              <div style="min-width:0">
                <div class="capability-name">${escapeHtml(skill.name)}</div>
                <div class="capability-desc">${escapeHtml(skill.description || "")}</div>
              </div>
            </div>
          `
        )
        .join("")}${skills.length > 5 ? `<div class="cell-sub">另有 ${skills.length - 5} 个技能</div>` : ""}</div>`
    : `<div class="rp-empty">${state.agentInfoError ? escapeHtml(state.agentInfoError) : "未发现已注册技能，核心工具仍可用。"}</div>`;

  return `
    <div class="rp-section">
      <div class="rp-section-title"><span>当前会话</span></div>
      <div class="rp-card" style="margin-bottom:10px">
        <div class="rp-card-title">${escapeHtml(sessionTitle)}</div>
        <div class="rp-card-sub">${escapeHtml(state.activeSessionId || "新会话")}</div>
      </div>
      <div class="rp-stat-grid">
        <div class="rp-stat"><div class="rp-stat-value">${formatNumber(stats.turns || 0)}</div><div class="rp-stat-label">执行轮次</div></div>
        <div class="rp-stat"><div class="rp-stat-value">${formatNumber(stats.toolCalls || 0)}</div><div class="rp-stat-label">工具调用</div></div>
        <div class="rp-stat"><div class="rp-stat-value">${formatNumber(state.artifacts.length)}</div><div class="rp-stat-label">产出文件</div></div>
        <div class="rp-stat"><div class="rp-stat-value">${info?.skills ? formatNumber(info.skills.length) : "—"}</div><div class="rp-stat-label">可用技能</div></div>
      </div>
    </div>
    <div class="rp-section">
      <div class="rp-section-title">
        <span>运行配置</span>
        <button class="icon-btn xs" type="button" data-rp-refresh-info title="刷新能力信息">${icon("refresh", 13)}</button>
      </div>
      <div class="rp-card">
        <div class="rp-kv">
          <div class="rp-kv-row"><span class="rp-kv-key">模型</span><span class="rp-kv-value">${escapeHtml(modelName)}</span></div>
          <div class="rp-kv-row"><span class="rp-kv-key">权限模式</span><span class="rp-kv-value">${escapeHtml(
            permissionModeLabel(info?.permission_mode)
          )}</span></div>
          <div class="rp-kv-row"><span class="rp-kv-key">Agent</span><span class="rp-kv-value">${escapeHtml(
            info?.name || "Dawu Agent"
          )}</span></div>
        </div>
        ${featureTags ? `<div class="tag-list" style="margin-top:10px">${featureTags}</div>` : ""}
      </div>
    </div>
    <div class="rp-section">
      <div class="rp-section-title"><span>技能与能力</span><span>${skills.length}</span></div>
      ${skillHtml}
    </div>
    <div class="rp-section">
      <div class="rp-section-title"><span>快捷入口</span></div>
      <div class="rp-card">
        <button class="rp-link-btn" type="button" data-rp-open-view="data">${icon("database", 13)}<span>查看数据资产与关系确认</span></button>
      </div>
    </div>
  `;
}

function renderRightArtifacts() {
  if (!state.artifacts.length) {
    return `<div class="rp-empty">暂无产出文件。<br />Agent 生成报告、图表或数据文件后会自动出现在这里。</div>`;
  }
  const items = state.artifacts
    .map(
      (file) => `
        <div class="artifact-item">
          <button class="artifact-open" type="button" data-artifact-preview="${escapeHtml(file.path)}" title="点击在线预览">
            <span class="artifact-icon">${icon("file", 15)}</span>
            <span style="min-width:0;flex:1">
              <span class="artifact-name" style="display:block">${escapeHtml(file.name)}</span>
              <span class="artifact-path" style="display:block">${escapeHtml(file.path)}</span>
            </span>
          </button>
          <div class="artifact-actions">
            <button class="icon-btn xs" type="button" data-artifact-preview="${escapeHtml(file.path)}" title="预览" aria-label="预览 ${escapeHtml(file.name)}">${icon("eye", 14)}</button>
            <a class="icon-btn xs" href="${downloadUrl(file.path)}" target="_blank" rel="noopener" title="下载" aria-label="下载 ${escapeHtml(file.name)}">${icon("download", 14)}</a>
          </div>
        </div>
      `
    )
    .join("");
  return `<div class="rp-section"><div class="rp-section-title"><span>产出文件</span><span>${state.artifacts.length}</span></div><div class="artifact-list">${items}</div></div>`;
}

function renderRightData() {
  if (state.dataOverviewError) {
    return `<div class="rp-empty">${escapeHtml(state.dataOverviewError)}<div style="margin-top:10px"><button class="ghost-btn accent" type="button" data-rp-refresh-data>重试</button></div></div>`;
  }
  const overview = state.dataOverview;
  if (!overview) {
    return `<div class="loading-block">正在读取数据资产…</div>`;
  }
  const stats = overview.stats || {};
  const sources = (overview.sources || []).slice(0, 5);
  const sourceItems = sources.length
    ? `<div class="artifact-list">${sources
        .map(
          (source) => `
            <button class="artifact-item" type="button" data-rp-open-view="data" style="text-align:left;width:100%">
              <span class="artifact-icon">${icon("database", 15)}</span>
              <span style="min-width:0;flex:1">
                <span class="artifact-name" style="display:block">${escapeHtml(source.name)}</span>
                <span class="artifact-path" style="display:block">${formatNumber(source.table_count || 0)} 张表 · ${
                  source.surveyed_at ? "已调研" : "未调研"
                }</span>
              </span>
            </button>
          `
        )
        .join("")}</div>`
    : `<div class="rp-empty">尚未配置数据源</div>`;
  return `
    <div class="rp-section">
      <div class="rp-section-title">
        <span>数据资产</span>
        <button class="icon-btn xs" type="button" data-rp-refresh-data title="刷新数据概览">${icon("refresh", 13)}</button>
      </div>
      <div class="rp-stat-grid">
        <div class="rp-stat"><div class="rp-stat-value">${formatNumber(stats.sources || 0)}</div><div class="rp-stat-label">数据源</div></div>
        <div class="rp-stat"><div class="rp-stat-value">${formatNumber(stats.tables || 0)}</div><div class="rp-stat-label">数据表</div></div>
        <div class="rp-stat"><div class="rp-stat-value">${formatNumber(stats.metrics || 0)}</div><div class="rp-stat-label">语义指标</div></div>
        <div class="rp-stat"><div class="rp-stat-value">${formatNumber(stats.pending_relationships || 0)}</div><div class="rp-stat-label">待确认关系</div></div>
      </div>
    </div>
    <div class="rp-section">
      <div class="rp-section-title"><span>数据源</span></div>
      ${sourceItems}
    </div>
    <div class="rp-section">
      <div class="rp-card">
        <button class="rp-link-btn" type="button" data-rp-open-view="data">${icon("arrow-right", 13)}<span>进入数据资产工作区</span></button>
      </div>
    </div>
  `;
}

async function refreshAgentInfo() {
  try {
    state.agentInfo = await getAgentInfo();
    state.agentInfoError = "";
  } catch (error) {
    state.agentInfoError = error?.message || "读取能力信息失败";
  }
  renderRightPanel();
  renderHeroIfEmpty();
}

async function refreshDataOverview({ silent = true } = {}) {
  try {
    state.dataOverview = await getDataOverview();
    state.dataOverviewError = "";
  } catch (error) {
    state.dataOverviewError = error?.message || "数据子系统不可用";
  }
  if (!silent) renderRightPanel();
  else if (state.rightPanelTab === "data") renderRightPanel();
}

/* ---------------------------------------------------------------------------
   Session list & navigation
   --------------------------------------------------------------------------- */
async function loadSessions({ showError = false } = {}) {
  try {
    const data = await getSessions(60);
    state.sessions = data.sessions || [];
  } catch (error) {
    if (showError) toast(error?.message || "加载会话列表失败", "danger");
  }
  renderSessionList();
  updateTopbar();
}

function renderSessionList() {
  if (!els.sessionList) return;
  const term = state.sessionSearch.trim().toLowerCase();
  const filtered = state.sessions.filter((session) => {
    if (!term) return true;
    const haystack = `${session.title || ""} ${session.preview || ""}`.toLowerCase();
    return haystack.includes(term);
  });
  if (!filtered.length) {
    els.sessionList.innerHTML = `<div class="session-empty">${
      term ? "没有匹配的会话" : "暂无历史会话。<br />发送第一条消息后会自动保存。"
    }</div>`;
    return;
  }
  const groups = new Map();
  filtered.forEach((session) => {
    const group = dateGroup(session.updated_at);
    if (!groups.has(group)) groups.set(group, []);
    groups.get(group).push(session);
  });
  const html = Array.from(groups.entries())
    .map(
      ([group, items]) => `
        <div class="session-group-label">${escapeHtml(group)}</div>
        ${items
          .map(
            (session) => `
              <button class="session-item ${session.id === state.activeSessionId ? "active" : ""}" type="button" data-session-id="${escapeHtml(
                session.id
              )}" role="listitem">
                <div class="session-title">${escapeHtml(session.title || "新会话")}</div>
                ${
                  session.preview && session.preview !== session.title
                    ? `<div class="session-preview">${escapeHtml(truncate(session.preview, 60))}</div>`
                    : ""
                }
                <div class="session-meta">
                  <span>${formatRelativeTime(session.updated_at)}</span>
                  <span>·</span>
                  <span>${formatNumber(session.message_count || 0)} 条提问</span>
                </div>
              </button>
            `
          )
          .join("")}
      `
    )
    .join("");
  els.sessionList.innerHTML = html;
}

function updateTopbar() {
  if (!els.topbarTitle) return;
  if (state.activeView === "data") {
    els.topbarEyebrow.textContent = "数据资产";
    els.topbarTitle.textContent = "数据资产工作区";
    return;
  }
  els.topbarEyebrow.textContent = "会话工作台";
  els.topbarTitle.textContent = state.currentTitle || "新会话";
}

function setView(view) {
  const next = view === "data" ? "data" : "chat";
  state.activeView = next;
  els.chatView.hidden = next !== "chat";
  els.dataView.hidden = next !== "data";
  els.navItems.forEach((item) => {
    item.classList.toggle("active", item.dataset.view === next);
  });
  updateTopbar();
  closeSidebar();
  if (next === "data") {
    dataView.load({ silent: Boolean(dataView.overview) });
  }
  const url = new URL(window.location.href);
  if (next === "data") url.searchParams.delete("session");
  else if (state.activeSessionId) url.searchParams.set("session", state.activeSessionId);
  window.history.replaceState(null, "", url);
}

/* ---------------------------------------------------------------------------
   Hero
   --------------------------------------------------------------------------- */
function renderHero() {
  if (!els.chatThread) return;
  const info = state.agentInfo;
  const hour = new Date().getHours();
  const greeting = hour < 12 ? "上午好" : hour < 18 ? "下午好" : "晚上好";
  const chips = [
    { icon: "sparkles", label: "流式推理" },
    { icon: "wrench", label: "工具步骤可视化" },
    { icon: "shield", label: "敏感操作审批" },
    { icon: "clock", label: "会话持久化" },
  ];
  if (info?.model) chips.push({ icon: "bot", label: info.model });
  if (state.dataOverview?.stats?.sources) {
    chips.push({ icon: "database", label: `${state.dataOverview.stats.sources} 个数据源` });
  }
  const suggestions = [
    {
      icon: "database",
      title: "梳理数据源结构",
      desc: "探索当前数据源的表关系，生成一份数据地图",
      prompt: "请梳理当前已接入的数据源结构，说明主要数据表、表关系和可用的核心指标。",
    },
    {
      icon: "activity",
      title: "查询核心指标",
      desc: "基于语义层口径完成一次取数分析，并给出数据来源",
      prompt: "请查询当前数据源中的核心业务指标，说明计算口径、时间范围和来源表。",
    },
    {
      icon: "file",
      title: "生成分析报告",
      desc: "将分析过程与结论整理为可下载的报告文件",
      prompt: "请对当前数据做一次概览分析，并把结论整理成一份可下载的报告。",
    },
  ];
  els.chatThread.innerHTML = `
    <div class="hero" id="empty-state">
      <div class="hero-badge">${icon("sparkles", 13)}<span>Dawu Agent Workbench</span></div>
      <h2 class="hero-title">${greeting}，今天想让 Agent<br />帮你分析什么？</h2>
      <p class="hero-sub">描述目标、数据范围或口径要求。推理过程、工具调用与授权确认都会实时呈现在这里。</p>
      <div class="hero-chips">
        ${chips.map((chip) => `<span class="hero-chip">${icon(chip.icon, 13)}<span>${escapeHtml(chip.label)}</span></span>`).join("")}
      </div>
      <div class="hero-suggestions">
        ${suggestions
          .map(
            (item) => `
              <button class="suggestion-card" type="button" data-suggestion="${escapeHtml(item.prompt)}">
                <span class="suggestion-icon">${icon(item.icon, 14)}</span>
                <span class="suggestion-title">${item.title}</span>
                <span class="suggestion-desc">${item.desc}</span>
              </button>
            `
          )
          .join("")}
      </div>
    </div>
  `;
}

function renderHeroIfEmpty() {
  if (!state.sessionLoaded) return;
  if (els.chatThread.querySelector(".msg")) return;
  if (els.chatThread.querySelector(".hero")) {
    // Refresh dynamic chips when agent info arrives, without touching a running view.
    renderHero();
  } else if (!els.chatThread.children.length) {
    renderHero();
  }
}

/* ---------------------------------------------------------------------------
   Session lifecycle
   --------------------------------------------------------------------------- */
function resetTranscriptUi() {
  transcript.reset();
  state.artifacts = [];
  renderHero();
  renderRightPanel();
}

function startNewSession() {
  if (state.isStreaming) {
    toast("Agent 正在生成，请先停止当前任务", "danger");
    return;
  }
  const id = generateSessionId();
  state.sessionMeta = null;
  state.sessionLoaded = true;
  state.currentTitle = "新会话";
  setActiveSessionId(id);
  resetTranscriptUi();
  updateTopbar();
  renderSessionList();
  closeSidebar();
  setRunStatus("idle", "就绪");
  updateComposer();
  if (els.chatInput) els.chatInput.focus();
}

async function openSession(sessionId, { fallbackToNew = true } = {}) {
  if (!isValidSessionId(sessionId)) {
    if (fallbackToNew) startNewSession();
    return;
  }
  if (state.isStreaming) {
    toast("Agent 正在生成，请先停止当前任务", "danger");
    return;
  }
  const seq = ++state.openSeq;
  state.activeSessionId = sessionId;
  state.sessionLoaded = false;
  state.sessionMeta = null;
  state.currentTitle = "加载中…";
  state.artifacts = [];
  setActiveSessionId(sessionId);
  transcript.reset();
  els.chatThread.innerHTML = `<div class="hero"><div class="loading-block">正在加载会话记录…</div></div>`;
  renderRightPanel();
  updateTopbar();
  closeSidebar();

  try {
    const data = await getSession(sessionId);
    if (seq !== state.openSeq) return;
    state.sessionLoaded = true;
    state.sessionMeta = data;
    state.currentTitle = data.title || "新会话";
    state.artifacts = Array.isArray(data.artifacts) ? data.artifacts : [];
    transcript.reset();
    const events = Array.isArray(data.events) ? data.events : [];
    if (events.length) {
      transcript.replay(events);
      state.artifacts.forEach((artifact) => {
        transcript.handleEvent({ type: "file_ready", path: artifact.path, name: artifact.name });
      });
      if (!state.artifacts.length) renderRightPanel();
    } else {
      renderHero();
    }
    if (data.truncated) {
      toast("历史记录较长，仅加载了最近 5000 条事件", "info", 4200);
    }
    setRunStatus("idle", "就绪");
    renderRightPanel();
    updateTopbar();
    renderSessionList();
    if (els.chatScroll) els.chatScroll.scrollTop = els.chatScroll.scrollHeight;
  } catch (error) {
    if (seq !== state.openSeq) return;
    if (error?.status === 404 && fallbackToNew) {
      // A fresh client-side ID that has not produced any event yet.
      state.sessionLoaded = true;
      state.currentTitle = "新会话";
      resetTranscriptUi();
      updateTopbar();
      renderSessionList();
      setActiveSessionId(sessionId);
      return;
    }
    state.sessionLoaded = true;
    state.currentTitle = "新会话";
    renderHero();
    toast(error?.message || "加载会话失败", "danger");
  }
}

async function clearCurrentSession() {
  if (state.isStreaming) {
    toast("Agent 正在生成，请先停止当前任务", "danger");
    return;
  }
  const confirmed = await confirmDialog({
    title: "清空当前会话",
    message: "将结束当前 Agent 会话并开启一个新的空白会话。历史记录文件仍会保留在服务端。",
    confirmText: "清空并新建",
    danger: true,
  });
  if (!confirmed) return;
  const previous = state.activeSessionId;
  try {
    if (previous) await clearSession(previous);
  } catch {
    /* clearing is best-effort */
  }
  startNewSession();
  toast("已开始新会话", "success", 2000);
  loadSessions();
}

/* ---------------------------------------------------------------------------
   Composer
   --------------------------------------------------------------------------- */
function resizeInput() {
  const input = els.chatInput;
  if (!input) return;
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 180)}px`;
  input.style.overflowY = input.scrollHeight > 180 ? "auto" : "hidden";
}

function updateComposer() {
  if (!els.sendBtn) return;
  const hasText = Boolean(els.chatInput?.value.trim());
  els.sendBtn.disabled = state.isStreaming || !hasText;
  if (els.stopBtn) els.stopBtn.hidden = !state.isStreaming;
  if (els.composer) els.composer.classList.toggle("is-running", state.isStreaming);
  if (els.chatInput) {
    els.chatInput.placeholder = state.isStreaming
      ? "Agent 正在执行，可以先输入下一条消息…"
      : "描述你的分析目标，或直接提问…";
  }
}

function setStreaming(value) {
  state.isStreaming = value;
  updateComposer();
}

function stopGeneration() {
  if (!state.abortController) return;
  setRunStatus("running", "正在停止…");
  state.abortController.abort();
}

function handleStreamSideEffects(event) {
  if (!event || !event.type) return;
  if (
    ["tool_use", "tool_result", "permission_request", "file_ready", "final_response"].includes(
      event.type
    )
  ) {
    renderRightPanel();
  }
  if (event.type === "user_message" && state.currentTitle === "新会话") {
    const firstLine = String(event.content || "").trim().split("\n")[0];
    if (firstLine) {
      state.currentTitle = truncate(firstLine, 40);
      updateTopbar();
    }
  }
}

async function sendMessage(prefilled = null) {
  if (state.isStreaming) return;
  const input = els.chatInput;
  const message = (prefilled !== null ? prefilled : input?.value || "").trim();
  if (!message) return;
  if (!isValidSessionId(state.activeSessionId)) {
    state.activeSessionId = generateSessionId();
    setActiveSessionId(state.activeSessionId);
  }
  if (prefilled === null && input) {
    input.value = "";
    resizeInput();
  }
  closeSidebar();
  if (state.activeView !== "chat") setView("chat");

  transcript.appendOptimisticUser(message);
  if (state.currentTitle === "新会话") {
    state.currentTitle = truncate(message.split("\n")[0], 40);
    updateTopbar();
  }
  const controller = new AbortController();
  state.abortController = controller;
  setStreaming(true);
  setRunStatus("running", "思考中");
  renderRightPanel();

  let failed = false;
  let aborted = false;
  try {
    await streamChat(message, state.activeSessionId, {
      signal: controller.signal,
      onOpen: ({ sessionId }) => {
        if (sessionId && sessionId !== state.activeSessionId) {
          state.activeSessionId = sessionId;
          setActiveSessionId(sessionId);
        }
      },
      onEvent: (event) => {
        handleStreamSideEffects(event);
        transcript.handleEvent(event);
      },
    });
    transcript.finish();
  } catch (error) {
    if (error?.name === "AbortError") {
      aborted = true;
      transcript.finish({ aborted: true });
      setRunStatus("idle", "已停止");
    } else {
      failed = true;
      transcript.ignoreNextUserEcho = false;
      if (transcript.pendingUserEcho) {
        const bubble = transcript.pendingUserEcho.querySelector(".msg-bubble");
        if (bubble) bubble.classList.remove("is-pending");
        transcript.pendingUserEcho = null;
      }
      transcript.finish();
      transcript.addSystemError(error?.message || "请求失败，请稍后重试", "request_error");
      setRunStatus("error", "请求失败");
      toast(error?.message || "请求失败", "danger");
      if (error?.status === 401) return;
    }
  } finally {
    state.abortController = null;
    setStreaming(false);
    if (!failed && !aborted) setRunStatus("idle", "就绪");
    renderRightPanel();
    updateComposer();
    await loadSessions();
    refreshDataOverview({ silent: true });
    if (els.chatInput) els.chatInput.focus();
  }
}

/* ---------------------------------------------------------------------------
   Event bindings
   --------------------------------------------------------------------------- */
function bindUi() {
  document.getElementById("sidebar-toggle-btn")?.addEventListener("click", toggleSidebar);
  document.getElementById("sidebar-close-btn")?.addEventListener("click", closeSidebar);
  els.sidebarBackdrop?.addEventListener("click", closeSidebar);
  els.rightPanelBackdrop?.addEventListener("click", closeRightPanel);
  document
    .getElementById("right-panel-toggle-btn")
    ?.addEventListener("click", () => toggleRightPanel());
  document
    .getElementById("right-panel-close-btn")
    ?.addEventListener("click", () => {
      if (isMobile()) closeRightPanel();
      else toggleRightPanel(false);
    });
  document.getElementById("new-session-btn")?.addEventListener("click", startNewSession);
  document.getElementById("clear-session-btn")?.addEventListener("click", clearCurrentSession);
  document.getElementById("theme-toggle-btn")?.addEventListener("click", toggleTheme);
  document.getElementById("logout-btn")?.addEventListener("click", async () => {
    try {
      await logout();
    } catch {
      /* redirect regardless */
    }
    window.location.href = "/login";
  });
  document.getElementById("capabilities-btn")?.addEventListener("click", () => {
    state.rightPanelTab = "overview";
    renderRightPanel();
    toggleRightPanel(true);
  });
  document.getElementById("refresh-sessions-btn")?.addEventListener("click", () => {
    loadSessions({ showError: true }).then(() => toast("会话列表已刷新", "success", 1600));
  });

  els.navItems.forEach((item) => {
    item.addEventListener("click", () => setView(item.dataset.view));
  });

  els.sessionList?.addEventListener("click", (event) => {
    const item = event.target.closest("[data-session-id]");
    if (!item) return;
    const id = item.dataset.sessionId;
    if (id === state.activeSessionId && state.sessionLoaded) {
      closeSidebar();
      return;
    }
    openSession(id);
  });

  const onSearch = debounce(() => {
    state.sessionSearch = els.sessionSearch?.value || "";
    renderSessionList();
  }, 120);
  els.sessionSearch?.addEventListener("input", onSearch);

  els.rpTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      state.rightPanelTab = tab.dataset.rpTab;
      renderRightPanel();
    });
  });

  els.rightPanelBody?.addEventListener("click", (event) => {
    const previewTarget = event.target.closest("[data-artifact-preview]");
    if (previewTarget) {
      const path = previewTarget.dataset.artifactPreview;
      const file = state.artifacts.find((item) => item.path === path) || { path };
      openPreview(file);
      return;
    }
    const openView = event.target.closest("[data-rp-open-view]");
    if (openView) {
      setView(openView.dataset.rpOpenView);
      if (isMobile()) closeRightPanel();
      return;
    }
    const refreshData = event.target.closest("[data-rp-refresh-data]");
    if (refreshData) {
      state.dataOverview = null;
      state.dataOverviewError = "";
      renderRightPanel();
      refreshDataOverview({ silent: false }).then(() => renderRightPanel());
      return;
    }
    const refreshInfo = event.target.closest("[data-rp-refresh-info]");
    if (refreshInfo) {
      refreshAgentInfo();
    }
  });

  document.addEventListener("click", (event) => {
    const suggestion = event.target.closest("[data-suggestion]");
    if (suggestion) {
      sendMessage(suggestion.dataset.suggestion);
    }
  });

  els.chatInput?.addEventListener("input", () => {
    resizeInput();
    updateComposer();
  });
  els.chatInput?.addEventListener("compositionstart", () => {
    state.isComposing = true;
  });
  els.chatInput?.addEventListener("compositionend", () => {
    state.isComposing = false;
  });
  els.chatInput?.addEventListener("keydown", (event) => {
    if (
      event.key === "Enter" &&
      !event.shiftKey &&
      !event.isComposing &&
      !state.isComposing
    ) {
      event.preventDefault();
      if (state.isStreaming) return;
      sendMessage();
    }
  });
  els.sendBtn?.addEventListener("click", () => sendMessage());
  els.stopBtn?.addEventListener("click", stopGeneration);
}

/* ---------------------------------------------------------------------------
   Transcript & Data view instances
   --------------------------------------------------------------------------- */
const transcript = new Transcript(els.chatThread, els.chatScroll, {
  onStatus: handleTranscriptStatus,
  onPermission: async (toolUseId, approved, alwaysAllow) => {
    await respondPermission(state.activeSessionId, toolUseId, approved, alwaysAllow);
    const message = !approved
      ? "已拒绝本次操作"
      : alwaysAllow
        ? "本会话内将不再询问该工具"
        : "已允许本次操作";
    toast(message, approved ? "success" : "info", 1800);
  },
  onConfirm: async (assistant) => {
    const result = await confirmAnswer(state.activeSessionId, {
      question: assistant?.userText || "",
    });
    refreshDataOverview({ silent: true });
    return result;
  },
  onArtifactsChange: (artifacts) => {
    state.artifacts = artifacts;
    renderRightPanel();
  },
});

const dataView = new DataView(els.dataViewRoot, {
  onOverviewChange: (overview) => {
    state.dataOverview = overview;
    state.dataOverviewError = "";
    if (state.rightPanelTab === "data") renderRightPanel();
    renderHeroIfEmpty();
  },
});

/* ---------------------------------------------------------------------------
   Boot
   --------------------------------------------------------------------------- */
async function boot() {
  initIcons();
  initTheme();
  initLayout();
  bindUi();
  resizeInput();
  updateComposer();

  try {
    const me = await apiGet("/api/auth/me", { redirectOn401: false });
    if (!me?.authenticated) {
      window.location.href = "/login";
      return;
    }
  } catch {
    window.location.href = "/login";
    return;
  }

  const url = new URL(window.location.href);
  const urlSession = url.searchParams.get("session");
  const storedSession = storageGet("dawu.activeSession");
  const initialSession = isValidSessionId(urlSession)
    ? urlSession
    : isValidSessionId(storedSession)
      ? storedSession
      : "";

  if (initialSession) {
    await openSession(initialSession, { fallbackToNew: true });
  } else {
    startNewSession();
  }

  // Load peripheral data without blocking the chat surface.
  loadSessions();
  refreshAgentInfo();
  refreshDataOverview({ silent: true }).then(() => {
    if (state.activeView === "data") dataView.load();
  });
  if (state.activeView === "data") dataView.load();
}

boot();

// Keep some helpers reachable for debugging in the browser console.
window.__dawu = { state, transcript, dataView, copyText };
