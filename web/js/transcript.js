/**
 * Event reducer + DOM renderer for live streams and historical replay.
 */

import { downloadUrl } from "./api.js";
import { disposeCharts, hydrateCharts } from "./charts.js";
import {
  renderMarkdown,
  renderToolInput,
  renderToolResult,
  summarizeToolInput,
} from "./markdown.js";
import { copyText, escapeHtml, formatDuration, icon, toast, truncate } from "./ui.js";

function safeJson(value) {
  try {
    return typeof value === "string" ? value : JSON.stringify(value ?? "");
  } catch {
    return "";
  }
}

/** Rough token estimate: CJK glyphs count ~1 token each, other text ~4 chars/token. */
function estimateTokens(text) {
  const str = String(text || "");
  if (!str) return 0;
  let cjk = 0;
  let other = 0;
  for (const ch of str) {
    if (/[\u3000-\u9fff\uf900-\ufaff\uff00-\uffef]/.test(ch)) cjk += 1;
    else other += 1;
  }
  return cjk + Math.ceil(other / 4);
}

function formatTokens(count) {
  const n = Math.max(0, Math.round(Number(count) || 0));
  if (n < 1000) return String(n);
  if (n < 1000000) return `${(n / 1000).toFixed(1)}k`;
  return `${(n / 1000000).toFixed(2)}M`;
}

const SOFT_ERROR_TYPES = new Set([
  "zero_tool_answer",
  "failed_tools_answer",
  "max_output_tokens",
  "tool_call_limit",
]);
const SOFT_ERROR_ACTIONS = new Set(["nudge", "truncate", "continue_prompt"]);

export class Transcript {
  constructor(root, scrollContainer, options = {}) {
    this.root = root;
    this.scroll = scrollContainer;
    this.onStatus = options.onStatus || (() => {});
    this.onPermission = options.onPermission || (async () => {});
    this.onConfirm = options.onConfirm || (async () => {});
    this.onArtifactsChange = options.onArtifactsChange || (() => {});
    this.replaying = false;
    this._resetState();
    this._bindEvents();
    this.scroll.addEventListener("scroll", () => {
      this.stick = this.isNearBottom();
    });
  }

  _resetState() {
    this.keySeq = 0;
    this.turnSeq = 0;
    this.assistant = null;
    this.assistants = new Map();
    this.currentTurn = null;
    this.ignoreNextUserEcho = false;
    this.artifacts = [];
    this.artifactPaths = new Set();
    this.pendingPermissionBlocks = new Map();
    this.stepIndex = new Map();
    this.turnCount = 0;
    this.toolCallCount = 0;
    this.totalTokensEstimate = 0;
    this.currentUserText = "";
  }

  _nextKey(prefix) {
    this.keySeq += 1;
    return `${prefix}-${this.keySeq}`;
  }

  reset() {
    this._resetState();
    disposeCharts(this.root);
    this.root.innerHTML = "";
    this.stick = true;
  }

  isNearBottom() {
    if (!this.scroll) return true;
    return this.scroll.scrollHeight - this.scroll.scrollTop - this.scroll.clientHeight < 150;
  }

  scrollToBottom() {
    if (!this.scroll) return;
    window.requestAnimationFrame(() => {
      this.scroll.scrollTop = this.scroll.scrollHeight;
    });
  }

  _maybeScroll(force = false) {
    if (force || this.stick !== false) {
      this.scrollToBottom();
    }
  }

  _removeHero() {
    const hero = this.root.querySelector(".hero");
    if (hero) hero.remove();
  }

  /* ---------------------------------------------------------------------
     Event handling
     --------------------------------------------------------------------- */
  replay(events) {
    this.replaying = true;
    try {
      events.forEach((event) => this.handleEvent(event));
    } finally {
      this.replaying = false;
    }
    this.finish({ replay: true });
  }

  appendOptimisticUser(content) {
    this._removeHero();
    this.ensureNewAssistantContext();
    this.currentUserText = String(content || "");
    const el = document.createElement("div");
    el.className = "msg user";
    el.innerHTML = `<div class="msg-bubble is-pending">${escapeHtml(content)}</div>`;
    this.root.appendChild(el);
    this.pendingUserEcho = el;
    this.ignoreNextUserEcho = true;
    this._maybeScroll(true);
  }

  ensureNewAssistantContext() {
    // Only the newest answer can be confirmed: the session endpoint promotes
    // the latest successful run, so an older button could settle the wrong one.
    this._dropConfirmButton(this.assistant);
    this.assistant = null;
    this.currentTurn = null;
    this.pendingPermissionBlocks.clear();
  }

  _dropConfirmButton(assistant) {
    if (!assistant || !assistant.el) return;
    assistant.el.querySelector("[data-confirm-answer]")?.remove();
  }

  handleEvent(event) {
    if (!event || !event.type) return;
    switch (event.type) {
      case "user_message":
        this._handleUserMessage(event);
        break;
      case "state_change":
        if (!this.replaying && typeof this.onStatus === "function") {
          this.onStatus(event.new, event.reason);
        }
        break;
      case "turn_start":
        this._handleTurnStart(event);
        break;
      case "turn_end":
        this._handleTurnEnd(event);
        break;
      case "assistant_text":
        this._handleAssistantText(event);
        break;
      case "tool_use":
        this._handleToolUse(event);
        break;
      case "permission_request":
        this._handlePermissionRequest(event);
        break;
      case "tool_result":
        this._handleToolResult(event);
        break;
      case "error":
        this._handleError(event);
        break;
      case "compaction":
        this._addMeta(`上下文已压缩 · ${event.detail || "已优化历史消息"}`, {
          iconName: "layers",
        });
        break;
      case "final_response":
        this._handleFinalResponse(event);
        break;
      case "progress":
        this._addMeta(event.detail || `已执行 ${event.tool_count || 0} 次工具调用`, {
          iconName: "info",
        });
        break;
      case "file_ready":
        this._handleFileReady(event);
        break;
      case "stream_error":
        this._addError("stream_error", event.detail || "流式连接中断");
        break;
      default:
        break;
    }
  }

  _handleUserMessage(event) {
    if (this.ignoreNextUserEcho) {
      this.ignoreNextUserEcho = false;
      if (this.pendingUserEcho) {
        const bubble = this.pendingUserEcho.querySelector(".msg-bubble");
        if (bubble) bubble.classList.remove("is-pending");
        this.pendingUserEcho = null;
      }
      return;
    }
    this._removeHero();
    this.ensureNewAssistantContext();
    this.currentUserText = String(event.content || "");
    const el = document.createElement("div");
    el.className = "msg user";
    el.innerHTML = `<div class="msg-bubble">${escapeHtml(event.content || "")}</div>`;
    this.root.appendChild(el);
    this._maybeScroll(true);
  }

  ensureAssistant() {
    if (this.assistant) return this.assistant;
    const key = this._nextKey("assistant");
    const el = document.createElement("div");
    el.className = "msg assistant";
    el.dataset.assistantKey = key;
    const confirmButton = this.replaying
      ? ""
      : `<button class="answer-action-btn" type="button" data-confirm-answer disabled>${icon(
          "check",
          13
        )}<span>确认正确</span></button>`;
    el.innerHTML = `
      <div class="assistant-avatar" aria-hidden="true">悟</div>
      <div class="assistant-body">
        <div class="assistant-name-row">
          <span class="assistant-name">大悟智能体</span>
          <span class="assistant-meta">思考中…</span>
        </div>
        <div class="thinking-indicator" hidden>
          <span class="thinking-dots"><span></span><span></span><span></span></span>
          <span>正在推理</span>
        </div>
        <div class="assistant-blocks"></div>
        <div class="answer-actions" hidden>
          <span class="answer-stats" data-answer-stats hidden></span>
          ${confirmButton}
          <button class="answer-action-btn" type="button" data-copy-answer>${icon("copy", 13)}<span>复制回答</span></button>
        </div>
      </div>
    `;
    this.root.appendChild(el);
    this.assistant = {
      key,
      el,
      blocksEl: el.querySelector(".assistant-blocks"),
      metaEl: el.querySelector(".assistant-meta"),
      thinkingEl: el.querySelector(".thinking-indicator"),
      actionsEl: el.querySelector(".answer-actions"),
      statsEl: el.querySelector(".answer-stats"),
      blocks: [],
      finalText: "",
      thinking: false,
      running: false,
      finished: false,
      turnDurations: [],
      userText: this.currentUserText || "",
      startedAt: null,
      durationSeconds: null,
    };
    this.assistants.set(key, this.assistant);
    return this.assistant;
  }

  setThinking(visible) {
    const assistant = this.ensureAssistant();
    assistant.thinking = visible;
    assistant.thinkingEl.hidden = !visible;
    this._updateAssistantMeta(assistant);
  }

  _updateAssistantMeta(assistant) {
    if (!assistant) return;
    let label = "已完成";
    if (assistant.thinking) label = "思考中…";
    else if (assistant.running) label = "生成中…";
    else if (assistant.blocks.some((block) => block.type === "step" && block.status === "running")) {
      label = "执行工具中…";
    }
    if (assistant.finalText) label = "已完成";
    assistant.metaEl.textContent = label;
    assistant.actionsEl.hidden = !assistant.finalText && !assistant.blocks.length;
    this._refreshAnswerStats(assistant);
  }

  _estimateAssistantTokens(assistant) {
    const chunks = [];
    if (assistant.userText) chunks.push(assistant.userText);
    for (const block of assistant.blocks) {
      if (block.type === "text") {
        if (block.content) chunks.push(block.content);
      } else if (block.type === "trace") {
        for (const step of block.steps || []) {
          if (step.input !== null && step.input !== undefined) {
            chunks.push(safeJson(step.input));
          }
          if (step.content) chunks.push(String(step.content));
        }
      } else if (block.type === "permission") {
        if (block.toolInput) chunks.push(safeJson(block.toolInput));
      }
    }
    return chunks.reduce((sum, chunk) => sum + estimateTokens(chunk), 0);
  }

  _refreshAnswerStats(assistant) {
    if (!assistant || !assistant.statsEl) return;
    const duration = assistant.durationSeconds;
    const tokens = this._estimateAssistantTokens(assistant);
    const parts = [];
    if (typeof duration === "number" && duration > 0) {
      parts.push(`耗时 ${formatDuration(duration * 1000)}`);
    }
    if (tokens > 0) parts.push(`约 ${formatTokens(tokens)} tokens`);
    const ready = assistant.finished || typeof duration === "number";
    if (!ready || !parts.length) {
      assistant.statsEl.hidden = true;
      assistant.statsEl.textContent = "";
      assistant.actionsEl.classList.remove("has-stats");
      return;
    }
    assistant.statsEl.hidden = false;
    assistant.statsEl.textContent = parts.join(" · ");
    assistant.actionsEl.classList.add("has-stats");
  }

  _finalizeDurations() {
    this.assistants.forEach((assistant) => {
      if (typeof assistant.durationSeconds === "number") return;
      if (!this.replaying && assistant.startedAt !== null) {
        assistant.durationSeconds = (performance.now() - assistant.startedAt) / 1000;
      } else if (assistant.turnDurations.length) {
        assistant.durationSeconds = assistant.turnDurations.reduce((sum, value) => sum + value, 0);
      }
    });
  }

  _addBlock(block, { forceScroll = false } = {}) {
    const assistant = this.ensureAssistant();
    const withKey = { ...block, key: this._nextKey(block.type) };
    assistant.blocks.push(withKey);
    const el = this._renderBlockElement(withKey);
    assistant.blocksEl.appendChild(el);
    hydrateCharts(el);
    this._updateAssistantMeta(assistant);
    this._maybeScroll(forceScroll);
    return withKey;
  }

  _findBlockElement(block) {
    if (!this.assistant) return null;
    return this.assistant.blocksEl.querySelector(`[data-block-key="${block.key}"]`);
  }

  _replaceBlock(block, { forceOpen = null } = {}) {
    if (!this.assistant) return;
    const oldEl = this._findBlockElement(block);
    const newEl = this._renderBlockElement(block, oldEl, forceOpen);
    if (oldEl) {
      disposeCharts(oldEl);
      oldEl.replaceWith(newEl);
    } else {
      this.assistant.blocksEl.appendChild(newEl);
    }
    hydrateCharts(newEl);
    this._updateAssistantMeta(this.assistant);
  }

  _handleTurnStart(event) {
    this.turnSeq += 1;
    this.turnCount = Math.max(this.turnCount, event.turn || this.turnSeq);
    this.assistant = this.assistant || this.ensureAssistant();
    this.assistant.running = !this.replaying;
    if (!this.replaying && this.assistant.startedAt === null) {
      this.assistant.startedAt = performance.now();
    }
    this.currentTurn = {
      turn: event.turn || this.turnSeq,
      textBlock: null,
      traceBlock: null,
      filesBlock: null,
    };
    this.setThinking(true);
    this._maybeScroll();
  }

  _handleTurnEnd(event) {
    if (this.assistant && typeof event.duration === "number") {
      this.assistant.turnDurations.push(event.duration);
    }
    this.setThinking(false);
  }

  _handleAssistantText(event) {
    const assistant = this.ensureAssistant();
    assistant.running = true;
    if (!this.currentTurn) {
      this.turnSeq += 1;
      this.currentTurn = {
        turn: this.turnSeq,
        textBlock: null,
        traceBlock: null,
        filesBlock: null,
      };
    }
    this.setThinking(false);
    const content = String(event.content || "");
    let block = this.currentTurn.textBlock;
    if (!block) {
      block = this._addBlock({
        type: "text",
        content: "",
        streaming: !this.replaying && !event.is_final,
      });
      this.currentTurn.textBlock = block;
    }
    if (event.is_final) {
      block.content = content;
      block.streaming = false;
    } else {
      block.content += content;
      block.streaming = !this.replaying;
    }
    if (this.replaying) {
      // Replay can contain hundreds of chunks; coalesce DOM updates.
      this._queueReplayTextRender(block);
    } else {
      this._renderTextBlock(block);
    }
    this._maybeScroll();
  }

  _queueReplayTextRender(block) {
    this._replayDirtyBlocks = this._replayDirtyBlocks || new Set();
    this._replayDirtyBlocks.add(block);
    if (this._replayRenderScheduled) return;
    this._replayRenderScheduled = true;
    window.requestAnimationFrame(() => {
      this._replayRenderScheduled = false;
      const dirty = this._replayDirtyBlocks || new Set();
      this._replayDirtyBlocks = new Set();
      dirty.forEach((item) => this._renderTextBlock(item));
    });
  }

  _renderTextBlock(block) {
    const el = this._findBlockElement(block);
    if (!el) return;
    const cursor = block.streaming ? '<span class="streaming-cursor"></span>' : "";
    disposeCharts(el);
    el.innerHTML = `${renderMarkdown(block.content, { streaming: block.streaming })}${cursor}`;
    hydrateCharts(el);
  }

  _handleToolUse(event) {
    const assistant = this.ensureAssistant();
    assistant.running = true;
    this.setThinking(false);
    if (!this.currentTurn) {
      this.turnSeq += 1;
      this.currentTurn = { turn: this.turnSeq, textBlock: null, traceBlock: null, filesBlock: null };
    }
    // Post-tool text belongs to a fresh block.
    this.currentTurn.textBlock = null;
    this.toolCallCount += 1;
    const step = {
      id: event.tool_use_id || this._nextKey("step"),
      name: event.tool_name || "tool",
      input: event.tool_input || {},
      content: null,
      isError: false,
      status: "running",
    };
    this.stepIndex.set(step.id, step);
    if (!this.currentTurn.traceBlock) {
      this.currentTurn.traceBlock = this._addBlock({
        type: "trace",
        steps: [step],
        collapsed: false,
      });
      step._traceBlock = this.currentTurn.traceBlock;
    } else {
      this.currentTurn.traceBlock.steps.push(step);
      this._replaceBlock(this.currentTurn.traceBlock);
    }
    this._maybeScroll();
  }

  _findStep(toolUseId) {
    if (toolUseId && this.stepIndex.has(toolUseId)) return this.stepIndex.get(toolUseId);
    return null;
  }

  _updateStep(step) {
    const traceBlock = step._traceBlock || this._findOwningTrace(step);
    if (!traceBlock) return;
    this._replaceBlock(traceBlock);
    this._maybeScroll();
  }

  _findOwningTrace(step) {
    if (!this.assistant) return null;
    for (const block of this.assistant.blocks) {
      if (block.type === "trace" && block.steps.includes(step)) {
        step._traceBlock = block;
        return block;
      }
    }
    return null;
  }

  _handlePermissionRequest(event) {
    this._removeHero();
    const assistant = this.ensureAssistant();
    assistant.running = true;
    this.setThinking(false);
    const block = this._addBlock(
      {
        type: "permission",
        toolName: event.tool_name || "tool",
        toolInput: event.tool_input || {},
        toolUseId: event.tool_use_id || "",
        reason: event.reason || "该操作需要你的确认后才能执行",
        status: this.replaying ? "historical" : "pending",
        error: "",
      },
      { forceScroll: true }
    );
    if (block.toolUseId && !this.replaying) this.pendingPermissionBlocks.set(block.toolUseId, block);
    const step = this._findStep(block.toolUseId);
    if (step) {
      step.waitingPermission = true;
      step.permissionBlock = block;
      this._replaceBlock(step._traceBlock || this._findOwningTrace(step));
    }
    if (!this.replaying && typeof this.onStatus === "function") {
      this.onStatus("permission", "waiting for approval");
    }
  }

  _handleToolResult(event) {
    this.setThinking(false);
    let step = this._findStep(event.tool_use_id);
    if (!step) {
      if (!this.currentTurn) {
        this.turnSeq += 1;
        this.currentTurn = { turn: this.turnSeq, textBlock: null, traceBlock: null, filesBlock: null };
      }
      step = {
        id: event.tool_use_id || this._nextKey("step"),
        name: "工具结果",
        input: null,
        content: "",
        isError: false,
        status: "done",
      };
      this.stepIndex.set(step.id, step);
      if (!this.currentTurn.traceBlock) {
        this.currentTurn.traceBlock = this._addBlock({
          type: "trace",
          steps: [step],
          collapsed: false,
        });
      } else {
        this.currentTurn.traceBlock.steps.push(step);
      }
      step._traceBlock = this.currentTurn.traceBlock;
    }
    step.content = String(event.content ?? "");
    step.isError = Boolean(event.is_error);
    step.status = step.isError ? "error" : "done";
    step.waitingPermission = false;
    const permissionBlock = step.permissionBlock;
    if (
      permissionBlock &&
      (permissionBlock.status === "historical" || permissionBlock.status === "pending")
    ) {
      const denied = /permission denied/i.test(step.content);
      permissionBlock.status = denied ? "denied" : "approved";
      this._replaceBlock(permissionBlock);
    }
    this.currentTurn.textBlock = null;
    this._updateStep(step);
    if (this.assistant) this.assistant.running = !this.replaying;
    this._updateAssistantMeta(this.assistant);
  }

  _handleError(event) {
    const isSoft =
      SOFT_ERROR_ACTIONS.has(event.action) || SOFT_ERROR_TYPES.has(event.error_type);
    if (isSoft) {
      const detail = event.detail ? ` · ${event.detail}` : "";
      const label = this._friendlyErrorType(event.error_type);
      this._addMeta(`${label}${detail}`, { iconName: "alert" });
      return;
    }
    this._addError(event.error_type || "错误", event.detail || event.action || "发生未知错误");
  }

  _friendlyErrorType(type) {
    const map = {
      zero_tool_answer: "系统提示：建议先调用工具",
      failed_tools_answer: "系统提示：上一步工具未成功",
      max_output_tokens: "输出达到长度上限，继续生成",
      tool_call_limit: "单轮工具调用过多，已截断",
      stream_interrupted: "流式连接中断，重试中",
      empty_response: "模型返回空内容，重试中",
    };
    return map[type] || type || "系统提示";
  }

  _addMeta(text, { iconName = "info" } = {}) {
    this._addBlock({
      type: "meta",
      text,
      iconName,
      isError: false,
    });
  }

  _addError(errorType, detail) {
    this.ensureAssistant();
    this.setThinking(false);
    this._addBlock({
      type: "error",
      errorType,
      detail,
    });
  }

  _handleFinalResponse(event) {
    const assistant = this.ensureAssistant();
    const text = String(event.text || "");
    if (text) {
      let block = this.currentTurn && this.currentTurn.textBlock;
      if (!block || (block.content && !block.content.trim().startsWith(text.slice(0, 20)))) {
        block = this._addBlock({ type: "text", content: text, streaming: false });
        if (this.currentTurn) this.currentTurn.textBlock = block;
      } else {
        block.content = text;
      }
      block.streaming = false;
      block.content = text;
      this._renderTextBlock(block);
      assistant.finalText = text;
    } else if (assistant.blocks.length) {
      const texts = assistant.blocks.filter((block) => block.type === "text");
      assistant.finalText = texts.map((block) => block.content).join("\n\n").trim();
    }
    if (!this.replaying && assistant.startedAt !== null && assistant.durationSeconds === null) {
      assistant.durationSeconds = (performance.now() - assistant.startedAt) / 1000;
    }
    assistant.running = false;
    assistant.finished = true;
    const confirmBtn = assistant.el.querySelector("[data-confirm-answer]");
    if (confirmBtn) confirmBtn.disabled = false;
    this.setThinking(false);
    this._collapseTraces();
    this._updateAssistantMeta(assistant);
    if (!this.replaying && typeof this.onStatus === "function") {
      this.onStatus("idle", "complete");
    }
    this._maybeScroll(true);
  }

  _collapseTraces() {
    if (!this.assistant) return;
    this.assistant.blocks.forEach((block) => {
      if (block.type === "trace" && !block.collapsed) {
        block.collapsed = true;
        this._replaceBlock(block, { forceOpen: false });
      }
    });
  }

  _handleFileReady(event) {
    if (!event.path || this.artifactPaths.has(event.path)) return;
    this.artifactPaths.add(event.path);
    const artifact = { path: event.path, name: event.name || event.path.split("/").pop() };
    this.artifacts.push(artifact);
    if (typeof this.onArtifactsChange === "function") {
      this.onArtifactsChange(this.artifacts.slice());
    }
    this._removeHero();
    const assistant = this.ensureAssistant();
    if (!this.currentTurn) {
      this.turnSeq += 1;
      this.currentTurn = { turn: this.turnSeq, textBlock: null, traceBlock: null, filesBlock: null };
    }
    let filesBlock = this.currentTurn.filesBlock;
    if (!filesBlock || filesBlock.type !== "files") {
      filesBlock = this._addBlock({ type: "files", files: [] });
      this.currentTurn.filesBlock = filesBlock;
    }
    filesBlock.files.push(artifact);
    this._replaceBlock(filesBlock);
    if (!assistant.finalText) {
      this._updateAssistantMeta(assistant);
    }
    this._maybeScroll(true);
  }

  finish({ replay = false, aborted = false } = {}) {
    if (replay && this.assistant) {
      this.assistant.blocks.forEach((block) => {
        if (block.type === "permission" && block.status === "pending") {
          block.status = "historical";
          this._replaceBlock(block);
        }
      });
    }
    if (this.assistant) {
      this.assistant.running = false;
      this.assistant.blocks.forEach((block) => {
        if (block.type === "text" && block.streaming) {
          block.streaming = false;
          this._renderTextBlock(block);
        }
      });
      this.setThinking(false);
      if (replay) this._collapseTraces();
      if (aborted) {
        this._addMeta("已停止生成", { iconName: "stop" });
      }
      this._finalizeDurations();
      this.assistants.forEach((assistant) => this._refreshAnswerStats(assistant));
      this._updateAssistantMeta(this.assistant);
    }
    if (!replay && !aborted && typeof this.onStatus === "function") {
      this.onStatus("idle", "done");
    }
  }

  addSystemError(detail, errorType = "stream_error") {
    this._addError(errorType, detail);
  }

  getStats() {
    return {
      turns: this.turnCount,
      toolCalls: this.toolCallCount,
      artifacts: this.artifacts.slice(),
    };
  }

  /* ---------------------------------------------------------------------
     Rendering
     --------------------------------------------------------------------- */
  _renderBlockElement(block, oldEl = null, forceOpen = null) {
    switch (block.type) {
      case "text": {
        const el = document.createElement("div");
        el.className = "assistant-answer";
        el.dataset.blockKey = block.key;
        const cursor = block.streaming ? '<span class="streaming-cursor"></span>' : "";
        el.innerHTML = `${renderMarkdown(block.content, { streaming: block.streaming })}${cursor}`;
        return el;
      }
      case "trace": {
        let open = !block.collapsed;
        if (oldEl && oldEl.tagName === "DETAILS" && forceOpen === null) {
          open = oldEl.open;
        }
        if (forceOpen !== null) open = forceOpen;
        const stepOpen = new Map();
        if (oldEl) {
          oldEl.querySelectorAll(".step[data-step-id]").forEach((node) => {
            stepOpen.set(node.dataset.stepId, node.open);
          });
        }
        const stepsHtml = block.steps
          .map((step) => this._renderStepHtml(step, stepOpen))
          .join("");
        const el = document.createElement("details");
        el.className = "trace-group";
        el.dataset.blockKey = block.key;
        el.open = open;
        el.innerHTML = `
          <summary>
            <span class="trace-chevron">${icon("chevron-right", 14)}</span>
            <span class="trace-title">执行步骤</span>
            <span class="trace-count">${block.steps.length} 步</span>
          </summary>
          <div class="trace-steps">${stepsHtml}</div>
        `;
        return el;
      }
      case "permission":
        return this._renderPermissionElement(block);
      case "files": {
        const el = document.createElement("div");
        el.className = "file-chips";
        el.dataset.blockKey = block.key;
        el.innerHTML = block.files
          .map(
            (file) =>
              `<a class="file-chip" href="${downloadUrl(file.path)}" target="_blank" rel="noopener">${icon(
                "download",
                14
              )}<span>${escapeHtml(file.name)}</span></a>`
          )
          .join("");
        return el;
      }
      case "meta": {
        const el = document.createElement("div");
        el.className = `meta-event${block.isError ? " error" : ""}`;
        el.dataset.blockKey = block.key;
        el.innerHTML = `${icon(block.iconName || "info", 13)}<span>${escapeHtml(block.text || "")}</span>`;
        return el;
      }
      case "error": {
        const el = document.createElement("div");
        el.className = "error-card";
        el.dataset.blockKey = block.key;
        el.innerHTML = `<strong>${escapeHtml(block.errorType || "错误")}</strong><span>${escapeHtml(
          block.detail || ""
        )}</span>`;
        return el;
      }
      default: {
        const el = document.createElement("div");
        return el;
      }
    }
  }

  _renderStepHtml(step, stepOpenMap = new Map()) {
    let open = step.status === "running";
    if (stepOpenMap.has(step.id)) open = stepOpenMap.get(step.id);
    const statusText =
      step.status === "running"
        ? step.waitingPermission
          ? "等待授权"
          : "执行中"
        : step.status === "error"
          ? "失败"
          : "完成";
    const iconName = step.status === "running" ? "wrench" : step.status === "error" ? "alert" : "check";
    const summary = summarizeToolInput(step.input);
    const inputHtml =
      step.input === null || step.input === undefined
        ? ""
        : `<div class="step-section"><div class="step-section-label">参数</div><pre class="step-pre">${renderToolInput(
            step.input
          )}</pre></div>`;
    let resultHtml = "";
    if (step.content !== null && step.content !== undefined) {
      resultHtml = `<div class="step-section"><div class="step-section-label">结果</div><div class="step-result">${renderToolResult(
        step.content
      )}</div></div>`;
    } else if (step.status === "running") {
      resultHtml = `<div class="step-section"><div class="thinking-indicator"><span class="thinking-dots"><span></span><span></span><span></span></span><span>等待工具返回</span></div></div>`;
    }
    return `
      <details class="step is-${step.status}" data-step-id="${escapeHtml(step.id)}" ${open ? "open" : ""}>
        <summary>
          <span class="step-chevron">${icon("chevron-right", 13)}</span>
          <span class="step-icon">${icon(iconName, 13)}</span>
          <span class="step-title">
            <span class="step-name">${escapeHtml(step.name)}</span>
            <span class="step-summary">${escapeHtml(summary)}</span>
          </span>
          <span class="step-status">${statusText}</span>
        </summary>
        <div class="step-body">${inputHtml}${resultHtml}</div>
      </details>
    `;
  }

  _renderPermissionElement(block) {
    const el = document.createElement("div");
    el.className = `permission-card is-${block.status}`;
    el.dataset.blockKey = block.key;
    const submitting = block.status === "submitting";
    let actionsHtml = "";
    if (block.status === "pending" || block.status === "submitting") {
      actionsHtml = `
        <div class="permission-actions">
          <button class="ghost-btn danger" type="button" data-permission-action="deny" data-tool-use-id="${escapeHtml(
            block.toolUseId
          )}" ${submitting ? "disabled" : ""}>拒绝</button>
          <button class="ghost-btn" type="button" data-permission-action="allow" data-tool-use-id="${escapeHtml(
            block.toolUseId
          )}" ${submitting ? "disabled" : ""}>允许一次</button>
          <button class="primary-btn" type="button" data-permission-action="allow_session" data-tool-use-id="${escapeHtml(
            block.toolUseId
          )}" ${submitting ? "disabled" : ""}>${submitting ? "提交中…" : "本会话始终允许"}</button>
        </div>
      `;
    } else if (block.status === "historical") {
      actionsHtml = `<div class="permission-state">${icon("clock", 14)}<span>未决授权（历史记录）</span></div>`;
    } else {
      const label =
        block.status === "approved"
          ? block.alwaysAllow
            ? "已允许执行（本会话不再询问）"
            : "已允许执行"
          : "已拒绝执行";
      const iconName = block.status === "approved" ? "check" : "x";
      actionsHtml = `<div class="permission-state">${icon(iconName, 14)}<span>${label}</span></div>`;
    }
    const errorHtml = block.error
      ? `<div class="form-error" style="margin:8px 0 0">${escapeHtml(block.error)}</div>`
      : "";
    el.innerHTML = `
      <div class="permission-head">
        <span class="permission-icon">${icon("shield", 14)}</span>
        <span class="permission-title">需要确认 · ${escapeHtml(block.toolName)}</span>
      </div>
      <div class="permission-reason">${escapeHtml(block.reason)}</div>
      <pre class="step-pre">${renderToolInput(block.toolInput)}</pre>
      ${errorHtml}
      ${actionsHtml}
    `;
    return el;
  }

  async _respondPermission(toolUseId, approved, alwaysAllow = false) {
    const block =
      this.pendingPermissionBlocks.get(toolUseId) ||
      this.assistant?.blocks.find(
        (item) => item.type === "permission" && item.toolUseId === toolUseId
      );
    if (!block || block.status === "submitting") return;
    block.status = "submitting";
    block.error = "";
    this._replaceBlock(block, { forceScroll: true });
    try {
      await this.onPermission(toolUseId, approved, alwaysAllow);
      block.alwaysAllow = approved && alwaysAllow;
      block.status = approved ? "approved" : "denied";
      this.pendingPermissionBlocks.delete(toolUseId);
      this._replaceBlock(block);
      if (!this.replaying && typeof this.onStatus === "function") {
        this.onStatus("running", "permission answered");
      }
    } catch (error) {
      block.status = "pending";
      block.error = error?.message || "提交授权结果失败，请重试";
      this._replaceBlock(block);
      toast(block.error, "danger");
    }
  }

  async _confirmAssistant(assistant, button) {
    if (!assistant || !button || button.disabled || this.replaying) return;
    if (!assistant.finished) {
      toast("请等本轮回答完成后再确认", "info", 1800);
      return;
    }
    const label = button.querySelector("span");
    button.disabled = true;
    if (label) label.textContent = "沉淀中…";
    try {
      await this.onConfirm(assistant);
      button.classList.add("is-confirmed");
      if (label) label.textContent = "已沉淀";
      toast("已确认为可信解法，后续同类问题会优先复用", "success", 2200);
    } catch (error) {
      button.disabled = false;
      if (label) label.textContent = "确认正确";
      toast(error?.message || "沉淀失败，请稍后重试", "danger", 2600);
    }
  }

  /* ---------------------------------------------------------------------
     Delegated DOM events
     --------------------------------------------------------------------- */
  _bindEvents() {
    this.root.addEventListener("click", async (event) => {
      const copyCode = event.target.closest("[data-copy-code]");
      if (copyCode) {
        const code = copyCode.closest(".code-block")?.querySelector("code");
        if (code) {
          const ok = await copyText(code.textContent || "");
          toast(ok ? "代码已复制" : "复制失败", ok ? "success" : "danger", 1800);
        }
        return;
      }

      const confirmAnswerBtn = event.target.closest("[data-confirm-answer]");
      if (confirmAnswerBtn) {
        const messageEl = confirmAnswerBtn.closest(".msg.assistant");
        const assistant = this.assistants.get(messageEl?.dataset.assistantKey);
        await this._confirmAssistant(assistant, confirmAnswerBtn);
        return;
      }

      const copyAnswer = event.target.closest("[data-copy-answer]");
      if (copyAnswer) {
        const messageEl = copyAnswer.closest(".msg.assistant");
        const assistant = this.assistants.get(messageEl?.dataset.assistantKey);
        if (assistant) {
          const text =
            assistant.finalText ||
            assistant.blocks
              .filter((block) => block.type === "text")
              .map((block) => block.content)
              .join("\n\n");
          const ok = await copyText(text);
          toast(ok ? "回答已复制" : "复制失败", ok ? "success" : "danger", 1800);
        }
        return;
      }

      const expand = event.target.closest("[data-expand-result]");
      if (expand) {
        const wrapper = expand.closest(".step-result, .result-text-block");
        const collapsed = wrapper?.querySelector(".collapsed-content");
        if (collapsed) {
          collapsed.classList.remove("collapsed-content");
          expand.remove();
        }
        return;
      }

      const permissionBtn = event.target.closest("[data-permission-action]");
      if (permissionBtn) {
        const toolUseId = permissionBtn.dataset.toolUseId;
        const action = permissionBtn.dataset.permissionAction;
        const approved = action === "allow" || action === "allow_session";
        await this._respondPermission(toolUseId, approved, action === "allow_session");
      }
    });
  }

  getAnswerText(assistant) {
    return assistant ? truncate(assistant.finalText || "", 200) : "";
  }
}
