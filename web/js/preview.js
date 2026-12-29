/**
 * Online preview modal for generated artifacts (Markdown, CSV, JSON, text, images).
 */

import { downloadUrl, getFilePreview } from "./api.js";
import { disposeCharts, hydrateCharts } from "./charts.js";
import { renderCodeBlock, renderMarkdown } from "./markdown.js";
import { copyText, escapeHtml, formatBytes, icon, toast } from "./ui.js";

let activeCleanup = null;

function closePreview() {
  if (activeCleanup) {
    activeCleanup();
    activeCleanup = null;
  }
}

function formatJsonContent(raw) {
  const text = String(raw || "").trim();
  if (!text) return "";
  try {
    return JSON.stringify(JSON.parse(text), null, 2);
  } catch {
    return text;
  }
}

function renderCsvTable(data) {
  const columns = Array.isArray(data.columns) ? data.columns : [];
  const rows = Array.isArray(data.rows) ? data.rows : [];
  if (!columns.length) {
    return `<div class="preview-empty">CSV 文件没有可展示的表头。</div>`;
  }
  const head = columns.map((col) => `<th>${escapeHtml(col)}</th>`).join("");
  const body = rows
    .map(
      (row) =>
        `<tr>${columns
          .map((_col, index) => {
            const value = Array.isArray(row) ? row[index] : "";
            const text = value === null || value === undefined ? "" : String(value);
            return `<td title="${escapeHtml(text)}">${escapeHtml(text)}</td>`;
          })
          .join("")}</tr>`
    )
    .join("");
  const note = data.truncated
    ? `<div class="preview-note">文件较大，仅预览前 ${rows.length} 行，完整内容请下载查看。</div>`
    : `<div class="preview-note">共 ${rows.length} 行 · ${columns.length} 列</div>`;
  return `
    <div class="preview-table-wrap">
      <table class="preview-table">
        <thead><tr>${head}</tr></thead>
        <tbody>${body || `<tr><td colspan="${columns.length}" class="preview-empty-cell">没有数据行</td></tr>`}</tbody>
      </table>
    </div>
    ${note}
  `;
}

function renderJsonl(data) {
  const lines = Array.isArray(data.lines) ? data.lines : [];
  if (!lines.length) return `<div class="preview-empty">文件为空。</div>`;
  const pretty = lines
    .map((line) => {
      try {
        return JSON.stringify(JSON.parse(line), null, 2);
      } catch {
        return line;
      }
    })
    .join("\n");
  const note = data.truncated
    ? `<div class="preview-note">文件较大，仅预览前 ${lines.length} 行，完整内容请下载查看。</div>`
    : "";
  return `${renderCodeBlock(pretty, "json")}${note}`;
}

function renderPreviewBody(data) {
  const kind = data.kind || "binary";
  if (kind === "markdown") {
    const content = String(data.content || "");
    const html = content.trim()
      ? renderMarkdown(content)
      : `<div class="preview-empty">文件为空。</div>`;
    const note = data.truncated ? `<div class="preview-note">文件较大，仅预览前部分内容。</div>` : "";
    return `<div class="preview-markdown">${html}</div>${note}`;
  }
  if (kind === "csv") {
    return renderCsvTable(data);
  }
  if (kind === "json") {
    const pretty = formatJsonContent(data.content);
    const content = pretty
      ? renderCodeBlock(pretty, "json")
      : `<div class="preview-empty">文件为空。</div>`;
    const note = data.truncated ? `<div class="preview-note">文件较大，仅预览前部分内容。</div>` : "";
    return `${content}${note}`;
  }
  if (kind === "jsonl") {
    return renderJsonl(data);
  }
  if (kind === "image") {
    return `<div class="preview-image-wrap"><img class="preview-image" src="${escapeHtml(
      data.data_url || ""
    )}" alt="${escapeHtml(data.name || "图片预览")}" /></div>`;
  }
  if (kind === "html") {
    const content = String(data.content || "");
    // sandbox without allow-same-origin: scripts may run (charts) but cannot
    // touch the parent workbench's DOM, cookies or storage.
    const frame = `<iframe class="preview-html-frame" sandbox="allow-scripts" title="${escapeHtml(
      data.name || "HTML 预览"
    )}" srcdoc="${escapeHtml(content)}"></iframe>`;
    const note = data.truncated
      ? `<div class="preview-note">文件较大，仅预览前部分内容；完整内容请下载查看。</div>`
      : "";
    return `${frame}${note}`;
  }
  if (kind === "text") {
    const content = String(data.content || "");
    const body = content ? renderCodeBlock(content, data.language || "text") : `<div class="preview-empty">文件为空。</div>`;
    const note = data.truncated ? `<div class="preview-note">文件较大，仅预览前部分内容。</div>` : "";
    return `${body}${note}`;
  }
  return `<div class="preview-binary">${icon("file", 28)}<div>${escapeHtml(
    data.reason || "该文件暂不支持在线预览，请下载查看。"
  )}</div></div>`;
}

function buildModal({ data, html }) {
  const name = data.name || "预览";
  const path = data.path || "";
  const metaParts = [];
  if (data.suffix) metaParts.push(data.suffix.toUpperCase());
  if (typeof data.size === "number") metaParts.push(formatBytes(data.size));
  const meta = metaParts.join(" · ");
  const isTextLike = ["markdown", "json", "text", "jsonl", "html"].includes(data.kind);
  const copyBtn = isTextLike
    ? `<button class="ghost-btn" type="button" data-preview-copy>${icon("copy", 13)}<span>复制内容</span></button>`
    : "";
  return `
    <div class="modal-card preview-card" role="dialog" aria-modal="true" aria-label="${escapeHtml(name)}">
      <div class="preview-head">
        <div class="preview-head-main">
          <span class="preview-head-icon">${icon("file", 16)}</span>
          <div class="preview-head-text">
            <div class="preview-title">${escapeHtml(name)}</div>
            <div class="preview-sub">${escapeHtml(path)}${meta ? ` · ${escapeHtml(meta)}` : ""}</div>
          </div>
        </div>
        <div class="preview-actions">
          ${copyBtn}
          <a class="ghost-btn accent" href="${downloadUrl(path)}" target="_blank" rel="noopener">${icon("download", 13)}<span>下载</span></a>
          <button class="icon-btn sm" type="button" data-preview-close title="关闭预览" aria-label="关闭预览">${icon("x", 15)}</button>
        </div>
      </div>
      <div class="preview-body" data-preview-body>${html}</div>
    </div>
  `;
}

function showModal(content) {
  const root = document.getElementById("modal-root");
  if (!root) return;
  const backdrop = document.createElement("div");
  backdrop.className = "modal-backdrop preview-backdrop";
  backdrop.innerHTML = content;

  const onKey = (event) => {
    if (event.key === "Escape") closePreview();
  };
  const onBackdropClick = (event) => {
    if (event.target === backdrop) closePreview();
  };
  const onModalClick = async (event) => {
    if (event.target.closest("[data-preview-close]")) {
      closePreview();
      return;
    }
    if (event.target.closest("[data-preview-copy]")) {
      const raw = backdrop.dataset.rawContent || "";
      if (!raw) return;
      const ok = await copyText(raw);
      toast(ok ? "内容已复制" : "复制失败", ok ? "success" : "danger", 1800);
      return;
    }
    const copyCode = event.target.closest("[data-copy-code]");
    if (copyCode) {
      const code = copyCode.closest(".code-block")?.querySelector("code");
      if (code) {
        const ok = await copyText(code.textContent || "");
        toast(ok ? "内容已复制" : "复制失败", ok ? "success" : "danger", 1800);
      }
    }
  };

  document.addEventListener("keydown", onKey);
  backdrop.addEventListener("click", onBackdropClick);
  backdrop.addEventListener("click", onModalClick);
  root.innerHTML = "";
  root.appendChild(backdrop);

  activeCleanup = () => {
    document.removeEventListener("keydown", onKey);
    backdrop.removeEventListener("click", onBackdropClick);
    backdrop.removeEventListener("click", onModalClick);
    disposeCharts(backdrop);
    backdrop.remove();
  };
}

function rawTextOf(data) {
  if (data.kind === "markdown" || data.kind === "text" || data.kind === "html") {
    return String(data.content || "");
  }
  if (data.kind === "json") return formatJsonContent(data.content);
  if (data.kind === "jsonl") return (data.lines || []).join("\n");
  return "";
}

/**
 * Open the preview modal for a generated file.
 */
export async function openPreview(file) {
  if (!file?.path) return;
  closePreview();
  const name = file.name || String(file.path).split("/").pop() || "预览";
  showModal(buildModal({
    data: { name, path: file.path },
    html: `<div class="loading-block">正在读取文件预览…</div>`,
  }));

  try {
    const data = await getFilePreview(file.path);
    if (!activeCleanup) return; // user closed while loading
    const normalized = { ...data, name: data.name || name, path: data.path || file.path };
    const html = renderPreviewBody(normalized);
    // Rebuild modal content in place so listeners stay attached.
    const backdrop = document.querySelector(".preview-backdrop");
    if (!backdrop) return;
    backdrop.dataset.rawContent = rawTextOf(normalized);
    backdrop.innerHTML = buildModal({ data: normalized, html });
    const bodyEl = backdrop.querySelector("[data-preview-body]");
    if (bodyEl && normalized.kind === "markdown") hydrateCharts(bodyEl);
  } catch (error) {
    const backdrop = document.querySelector(".preview-backdrop");
    if (!backdrop) return;
    const message = error?.message || "读取文件预览失败";
    backdrop.innerHTML = buildModal({
      data: { name, path: file.path },
      html: `<div class="preview-binary">${icon("alert", 26)}<div>${escapeHtml(message)}</div></div>`,
    });
    toast(message, "danger");
  }
}
