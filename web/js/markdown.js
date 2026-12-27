/**
 * Safe Markdown renderer and rich tool-result formatters.
 *
 * Raw HTML is escaped before any Markdown parsing, and links are restricted to
 * http(s)/mailto. No external CDN or sanitizer dependency is required.
 */

import { escapeHtml, formatJson, icon, truncate } from "./ui.js";

const ALLOWED_LINK = /^(https?:\/\/|mailto:)/i;
const BLOCK_START = /^(?:#{1,6}\s|```|~~~|>\s?|[-*+]\s|\d+\.\s)/;
const TABLE_SEPARATOR = /^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$/;

export function renderCodeBlock(code, language = "", preEscaped = false) {
  const lang = language ? escapeHtml(language) : "code";
  const body = preEscaped ? code : escapeHtml(code);
  return `
    <div class="code-block">
      <div class="code-block-head">
        <span>${lang}</span>
        <button class="code-copy-btn" type="button" data-copy-code>${icon("copy", 12)}<span>复制</span></button>
      </div>
      <pre><code>${body}</code></pre>
    </div>
  `;
}

const ECHARTS_LANGUAGES = new Set(["echarts", "echart", "echarts-json"]);

function renderEChartsBlock(escapedCode, { closed = true, streaming = false } = {}) {
  if (streaming) {
    return `
      <div class="echarts-card is-loading" data-echarts-card data-echarts-state="pending">
        <div class="echarts-head">
          <div class="echarts-heading">
            <span class="echarts-label">${icon("activity", 13)}<span>图表</span></span>
            <span class="echarts-title">正在生成…</span>
          </div>
        </div>
        <div class="echarts-status">正在生成图表配置…</div>
      </div>
    `;
  }
  if (!closed) {
    return `
      <div class="echarts-card is-error" data-echarts-card data-echarts-state="error">
        <div class="echarts-head">
          <div class="echarts-heading">
            <span class="echarts-label">${icon("activity", 13)}<span>图表</span></span>
            <span class="echarts-title">配置不完整</span>
          </div>
        </div>
        <div class="echarts-status is-error">图表配置未闭合，已按代码展示</div>
        ${renderCodeBlock(escapedCode, "echarts", true)}
      </div>
    `;
  }
  return `
    <div class="echarts-card" data-echarts-card>
      <div class="echarts-head">
        <div class="echarts-heading">
          <span class="echarts-label">${icon("activity", 13)}<span>图表</span></span>
          <span class="echarts-title" data-echarts-title></span>
        </div>
        <div class="echarts-actions">
          <button class="echarts-btn" type="button" data-echarts-copy>${icon("copy", 12)}<span>复制配置</span></button>
          <button class="echarts-btn" type="button" data-echarts-toggle aria-expanded="false">${icon("chevron-down", 12)}<span>查看配置</span></button>
        </div>
      </div>
      <div class="echarts-canvas" data-echarts-canvas role="img" aria-label="ECharts 图表"></div>
      <div class="echarts-status" data-echarts-status>正在渲染图表…</div>
      <pre class="echarts-config" data-echarts-config hidden>${escapedCode}</pre>
    </div>
  `;
}

function tokenizeInline(text) {
  const tokens = [];
  let output = text.replace(/`([^`\n]+)`/g, (_match, code) => {
    const index = tokens.length;
    tokens.push(`<code class="inline-code">${code}</code>`);
    return `\u0000${index}\u0000`;
  });

  output = output.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (match, label, url) => {
    if (!ALLOWED_LINK.test(url)) return label;
    return `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`;
  });

  output = output
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/__([^_]+)__/g, "<strong>$1</strong>")
    .replace(/~~([^~]+)~~/g, "<del>$1</del>")
    .replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");

  output = output.replace(/\u0000(\d+)\u0000/g, (_match, index) => tokens[Number(index)] || "");
  return output;
}

function splitTableRow(line) {
  let text = line.trim();
  if (text.startsWith("|")) text = text.slice(1);
  if (text.endsWith("|")) text = text.slice(0, -1);
  return text.split("|").map((cell) => cell.trim());
}

function renderTable(headerLine, separatorLine, bodyLines) {
  const headers = splitTableRow(headerLine);
  const aligns = splitTableRow(separatorLine).map((cell) => {
    if (cell.startsWith(":") && cell.endsWith(":")) return "center";
    if (cell.endsWith(":")) return "right";
    return "left";
  });
  const rows = bodyLines.map(splitTableRow);
  const headHtml = headers
    .map((cell, index) => `<th style="text-align:${aligns[index] || "left"}">${tokenizeInline(cell)}</th>`)
    .join("");
  const bodyHtml = rows
    .map(
      (cells) =>
        `<tr>${headers
          .map(
            (_header, index) =>
              `<td style="text-align:${aligns[index] || "left"}">${tokenizeInline(cells[index] || "")}</td>`
          )
          .join("")}</tr>`
    )
    .join("");
  return `<div class="table-wrap"><table><thead><tr>${headHtml}</tr></thead><tbody>${bodyHtml}</tbody></table></div>`;
}

function isListItem(line) {
  return /^\s*(?:[-*+]|\d+\.)\s+/.test(line);
}

function renderList(lines) {
  const ordered = /^\s*\d+\.\s+/.test(lines[0]);
  const startMatch = lines[0].match(/^\s*(\d+)\./);
  const items = [];
  lines.forEach((line) => {
    if (isListItem(line)) {
      items.push(line.replace(/^\s*(?:[-*+]|\d+\.)\s+/, ""));
    } else if (items.length) {
      items[items.length - 1] += ` ${line.trim()}`;
    }
  });
  const tag = ordered ? "ol" : "ul";
  const start = ordered && startMatch && Number(startMatch[1]) !== 1 ? ` start="${Number(startMatch[1])}"` : "";
  return `<${tag}${start}>${items.map((item) => `<li>${tokenizeInline(item)}</li>`).join("")}</${tag}>`;
}

function renderBlocks(escaped, options = {}) {
  const lines = escaped.split("\n");
  const html = [];
  const streaming = Boolean(options.streaming);
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];

    if (!line.trim()) {
      i += 1;
      continue;
    }

    const fence = line.match(/^(`{3,}|~{3,})\s*([\w.+-]*)\s*$/);
    if (fence) {
      const marker = fence[1][0];
      const language = fence[2] || "";
      const code = [];
      i += 1;
      while (i < lines.length && !new RegExp(`^${marker}{3,}\\s*$`).test(lines[i])) {
        code.push(lines[i]);
        i += 1;
      }
      const closed = i < lines.length;
      if (closed) i += 1;
      if (ECHARTS_LANGUAGES.has(language.toLowerCase())) {
        html.push(renderEChartsBlock(code.join("\n"), { closed, streaming }));
      } else {
        html.push(renderCodeBlock(code.join("\n"), language, true));
      }
      continue;
    }

    const heading = line.match(/^(#{1,6})\s+(.*)$/);
    if (heading) {
      const level = Math.min(4, heading[1].length);
      html.push(`<h${level}>${tokenizeInline(heading[2])}</h${level}>`);
      i += 1;
      continue;
    }

    if (/^\s*(?:-{3,}|\*{3,}|_{3,})\s*$/.test(line)) {
      html.push("<hr />");
      i += 1;
      continue;
    }

    if (/^>\s?/.test(line)) {
      const quoteLines = [];
      while (i < lines.length && /^>\s?/.test(lines[i])) {
        quoteLines.push(lines[i].replace(/^>\s?/, ""));
        i += 1;
      }
      html.push(`<blockquote>${renderBlocks(quoteLines.join("\n"), options)}</blockquote>`);
      continue;
    }

    if (line.includes("|") && i + 1 < lines.length && TABLE_SEPARATOR.test(lines[i + 1])) {
      const headerLine = line;
      const separatorLine = lines[i + 1];
      const bodyLines = [];
      i += 2;
      while (i < lines.length && lines[i].trim() && lines[i].includes("|")) {
        bodyLines.push(lines[i]);
        i += 1;
      }
      html.push(renderTable(headerLine, separatorLine, bodyLines));
      continue;
    }

    if (isListItem(line)) {
      const listLines = [];
      while (i < lines.length) {
        const current = lines[i];
        if (!current.trim()) break;
        if (isListItem(current) || /^\s{2,}\S/.test(current)) {
          listLines.push(current);
          i += 1;
          continue;
        }
        break;
      }
      html.push(renderList(listLines));
      continue;
    }

    const paragraph = [];
    while (i < lines.length && lines[i].trim() && !BLOCK_START.test(lines[i])) {
      paragraph.push(tokenizeInline(lines[i].trim()));
      i += 1;
    }
    if (paragraph.length) {
      html.push(`<p>${paragraph.join("<br />")}</p>`);
    } else {
      i += 1;
    }
  }
  return html.join("\n");
}

export function renderMarkdown(text, options = {}) {
  if (text === null || text === undefined) return "";
  const raw = String(text).replace(/\r\n/g, "\n");
  if (!raw.trim()) return "";
  return `<div class="md">${renderBlocks(escapeHtml(raw), options)}</div>`;
}

export function summarizeToolInput(input) {
  if (!input || typeof input !== "object") return truncate(String(input ?? ""), 90);
  const preferred = [
    "question",
    "query",
    "sql",
    "path",
    "table",
    "source",
    "action",
    "url",
    "command",
    "message",
    "name",
  ];
  for (const key of preferred) {
    const value = input[key];
    if (typeof value === "string" && value.trim()) return truncate(value.trim(), 90);
  }
  try {
    return truncate(JSON.stringify(input), 90);
  } catch {
    return "";
  }
}

export function renderToolInput(input) {
  if (typeof input === "string") return escapeHtml(input);
  try {
    return escapeHtml(JSON.stringify(input, null, 2));
  } catch {
    return escapeHtml(String(input));
  }
}

function renderRowsTable(rows, columns) {
  if (!Array.isArray(rows) || !rows.length) return "";
  const cols =
    Array.isArray(columns) && columns.length
      ? columns.map(String)
      : Object.keys(rows[0] && typeof rows[0] === "object" ? rows[0] : {});
  if (!cols.length) return "";
  const shownRows = rows.slice(0, 50);
  const head = cols.map((col) => `<th>${escapeHtml(col)}</th>`).join("");
  const body = shownRows
    .map(
      (row) =>
        `<tr>${cols
          .map((col) => {
            const value = row && typeof row === "object" ? row[col] : "";
            const text = value === null || value === undefined ? "" : String(value);
            return `<td title="${escapeHtml(text)}">${escapeHtml(truncate(text, 80))}</td>`;
          })
          .join("")}</tr>`
    )
    .join("");
  const extra =
    rows.length > shownRows.length
      ? `<div class="cell-sub" style="padding:6px 10px">仅展示前 ${shownRows.length} 行，共 ${rows.length} 行</div>`
      : "";
  return `<div class="result-table-wrap"><table class="result-table"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>${extra}</div>`;
}

function scalarBadges(obj) {
  const order = [
    "status",
    "source",
    "row_count",
    "rows",
    "elapsed_ms",
    "latency_ms",
    "truncated",
    "format",
    "origin",
    "action",
  ];
  const badges = [];
  const keys = [...new Set([...order.filter((key) => key in obj), ...Object.keys(obj)])];
  for (const key of keys) {
    const value = obj[key];
    if (value === null || value === undefined || typeof value === "object") continue;
    if (typeof value === "string" && value.length > 64) continue;
    let cls = "";
    if (key === "status") {
      const lower = String(value).toLowerCase();
      if (["ok", "success", "passed", "completed", "verified"].includes(lower)) cls = "success";
      else if (["failed", "error", "rejected", "blocked"].includes(lower)) cls = "danger";
      else cls = "warning";
    }
    badges.push(
      `<span class="pill ${cls}">${escapeHtml(key)}: ${escapeHtml(String(value))}</span>`
    );
  }
  if (badges.length > 8) badges.length = 8;
  return badges.length ? `<div class="result-meta-row">${badges.join("")}</div>` : "";
}

function renderStructuredObject(obj) {
  const parts = [scalarBadges(obj)];
  let rendered = false;

  if (typeof obj.sql === "string" && obj.sql.trim()) {
    parts.push(`<div class="step-section"><div class="step-section-label">SQL</div>${renderCodeBlock(obj.sql, "sql")}</div>`);
    rendered = true;
  }

  if (Array.isArray(obj.rows) && obj.rows.length) {
    parts.push(renderRowsTable(obj.rows, obj.columns));
    rendered = true;
  } else if (Array.isArray(obj.columns) && obj.columns.length) {
    parts.push(
      `<div class="result-meta-row">${obj.columns
        .slice(0, 12)
        .map((col) => `<span class="tag">${escapeHtml(String(col))}</span>`)
        .join("")}</div>`
    );
    rendered = true;
  }

  const textFields = ["text", "answer", "summary", "message", "detail", "error"].filter(
    (key) => typeof obj[key] === "string" && obj[key].trim()
  );
  for (const key of textFields) {
    const text = obj[key];
    const isLong = text.length > 1400;
    parts.push(
      `<div class="step-section"><div class="step-section-label">${escapeHtml(key)}</div>
        <div class="${isLong ? "collapsed-content" : ""}">${renderMarkdown(text)}</div>
        ${isLong ? `<button class="expand-btn" type="button" data-expand-result>展开全文</button>` : ""}
      </div>`
    );
    rendered = true;
    if (key === "text" && typeof obj.footnote === "string" && obj.footnote.trim()) {
      parts.push(`<div class="step-section"><div class="step-section-label">口径与来源</div>${renderMarkdown(obj.footnote)}</div>`);
    }
  }

  if (typeof obj.footnote === "string" && obj.footnote.trim() && !textFields.includes("text")) {
    parts.push(`<div class="step-section">${renderMarkdown(obj.footnote)}</div>`);
  }

  if (Array.isArray(obj.attempts) && obj.attempts.length) {
    const attemptsHtml = obj.attempts
      .map(
        (attempt, index) => `<div class="step-section-label">尝试 ${index + 1}</div>${
          attempt && typeof attempt.sql === "string"
            ? renderCodeBlock(attempt.sql, attempt.origin || "sql")
            : `<pre class="result-text">${escapeHtml(formatJson(attempt))}</pre>`
        }${attempt && attempt.error ? `<div class="run-error">${escapeHtml(String(attempt.error))}</div>` : ""}`
      )
      .join("");
    parts.push(`<details class="result-details"><summary>查看执行尝试（${obj.attempts.length}）</summary><div class="result-details-body">${attemptsHtml}</div></details>`);
    rendered = true;
  }

  if (obj.availability && typeof obj.availability === "object") {
    const availability = obj.availability;
    const status = availability.status ? `<span class="pill accent">${escapeHtml(String(availability.status))}</span>` : "";
    const reasons = Array.isArray(availability.warnings)
      ? availability.warnings.map((item) => `<li>${escapeHtml(String(item))}</li>`).join("")
      : "";
    parts.push(
      `<details class="result-details" open><summary>可满足性检查 ${status}</summary><div class="result-details-body">${
        reasons ? `<ul class="evidence-list">${reasons}</ul>` : ""
      }</div></details>`
    );
    rendered = true;
  }

  parts.push(
    `<details class="result-details"><summary>查看原始 JSON</summary><pre class="result-json">${escapeHtml(
      formatJson(obj)
    )}</pre></details>`
  );
  return { html: parts.join(""), rendered };
}

/**
 * Format a tool result (plain text, JSON string or parsed object) into safe HTML.
 */
export function renderToolResult(content) {
  const raw = content === null || content === undefined ? "" : String(content);
  const trimmed = raw.trim();
  if (!trimmed) {
    return `<div class="result-text" style="color:var(--text-faint)">（无输出）</div>`;
  }

  if (
    (trimmed.startsWith("{") && trimmed.endsWith("}")) ||
    (trimmed.startsWith("[") && trimmed.endsWith("]"))
  ) {
    try {
      const parsed = JSON.parse(trimmed);
      if (Array.isArray(parsed)) {
        if (parsed.length && parsed.every((item) => item && typeof item === "object" && !Array.isArray(item))) {
          return `${renderRowsTable(parsed)}<details class="result-details"><summary>查看原始 JSON</summary><pre class="result-json">${escapeHtml(
            formatJson(parsed)
          )}</pre></details>`;
        }
        return `<pre class="result-text">${escapeHtml(formatJson(parsed))}</pre>`;
      }
      if (parsed && typeof parsed === "object") {
        return renderStructuredObject(parsed).html;
      }
    } catch {
      /* fall back to text rendering */
    }
  }

  if (trimmed.length > 1400) {
    return `
      <div class="result-text-block">
        <div class="collapsed-content">${renderMarkdown(raw)}</div>
        <button class="expand-btn" type="button" data-expand-result>展开全文（${raw.length} 字符）</button>
      </div>
    `;
  }
  if (/```|(^|\n)#{1,4}\s|\n\|.+\|\n|^\s*[-*]\s/.test(raw)) {
    return renderMarkdown(raw);
  }
  return `<pre class="result-text">${escapeHtml(raw)}</pre>`;
}

export function renderToolResultForError(content) {
  const html = renderToolResult(content);
  return `<div class="step-result is-error">${html}</div>`;
}
