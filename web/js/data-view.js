/**
 * Data assets view: sources, tables, relationships, metrics, ledger, gaps, docs.
 */

import {
  getDataOverview,
  getRelationships,
  getSourceTables,
  getTableDetail,
  updateRelationship,
} from "./api.js";
import {
  escapeHtml,
  formatBytes,
  formatNumber,
  formatRelativeTime,
  icon,
  toast,
  truncate,
} from "./ui.js";

const TABS = [
  { id: "sources", label: "数据源", icon: "database" },
  { id: "relationships", label: "关系确认", icon: "link" },
  { id: "metrics", label: "指标语义", icon: "sparkles" },
  { id: "runs", label: "查询台账", icon: "activity" },
  { id: "gaps", label: "数据缺口", icon: "alert" },
  { id: "knowledge", label: "知识文档", icon: "book" },
];

function renderEvidence(evidence) {
  if (!Array.isArray(evidence) || !evidence.length) return "";
  const items = evidence
    .map((item) => {
      if (typeof item === "string") return `<li>${escapeHtml(item)}</li>`;
      if (item && typeof item === "object") {
        const text = Object.entries(item)
          .map(([key, value]) => `${key}: ${typeof value === "object" ? JSON.stringify(value) : value}`)
          .join(" · ");
        return `<li>${escapeHtml(text)}</li>`;
      }
      return "";
    })
    .filter(Boolean)
    .join("");
  return items ? `<ul class="evidence-list">${items}</ul>` : "";
}

function statusPill(status) {
  const value = String(status || "").toLowerCase();
  let cls = "";
  if (["confirmed", "ok", "verified", "success", "passed"].includes(value)) cls = "success";
  else if (["candidate", "pending", "open", "warning"].includes(value)) cls = "warning";
  else if (["rejected", "failed", "error", "blocked"].includes(value)) cls = "danger";
  return `<span class="pill ${cls}">${escapeHtml(status || "未知")}</span>`;
}

function relColumns(columns) {
  if (!Array.isArray(columns)) return "";
  return columns.map((col) => escapeHtml(String(col))).join(", ");
}

export class DataView {
  constructor(root, options = {}) {
    this.root = root;
    this.onOverviewChange = options.onOverviewChange || (() => {});
    this.overview = null;
    this.loading = false;
    this.error = "";
    this.activeTab = "sources";
    this.selectedSource = "";
    this.selectedTableKey = "";
    this.tableDetail = null;
    this.tablesCache = new Map();
    this.loadingTables = "";
    this.loadingDetail = false;
    this.tableError = "";
    this.relFilter = "candidate";
    this.relCache = new Map();
    this.loadingRelationships = false;
    this.relError = "";
    this.updatingRel = new Set();
    this._bindEvents();
  }

  async load({ silent = false } = {}) {
    if (this.loading) return;
    this.loading = true;
    this.error = "";
    if (!silent || !this.overview) this.render();
    try {
      const overview = await getDataOverview();
      this.overview = overview;
      this._ensureDefaults();
      this.loading = false;
      this.render();
      this.onOverviewChange(overview);
      if (this.selectedSource && !this.tablesCache.has(this.selectedSource)) {
        this._loadTables(this.selectedSource);
      }
    } catch (error) {
      this.loading = false;
      this.error = error?.message || "加载数据资产失败";
      this.render();
    }
  }

  refresh() {
    return this.load({ silent: false });
  }

  _ensureDefaults() {
    const sources = this.overview?.sources || [];
    if (!this.selectedSource || !sources.some((item) => item.name === this.selectedSource)) {
      this.selectedSource = sources.length ? sources[0].name : "";
      this.selectedTableKey = "";
      this.tableDetail = null;
    }
    const pending = this.overview?.pending_relationships || [];
    this.relCache.set("candidate", pending);
  }

  async _loadTables(source) {
    if (!source || this.loadingTables === source) return;
    this.loadingTables = source;
    this.tableError = "";
    this.render();
    try {
      const response = await getSourceTables(source);
      this.tablesCache.set(source, response.tables || []);
    } catch (error) {
      this.tableError = error?.message || "加载表清单失败";
    } finally {
      this.loadingTables = "";
      this.render();
    }
  }

  async _loadTableDetail(source, schema, table) {
    const key = `${source}::${schema}::${table}`;
    this.selectedTableKey = key;
    this.loadingDetail = true;
    this.tableDetail = null;
    this.tableError = "";
    this.render();
    try {
      const detail = await getTableDetail({ source, schema, table });
      if (this.selectedTableKey === key) this.tableDetail = detail;
    } catch (error) {
      if (this.selectedTableKey === key) this.tableError = error?.message || "加载列信息失败";
    } finally {
      if (this.selectedTableKey === key) {
        this.loadingDetail = false;
        this.render();
      }
    }
  }

  async _loadRelationships(status) {
    if (this.loadingRelationships) return;
    this.loadingRelationships = true;
    this.relError = "";
    this.render();
    try {
      const response = await getRelationships(status);
      this.relCache.set(status, response.relationships || []);
    } catch (error) {
      this.relError = error?.message || "加载关系列表失败";
    } finally {
      this.loadingRelationships = false;
      this.render();
    }
  }

  async _updateRelationship(relId, status) {
    if (this.updatingRel.has(relId)) return;
    this.updatingRel.add(relId);
    this.render();
    try {
      await updateRelationship(relId, status);
      toast(status === "confirmed" ? "关系已确认" : "关系已拒绝", "success");
      this.relCache.clear();
      this.activeTab = "relationships";
      this.updatingRel.delete(relId);
      await this.load();
      await this._loadRelationships(this.relFilter);
    } catch (error) {
      this.updatingRel.delete(relId);
      toast(error?.message || "更新关系失败", "danger");
      this.render();
    }
  }

  /* ---------------------------------------------------------------------
     Render
     --------------------------------------------------------------------- */
  render() {
    if (!this.overview && this.loading) {
      this.root.innerHTML = `
        <div class="data-header">
          <div>
            <h2>数据资产</h2>
            <p>正在读取数据目录与语义层…</p>
          </div>
        </div>
        <div class="loading-block">${icon("refresh", 18)}<div style="margin-top:8px">加载中…</div></div>
      `;
      return;
    }
    if (!this.overview && this.error) {
      this.root.innerHTML = `
        <div class="data-header"><div><h2>数据资产</h2><p>数据目录暂时不可用</p></div></div>
        <div class="empty-block">
          <strong>加载失败</strong>
          <div>${escapeHtml(this.error)}</div>
          <div style="margin-top:12px"><button class="ghost-btn accent" type="button" data-data-retry>${icon("refresh", 13)}重试</button></div>
        </div>
      `;
      return;
    }

    const overview = this.overview;
    const stats = overview.stats || {};
    const relCounts = overview.relationship_counts || {};
    const tabCounts = {
      sources: stats.sources ?? 0,
      relationships: relCounts.candidate ?? stats.pending_relationships ?? 0,
      metrics: stats.metrics ?? 0,
      runs: stats.query_runs ?? 0,
      gaps: stats.data_gaps ?? 0,
      knowledge: stats.knowledge_docs ?? 0,
    };
    const statCards = [
      { label: "数据源", value: stats.sources, icon: "database", accent: true },
      { label: "数据表", value: stats.tables, icon: "table" },
      { label: "语义指标", value: stats.metrics, icon: "sparkles" },
      { label: "待确认关系", value: stats.pending_relationships, icon: "link" },
      { label: "查询记录", value: stats.query_runs, icon: "activity" },
      { label: "知识文档", value: stats.knowledge_docs, icon: "book" },
    ];
    const tabsHtml = TABS.map(
      (tab) => `
        <button class="data-tab ${this.activeTab === tab.id ? "active" : ""}" type="button" data-data-tab="${tab.id}">
          ${icon(tab.icon, 14)}
          <span>${tab.label}</span>
          <span class="data-tab-badge">${formatNumber(tabCounts[tab.id] ?? 0)}</span>
        </button>
      `
    ).join("");
    const statsHtml = statCards
      .map(
        (card) => `
          <div class="stat-card ${card.accent ? "accent" : ""}">
            <span class="stat-icon">${icon(card.icon, 16)}</span>
            <div class="stat-value">${formatNumber(card.value ?? 0)}</div>
            <div class="stat-label">${card.label}</div>
          </div>
        `
      )
      .join("");

    this.root.innerHTML = `
      <div class="data-header">
        <div>
          <h2>数据资产</h2>
          <p>统一查看数据源结构、语义指标、关系确认与查询治理记录，掌握 Agent 的数据上下文。</p>
        </div>
        <div class="data-header-actions">
          <button class="ghost-btn" type="button" data-data-refresh ${this.loading ? "disabled" : ""}>
            ${icon("refresh", 13)}<span>${this.loading ? "刷新中…" : "刷新"}</span>
          </button>
        </div>
      </div>
      <div class="stats-grid">${statsHtml}</div>
      <div class="data-tabs" role="tablist">${tabsHtml}</div>
      <div class="data-panel">${this._renderPanel()}</div>
    `;
    if (this.activeTab === "sources") this._hydrateTableFilter();
  }

  _renderPanel() {
    switch (this.activeTab) {
      case "sources":
        return this._renderSources();
      case "relationships":
        return this._renderRelationships();
      case "metrics":
        return this._renderMetrics();
      case "runs":
        return this._renderRuns();
      case "gaps":
        return this._renderGaps();
      case "knowledge":
        return this._renderKnowledge();
      default:
        return "";
    }
  }

  _renderSources() {
    const sources = this.overview?.sources || [];
    if (!sources.length) {
      return this._empty(
        "尚未配置数据源",
        "在 config/development.yaml 的 data.sources 中添加数据源，或在会话中让 Agent 接入数据库。"
      );
    }
    const cards = sources
      .map(
        (source) => `
          <button class="source-card ${source.name === this.selectedSource ? "active" : ""}" type="button" data-source-select="${escapeHtml(
            source.name
          )}">
            <div class="source-card-head">
              <span class="source-name">${icon("database", 15)}<span class="source-name-text">${escapeHtml(
                source.name
              )}</span></span>
              ${source.surveyed_at ? '<span class="pill success">已调研</span>' : '<span class="pill">未调研</span>'}
            </div>
            ${source.description ? `<div class="source-desc">${escapeHtml(source.description)}</div>` : ""}
            <div class="source-meta">
              ${source.dialect ? `<span class="tag blue">${escapeHtml(source.dialect)}</span>` : ""}
              <span class="tag">${formatNumber(source.table_count || 0)} 张表</span>
              <span class="tag">${source.read_only ? "只读" : "可写"}</span>
              ${source.configured ? "" : '<span class="tag">仅目录</span>'}
            </div>
          </button>
        `
      )
      .join("");

    const tables = this.tablesCache.get(this.selectedSource);
    let detailHtml = "";
    if (!this.selectedSource) {
      detailHtml = this._empty("请选择数据源", "从左侧选择一个数据源查看其中的表结构。");
    } else if (this.tableError && !tables) {
      detailHtml = this._empty("加载失败", this.tableError);
    } else if (!tables && this.loadingTables === this.selectedSource) {
      detailHtml = `<div class="loading-block">正在读取表清单…</div>`;
    } else if (!tables && !this.tablesCache.has(this.selectedSource)) {
      detailHtml = `<div class="loading-block">正在读取表清单…</div>`;
    } else {
      const rows = tables || [];
      const tableRows = rows
        .map((table) => {
          const schema = table.schema_name || "";
          const key = `${this.selectedSource}::${schema}::${table.table_name}`;
          const selected = key === this.selectedTableKey;
          return `
            <tr class="${selected ? "selected" : ""} clickable" data-table-select="${escapeHtml(
              table.table_name
            )}" data-table-schema="${escapeHtml(schema)}" data-search="${escapeHtml(
              `${table.table_name} ${table.comment || ""}`.toLowerCase()
            )}">
              <td>
                <div class="cell-main">${escapeHtml(table.table_name)}</div>
                ${schema ? `<div class="cell-sub">${escapeHtml(schema)}</div>` : ""}
              </td>
              <td>${table.comment ? escapeHtml(table.comment) : '<span class="cell-sub">—</span>'}</td>
              <td>${table.row_estimate !== null && table.row_estimate !== undefined ? formatNumber(table.row_estimate) : "—"}</td>
              <td><span class="pill">${escapeHtml(table.kind || "table")}</span></td>
            </tr>
          `;
        })
        .join("");
      let columnsHtml = "";
      if (this.selectedTableKey) {
        if (this.loadingDetail) {
          columnsHtml = `<div class="columns-panel"><div class="loading-block">正在读取列信息…</div></div>`;
        } else if (this.tableDetail) {
          const columns = this.tableDetail.columns || [];
          const columnItems = columns
            .map(
              (column) => `
                <div class="column-item">
                  <div class="column-name">
                    <span>${escapeHtml(column.name)}</span>
                    <span class="column-type">${escapeHtml(column.type || "")}</span>
                    ${column.primary_key ? '<span class="tag blue">PK</span>' : ""}
                    ${column.pii ? '<span class="tag" style="color:var(--warning)">PII</span>' : ""}
                    ${column.foreign_key ? `<span class="tag">FK</span>` : ""}
                  </div>
                  ${column.comment ? `<div class="column-comment">${escapeHtml(column.comment)}</div>` : ""}
                </div>
              `
            )
            .join("");
          columnsHtml = `
            <div class="columns-panel">
              <div class="columns-head">
                <span>${escapeHtml(this.tableDetail.table)} · ${columns.length} 列</span>
                <button class="icon-btn xs" type="button" data-table-close title="关闭">${icon("x", 13)}</button>
              </div>
              <div class="column-list">${columnItems || '<div class="loading-block">暂无列信息</div>'}</div>
            </div>
          `;
        } else if (this.tableError) {
          columnsHtml = `<div class="columns-panel"><div class="loading-block">${escapeHtml(this.tableError)}</div></div>`;
        }
      }
      detailHtml = `
        <div class="source-detail">
          <div class="detail-head">
            <div>
              <div class="detail-title">${escapeHtml(this.selectedSource)}</div>
              <div class="detail-sub">${rows.length} 张已归档数据表</div>
            </div>
          </div>
          ${
            rows.length
              ? `<div class="detail-toolbar">
                  <div class="mini-search">
                    ${icon("search", 14)}
                    <input id="table-filter" type="search" placeholder="筛选表名或注释" autocomplete="off" />
                  </div>
                </div>
                <div class="table-scroll">
                  <table class="data-table">
                    <thead><tr><th>表名</th><th>注释</th><th>预估行数</th><th>类型</th></tr></thead>
                    <tbody id="table-rows">${tableRows}</tbody>
                  </table>
                </div>`
              : this._empty("暂无表结构", "该数据源尚未完成调研。在会话中调用调研工具或运行 CLI catalog survey。")
          }
          ${columnsHtml}
        </div>
      `;
    }
    return `<div class="source-layout"><div class="source-grid">${cards}</div>${detailHtml}</div>`;
  }

  _renderRelationships() {
    const filters = [
      { value: "candidate", label: "待确认" },
      { value: "confirmed", label: "已确认" },
      { value: "rejected", label: "已拒绝" },
      { value: "", label: "全部" },
    ];
    const toolbar = `
      <div class="rel-toolbar">
        ${filters
          .map(
            (filter) =>
              `<button class="filter-chip ${this.relFilter === filter.value ? "active" : ""}" type="button" data-rel-filter="${escapeHtml(
                filter.value
              )}">${filter.label}</button>`
          )
          .join("")}
        <button class="icon-btn xs" type="button" data-rel-refresh title="刷新关系">${icon("refresh", 13)}</button>
      </div>
    `;
    if (this.loadingRelationships && !this.relCache.has(this.relFilter)) {
      return `${toolbar}<div class="loading-block">正在读取表关系…</div>`;
    }
    if (this.relError) {
      return `${toolbar}${this._empty("加载关系失败", this.relError)}`;
    }
    const relationships = this.relCache.get(this.relFilter) || [];
    if (!relationships.length) {
      return `${toolbar}${this._empty(
        this.relFilter === "candidate" ? "没有待确认的表关系" : "暂无关系记录",
        "自动调研会推断候选关系，确认后才会用于自动 JOIN。"
      )}`;
    }
    const cards = relationships
      .map((rel) => {
        const pct = Math.round(Math.max(0, Math.min(1, Number(rel.confidence) || 0)) * 100);
        const updating = this.updatingRel.has(rel.id);
        const actions =
          rel.status === "candidate"
            ? `<div class="rel-actions">
                <button class="ghost-btn success" type="button" data-rel-action="confirmed" data-rel-id="${rel.id}" ${
                  updating ? "disabled" : ""
                }>${icon("check", 13)}确认</button>
                <button class="ghost-btn danger" type="button" data-rel-action="rejected" data-rel-id="${rel.id}" ${
                  updating ? "disabled" : ""
                }>${icon("x", 13)}拒绝</button>
              </div>`
            : "";
        return `
          <div class="rel-card">
            <div class="rel-path">
              <span class="rel-table">${escapeHtml(rel.source_name || "")}<em>.</em>${escapeHtml(
                [rel.src_schema, rel.src_table].filter(Boolean).join(".")
              )}<em>(${escapeHtml(relColumns(rel.src_columns))})</em></span>
              <span class="rel-arrow">${icon("arrow-right", 14)}</span>
              <span class="rel-table">${escapeHtml(rel.source_name || "")}<em>.</em>${escapeHtml(
                [rel.dst_schema, rel.dst_table].filter(Boolean).join(".")
              )}<em>(${escapeHtml(relColumns(rel.dst_columns))})</em></span>
            </div>
            <div class="rel-meta">
              ${statusPill(rel.status)}
              <span class="pill">${escapeHtml(rel.rel_type || "n:1")}</span>
              <span class="confidence">置信度 ${pct}%<span class="confidence-bar"><span style="width:${pct}%"></span></span></span>
              ${rel.confirmed_by ? `<span>确认人 ${escapeHtml(rel.confirmed_by)}</span>` : ""}
            </div>
            ${renderEvidence(rel.evidence)}
            ${actions}
          </div>
        `;
      })
      .join("");
    return `${toolbar}<div class="rel-list">${cards}</div>`;
  }

  _renderMetrics() {
    const metrics = this.overview?.metrics || [];
    if (!metrics.length) {
      return this._empty("语义层暂无指标", "在 data_catalog/semantic/metrics/ 下定义指标 YAML，或在会话中沉淀已验证查询。");
    }
    const cards = metrics
      .map((metric) => {
        const aliases = Array.isArray(metric.aliases) ? metric.aliases : [];
        const filters = Array.isArray(metric.filters) ? metric.filters : [];
        const dimensions = Array.isArray(metric.dimensions) ? metric.dimensions : [];
        return `
          <div class="metric-card">
            <div class="metric-head">
              <div>
                <div class="metric-name">${escapeHtml(metric.display_name || metric.name)}</div>
                <div class="metric-id">${escapeHtml(metric.name)}</div>
              </div>
              ${metric.source ? `<span class="pill accent">${escapeHtml(metric.source)}</span>` : ""}
            </div>
            <pre class="metric-expr">${escapeHtml(metric.expression || "")}</pre>
            ${aliases.length ? `<div class="tag-list">${aliases.map((alias) => `<span class="tag">${escapeHtml(alias)}</span>`).join("")}</div>` : ""}
            ${filters.length ? `<div class="tag-list">${filters.map((item) => `<span class="tag blue">${escapeHtml(item)}</span>`).join("")}</div>` : ""}
            ${dimensions.length ? `<div class="tag-list">${dimensions.map((item) => `<span class="tag">${escapeHtml(item)}</span>`).join("")}</div>` : ""}
            <div class="metric-foot">
              ${metric.grain ? `<span>粒度 ${escapeHtml(metric.grain)}</span>` : ""}
              ${metric.owner ? `<span>负责人 ${escapeHtml(metric.owner)}</span>` : ""}
              ${metric.version ? `<span>v${escapeHtml(String(metric.version))}</span>` : ""}
            </div>
          </div>
        `;
      })
      .join("");
    return `<div class="metric-grid">${cards}</div>`;
  }

  _renderRuns() {
    const runs = this.overview?.recent_runs || [];
    if (!runs.length) {
      return this._empty("暂无查询记录", "Agent 通过只读执行器运行的 SQL 会记录在查询台账中。");
    }
    const cards = runs
      .map(
        (run) => `
          <div class="run-card">
            <div class="run-head">
              <div class="run-meta">
                ${statusPill(run.status)}
                ${run.source_name ? `<span class="tag blue">${escapeHtml(run.source_name)}</span>` : ""}
                <span>${formatNumber(run.rows || 0)} 行</span>
                <span>${formatNumber(run.latency_ms || 0)} ms</span>
                <span>${formatRelativeTime(run.created_at)}</span>
              </div>
              <span class="cell-sub">#${escapeHtml(String(run.id ?? ""))}</span>
            </div>
            ${run.sql ? `<pre class="run-sql">${escapeHtml(run.sql)}</pre>` : ""}
            ${run.error ? `<div class="run-error">${escapeHtml(run.error)}</div>` : ""}
          </div>
        `
      )
      .join("");
    return `<div class="run-list">${cards}</div>`;
  }

  _renderGaps() {
    const gaps = this.overview?.data_gaps || [];
    if (!gaps.length) {
      return this._empty("暂无数据缺口", "无法回答的问题会记录在这里，便于补充数据源或语义口径。");
    }
    const cards = gaps
      .map(
        (gap) => `
          <div class="gap-card">
            <div class="gap-head">
              <div class="gap-meta">
                ${statusPill(gap.status)}
                ${gap.source_name ? `<span class="tag blue">${escapeHtml(gap.source_name)}</span>` : ""}
                <span>${formatRelativeTime(gap.created_at)}</span>
              </div>
              <span class="cell-sub">#${escapeHtml(String(gap.id ?? ""))}</span>
            </div>
            <div class="gap-text"><strong>需求：</strong>${escapeHtml(gap.request || "")}${
              gap.missing ? `<br /><strong>缺失：</strong>${escapeHtml(gap.missing)}` : ""
            }${gap.action ? `<br /><strong>建议：</strong>${escapeHtml(gap.action)}` : ""}</div>
          </div>
        `
      )
      .join("");
    return `<div class="gap-list">${cards}</div>`;
  }

  _renderKnowledge() {
    const docs = this.overview?.knowledge_docs || [];
    if (!docs.length) {
      return this._empty("暂无知识文档", "在 knowledge/<source>/ 下放置 Markdown 或文本资料，Agent 会在取数时检索这些文档。");
    }
    const groups = new Map();
    docs.forEach((doc) => {
      const key = doc.source || "shared";
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(doc);
    });
    const groupHtml = Array.from(groups.entries())
      .map(
        ([source, items]) => `
          <div class="doc-card">
            <div class="doc-head">
              <div class="doc-meta"><span class="tag blue">${escapeHtml(source)}</span><span>${items.length} 个文档</span></div>
            </div>
            <div class="doc-list" style="margin-top:10px">
              ${items
                .map(
                  (doc) => `
                    <div class="doc-item">
                      <div class="doc-head">
                        <strong style="font-size:12.5px">${escapeHtml(doc.name)}</strong>
                        <span class="cell-sub">${escapeHtml(doc.path)} · ${formatBytes(doc.size_bytes)} · ${formatRelativeTime(doc.updated_at)}</span>
                      </div>
                    </div>
                  `
                )
                .join("")}
            </div>
          </div>
        `
      )
      .join("");
    return `<div class="doc-list">${groupHtml}</div>`;
  }

  _empty(title, description) {
    return `<div class="empty-block"><strong>${escapeHtml(title)}</strong><div>${escapeHtml(description || "")}</div></div>`;
  }

  _hydrateTableFilter() {
    const input = this.root.querySelector("#table-filter");
    if (!input) return;
    input.addEventListener("input", () => {
      const term = input.value.trim().toLowerCase();
      this.root.querySelectorAll("#table-rows tr").forEach((row) => {
        const haystack = row.dataset.search || "";
        row.hidden = Boolean(term) && !haystack.includes(term);
      });
    });
  }

  _bindEvents() {
    this.root.addEventListener("click", (event) => {
      const retry = event.target.closest("[data-data-retry]");
      if (retry) {
        this.load();
        return;
      }
      const refresh = event.target.closest("[data-data-refresh]");
      if (refresh) {
        this.refresh();
        return;
      }
      const tab = event.target.closest("[data-data-tab]");
      if (tab) {
        this.activeTab = tab.dataset.dataTab;
        this.render();
        if (this.activeTab === "relationships" && !this.relCache.has(this.relFilter)) {
          this._loadRelationships(this.relFilter);
        }
        return;
      }
      const sourceBtn = event.target.closest("[data-source-select]");
      if (sourceBtn) {
        const source = sourceBtn.dataset.sourceSelect;
        this.selectedSource = source;
        this.selectedTableKey = "";
        this.tableDetail = null;
        this.tableError = "";
        this.render();
        if (!this.tablesCache.has(source)) this._loadTables(source);
        return;
      }
      const closeTable = event.target.closest("[data-table-close]");
      if (closeTable) {
        this.selectedTableKey = "";
        this.tableDetail = null;
        this.render();
        return;
      }
      const tableRow = event.target.closest("[data-table-select]");
      if (tableRow) {
        const table = tableRow.dataset.tableSelect;
        const schema = tableRow.dataset.tableSchema || "";
        this._loadTableDetail(this.selectedSource, schema, table);
        return;
      }
      const relFilter = event.target.closest("[data-rel-filter]");
      if (relFilter) {
        this.relFilter = relFilter.dataset.relFilter;
        this.render();
        if (!this.relCache.has(this.relFilter)) this._loadRelationships(this.relFilter);
        return;
      }
      const relRefresh = event.target.closest("[data-rel-refresh]");
      if (relRefresh) {
        this.relCache.delete(this.relFilter);
        this._loadRelationships(this.relFilter);
        return;
      }
      const relAction = event.target.closest("[data-rel-action]");
      if (relAction) {
        const relId = Number(relAction.dataset.relId);
        const status = relAction.dataset.relAction;
        this._updateRelationship(relId, status);
      }
    });
  }
}
