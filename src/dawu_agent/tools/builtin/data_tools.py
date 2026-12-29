"""Data analysis tools for pandas/SQL operations."""

from __future__ import annotations

import ast
import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dawu_agent.tools.base import ConcurrencyMode, Tool, ToolCategory, ToolResult
from dawu_agent.tools.builtin.file_tools import _resolve_output_path

# AST whitelist for data_query's pandas expressions: method chains, indexing,
# arithmetic and comparisons over df/pd only — no imports, comprehensions,
# lambdas or private attributes.
_ALLOWED_EXPR_NODES = (
    ast.Expression,
    ast.Attribute,
    ast.Call,
    ast.Constant,
    ast.Name,
    ast.Subscript,
    ast.keyword,
    ast.Load,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UnaryOp,
    ast.USub,
    ast.UAdd,
    ast.Not,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.Compare,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Tuple,
    ast.List,
    ast.Slice,
)
_ALLOWED_NAMES = frozenset({"df", "pd"})


def _safe_eval(expression: str, namespace: dict[str, Any]) -> Any:
    """Evaluate a df/pd expression after validating every AST node (no raw eval)."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"invalid pandas expression: {e}") from e
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_EXPR_NODES):
            raise ValueError(f"disallowed syntax in pandas expression: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id not in _ALLOWED_NAMES:
            raise ValueError(f"unknown name in pandas expression: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError(f"access to private attributes is not allowed: {node.attr}")
    code = compile(tree, "<pandas-expr>", "eval")
    return eval(code, {"__builtins__": {}}, namespace)  # noqa: S307 - AST-validated above


class DataQueryTool(Tool):
    """Query and transform data using pandas or SQL."""

    @property
    def name(self) -> str:
        return "data_query"

    @property
    def description(self) -> str:
        return (
            "Execute data transformations on local files using pandas expressions. "
            "Supports CSV, Excel, JSON, and Parquet files. "
            "Use this for filtering, aggregating, joining, or analyzing file datasets. "
            "Do NOT use this for database sources - use run_readonly_sql instead, "
            "and do NOT use it for general file reading - use file_read instead.\n"
            "Parameters:\n"
            "  - source (string, required): Path to a data file\n"
            "  - query_type (string, required): must be 'pandas'\n"
            "  - operation (string, required): pandas expression over `df` "
            "(e.g. df.groupby('city')['amount'].sum())\n"
            "  - output_path (string, optional): Save result to this path. "
            "If only a filename is given, it will be saved under workspace/.\n"
            "Returns: Query results as formatted string or summary"
        )

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "description": "Path to data file",
                },
                "query_type": {
                    "type": "string",
                    "enum": ["pandas"],
                    "description": "Query language to use (pandas expressions only)",
                },
                "operation": {
                    "type": "string",
                    "description": "Pandas expression to execute over `df`",
                },
                "output_path": {
                    "type": "string",
                    "description": "Optional path to save results",
                },
            },
            "required": ["source", "query_type", "operation"],
        }

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.DATA

    @property
    def concurrency_mode(self) -> ConcurrencyMode:
        return ConcurrencyMode.READ_ONLY

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        try:
            import pandas as pd
        except ImportError:
            return ToolResult.error("pandas not installed. Run: pip install pandas")

        try:
            source = arguments["source"]
            query_type = arguments["query_type"]
            operation = arguments["operation"]

            # Load data
            if source == "memory":
                return ToolResult.error("In-memory data not yet supported")

            path = Path(source)
            if not path.exists():
                return ToolResult.error(f"Data file not found: {source}")

            # Determine file type and load
            suffix = path.suffix.lower()
            if suffix == ".csv":
                df = pd.read_csv(source)
            elif suffix in (".xlsx", ".xls"):
                df = pd.read_excel(source)
            elif suffix == ".json":
                df = pd.read_json(source)
            elif suffix == ".parquet":
                df = pd.read_parquet(source)
            else:
                return ToolResult.error(f"Unsupported file format: {suffix}")

            # Execute query
            if query_type == "pandas":
                # Validate the expression against an AST whitelist before evaluating.
                try:
                    result = _safe_eval(operation, {"df": df, "pd": pd})
                except ValueError as e:
                    return ToolResult.error(str(e))

                if isinstance(result, pd.DataFrame):
                    output = f"Shape: {result.shape}\n\n{result.head(50).to_string()}"
                    if len(result) > 50:
                        output += f"\n\n... ({len(result) - 50} more rows)"
                else:
                    output = str(result)

            elif query_type == "sql":
                return ToolResult.error(
                    "SQL on local files is not supported. For database sources use the "
                    "run_readonly_sql tool; for file data use query_type='pandas' "
                    "(e.g. df.groupby('col')['x'].sum())."
                )
            else:
                return ToolResult.error(f"Unknown query_type: {query_type}")

            # Save if output_path specified
            if arguments.get("output_path"):
                out_path = _resolve_output_path(Path(arguments["output_path"]), "workspace")
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(result, pd.DataFrame):
                    if out_path.suffix == ".csv":
                        result.to_csv(out_path, index=False)
                    elif out_path.suffix == ".json":
                        result.to_json(out_path, orient="records")
                    elif out_path.suffix == ".xlsx":
                        result.to_excel(out_path, index=False)
                    else:
                        result.to_csv(out_path, index=False)
                else:
                    out_path.write_text(str(result))
                output += f"\n\nSaved to: {out_path}"

            return ToolResult.ok(output)

        except Exception as e:
            return ToolResult.error(f"Data query failed: {e}")


class DataVisualizeTool(Tool):
    """Generate data visualizations."""

    @property
    def name(self) -> str:
        return "data_visualize"

    @property
    def description(self) -> str:
        return (
            "Create data visualizations (charts, plots) from datasets. "
            "Supports various chart types for data analysis. "
            "Use this after data_query to visualize findings.\n"
            "Parameters:\n"
            "  - source (string, required): Path to data file\n"
            "  - chart_type (string, required): 'line', 'bar', 'scatter', 'histogram', 'heatmap'\n"
            "  - x_column (string, required): Column for x-axis\n"
            "  - y_column (string, optional): Column for y-axis\n"
            "  - output_path (string, required): Path to save the chart image. "
            "If only a filename is given, it will be saved under workspace/.\n"
            "Returns: Path to generated visualization"
        )

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "Path to data file"},
                "chart_type": {
                    "type": "string",
                    "enum": ["line", "bar", "scatter", "histogram", "heatmap"],
                    "description": "Type of chart to generate",
                },
                "x_column": {"type": "string", "description": "Column for x-axis"},
                "y_column": {
                    "type": "string",
                    "description": "Column for y-axis (optional for histogram)",
                },
                "output_path": {"type": "string", "description": "Path to save chart image"},
            },
            "required": ["source", "chart_type", "x_column", "output_path"],
        }

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.DATA

    @property
    def concurrency_mode(self) -> ConcurrencyMode:
        return ConcurrencyMode.READ_ONLY

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        try:
            import matplotlib
            import pandas as pd
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError as e:
            return ToolResult.error(f"Required library not installed: {e}")

        try:
            source = arguments["source"]
            chart_type = arguments["chart_type"]
            x_col = arguments["x_column"]
            y_col = arguments.get("y_column")
            output_path = arguments["output_path"]

            # Load data
            path = Path(source)
            suffix = path.suffix.lower()
            if suffix == ".csv":
                df = pd.read_csv(source)
            elif suffix in (".xlsx", ".xls"):
                df = pd.read_excel(source)
            else:
                return ToolResult.error(f"Unsupported format: {suffix}")

            # Create figure
            fig, ax = plt.subplots(figsize=(10, 6))

            if chart_type == "line":
                if y_col:
                    df.plot(x=x_col, y=y_col, kind="line", ax=ax)
                else:
                    df[x_col].plot(kind="line", ax=ax)
            elif chart_type == "bar":
                if y_col:
                    df.plot(x=x_col, y=y_col, kind="bar", ax=ax)
                else:
                    df[x_col].value_counts().plot(kind="bar", ax=ax)
            elif chart_type == "scatter":
                if not y_col:
                    return ToolResult.error("y_column required for scatter plot")
                df.plot(x=x_col, y=y_col, kind="scatter", ax=ax)
            elif chart_type == "histogram":
                df[x_col].plot(kind="hist", ax=ax, bins=30)
            elif chart_type == "heatmap":
                import seaborn as sns
                numeric_df = df.select_dtypes(include=["number"])
                sns.heatmap(numeric_df.corr(), annot=True, ax=ax)

            ax.set_title(f"{chart_type.title()} Chart: {x_col}")
            plt.tight_layout()

            out_path = _resolve_output_path(Path(output_path), "workspace")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            plt.close(fig)

            return ToolResult.ok(f"Chart saved to: {out_path}")

        except Exception as e:
            return ToolResult.error(f"Visualization failed: {e}")


class ReportGenerateTool(Tool):
    """Generate structured reports from analysis results."""

    @property
    def name(self) -> str:
        return "report_generate"

    @property
    def description(self) -> str:
        return (
            "Generate a structured analysis report in Markdown or HTML format. "
            "Use this as the final step after data analysis to compile findings. "
            "For a user-facing conclusion report prefer format='html' (self-contained, "
            "KPI cards + charts + detail tables + collapsed provenance section); use "
            "format='markdown' only for a lineage/intermediate note.\n"
            "Parameters:\n"
            "  - title (string, required): Report title\n"
            "  - subtitle (string, optional): short subtitle / scope line\n"
            "  - sections (array, required): section objects; each has 'heading', 'type' "
            "(text | kpi | table | chart | lineage, default text) and the matching payload:\n"
            "      * text:   content (markdown-ish text)\n"
            "      * kpi:    items=[{label, value, unit?, note?}]\n"
            "      * table:  columns=[...], rows=[[...], ...]\n"
            "      * chart:  content=strict ECharts JSON option object (no JS functions)\n"
            "      * lineage: items=[{source, tables?, sql?, note?}]\n"
            "  - format (string, required): 'markdown' or 'html'\n"
            "  - output_path (string, required): Path to save the report. "
            "If only a filename is given, it will be saved under reports/.\n"
            "Returns: Path to generated report"
        )

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Report title"},
                "subtitle": {"type": "string", "description": "Short subtitle / scope line"},
                "sections": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "heading": {"type": "string"},
                            "type": {
                                "type": "string",
                                "enum": ["text", "kpi", "table", "chart", "lineage"],
                                "description": "Section payload type (default text)",
                            },
                            "content": {"type": "string"},
                            "items": {"type": "array", "items": {"type": "object"}},
                            "columns": {"type": "array", "items": {"type": "string"}},
                            "rows": {"type": "array", "items": {"type": "array"}},
                        },
                        "required": ["heading"],
                    },
                    "description": "Report sections",
                },
                "format": {
                    "type": "string",
                    "enum": ["markdown", "html"],
                    "description": "Output format",
                },
                "output_path": {"type": "string", "description": "Path to save report"},
            },
            "required": ["title", "sections", "format", "output_path"],
        }

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.DATA

    @property
    def concurrency_mode(self) -> ConcurrencyMode:
        return ConcurrencyMode.WRITE

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        try:
            title = arguments["title"]
            subtitle = str(arguments.get("subtitle", "") or "")
            sections = arguments["sections"]
            fmt = arguments["format"]
            output_path = arguments["output_path"]

            if fmt == "markdown":
                content = _render_report_markdown(title, subtitle, sections)
            elif fmt == "html":
                content = _render_report_html(title, subtitle, sections)
            else:
                return ToolResult.error(f"Unknown format: {fmt}")

            out_path = _resolve_output_path(Path(output_path), "reports")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(content, encoding="utf-8")

            return ToolResult.ok(f"Report saved to: {out_path}")

        except Exception as e:
            return ToolResult.error(f"Report generation failed: {e}")


# ── Report renderer helpers ────────────────────────────────────────────────


def _section_type(section: dict[str, Any]) -> str:
    value = str(section.get("type", "text") or "text").lower()
    return value if value in {"text", "kpi", "table", "chart", "lineage"} else "text"


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _chart_option(section: dict[str, Any]) -> dict[str, Any] | None:
    """Parse a section's chart payload (object or JSON string) into a dict."""
    raw = section.get("content")
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def _render_report_markdown(title: str, subtitle: str, sections: list[dict[str, Any]]) -> str:
    lines = [f"# {title}"]
    if subtitle:
        lines.extend(["", f"*{subtitle}*"])
    for section in sections:
        heading = str(section.get("heading", ""))
        kind = _section_type(section)
        lines.extend(["", f"## {heading}", ""])
        if kind == "kpi":
            lines.append("| 指标 | 数值 | 说明 |")
            lines.append("|---|---|---|")
            for item in _as_list(section.get("items")):
                if not isinstance(item, dict):
                    continue
                unit = str(item.get("unit", "") or "")
                value = f"{item.get('value', '')}{(' ' + unit) if unit else ''}"
                lines.append(f"| {item.get('label', '')} | {value} | {item.get('note', '')} |")
        elif kind == "table":
            columns = [str(c) for c in _as_list(section.get("columns"))]
            rows = _as_list(section.get("rows"))
            if columns:
                lines.append("| " + " | ".join(columns) + " |")
                lines.append("|" + "|".join(["---"] * len(columns)) + "|")
                for row in rows:
                    cells = row if isinstance(row, list) else [row]
                    lines.append("| " + " | ".join(str(c) for c in cells) + " |")
        elif kind == "chart":
            option = _chart_option(section)
            if option is not None:
                lines.extend(["```echarts", json.dumps(option, ensure_ascii=False), "```"])
            else:
                lines.append(str(section.get("content", "") or ""))
        elif kind == "lineage":
            for item in _as_list(section.get("items")):
                if not isinstance(item, dict):
                    continue
                parts = []
                if item.get("source"):
                    parts.append(f"数据源: {item['source']}")
                if item.get("tables"):
                    tables = item["tables"]
                    text = ", ".join(map(str, tables)) if isinstance(tables, list) else str(tables)
                    parts.append("来源表: " + text)
                if item.get("sql"):
                    parts.append("SQL: " + " ".join(str(item["sql"]).split()))
                if item.get("note"):
                    parts.append(str(item["note"]))
                lines.append("- " + "；".join(parts))
        else:
            lines.append(str(section.get("content", "") or ""))
    return "\n".join(lines).rstrip() + "\n"


def _html_escape(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


_HTML_STYLE = """
:root{--bg:#f5f7fb;--card:#ffffff;--ink:#1f2937;--muted:#6b7280;--line:#e5e7eb;
--accent:#2563eb;--accent-soft:#eff6ff;--ok:#059669;--warn:#d97706;}
*{box-sizing:border-box;}
body{margin:0;background:var(--bg);color:var(--ink);
font-family:"Segoe UI","PingFang SC","Microsoft YaHei",system-ui,sans-serif;line-height:1.65;}
.wrap{max-width:1080px;margin:0 auto;padding:32px 20px 56px;}
header.hero{background:linear-gradient(135deg,#1d4ed8,#3b82f6);color:#fff;border-radius:16px;
padding:28px 32px;box-shadow:0 10px 30px rgba(37,99,235,.25);}
header.hero h1{margin:0 0 6px;font-size:28px;letter-spacing:.5px;}
header.hero .subtitle{margin:0;opacity:.92;font-size:14px;}
header.hero .meta{margin-top:14px;font-size:12px;opacity:.8;}
section.card{background:var(--card);border:1px solid var(--line);border-radius:14px;
padding:22px 24px;margin-top:18px;box-shadow:0 1px 2px rgba(16,24,40,.04);}
section.card h2{margin:0 0 14px;font-size:19px;display:flex;align-items:center;gap:8px;}
section.card h2::before{content:"";width:4px;height:18px;border-radius:2px;
background:var(--accent);}
.kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;}
.kpi{border:1px solid var(--line);border-radius:12px;padding:14px 16px;background:#fbfdff;}
.kpi .label{font-size:12.5px;color:var(--muted);}
.kpi .value{font-size:24px;font-weight:700;color:var(--accent);margin-top:4px;}
.kpi .unit{font-size:13px;font-weight:500;color:var(--muted);margin-left:4px;}
.kpi .note{font-size:12px;color:var(--muted);margin-top:4px;}
.rich-text p{margin:0 0 8px;} .rich-text ul{margin:4px 0 8px;padding-left:20px;}
table.data-table{width:100%;border-collapse:collapse;font-size:13.5px;}
table.data-table th{background:var(--accent-soft);text-align:left;padding:9px 10px;
border-bottom:2px solid #bfdbfe;color:#1e3a8a;font-weight:600;}
table.data-table td{padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top;}
table.data-table tr:hover td{background:#f9fafb;}
.chart-box{width:100%;height:380px;}
.chart-fallback{width:100%;}
details.provenance{margin-top:18px;background:#fafafa;border:1px dashed #cbd5e1;border-radius:14px;
padding:14px 20px;font-size:12.5px;color:var(--muted);}
details.provenance summary{cursor:pointer;font-weight:600;color:var(--ink);}
details.provenance pre{white-space:pre-wrap;word-break:break-word;background:#f1f5f9;
border-radius:8px;padding:10px 12px;margin:8px 0;font-size:12px;}
details.provenance .prov-item{margin-top:10px;}
footer{margin-top:22px;text-align:center;color:var(--muted);font-size:12px;}
"""

_HTML_SCRIPT = """
(function(){
  if(!window.echarts){return;}
  document.querySelectorAll('[data-chart-option]').forEach(function(box){
    try{
      var opt=JSON.parse(box.getAttribute('data-chart-option'));
      var canvas=box.querySelector('.chart-box');
      if(!canvas) return;
      var chart=echarts.init(canvas);
      if(!('backgroundColor' in opt)) opt.backgroundColor='transparent';
      chart.setOption(opt,true);
      window.addEventListener('resize',function(){chart.resize();});
      canvas.setAttribute('data-rendered','1');
    }catch(e){/* fallback table stays visible */}
  });
})();
"""


def _render_text_html(content: str) -> str:
    """Render plain text/markdown-ish content as escaped paragraphs and bullets."""
    blocks: list[str] = []
    bullets: list[str] = []
    for raw_line in str(content or "").splitlines():
        line = raw_line.strip()
        if not line:
            if bullets:
                blocks.append("<ul>" + "".join(bullets) + "</ul>")
                bullets = []
            continue
        if line.startswith("- ") or line.startswith("* "):
            bullets.append(f"<li>{_html_escape(line[2:].strip())}</li>")
        else:
            if bullets:
                blocks.append("<ul>" + "".join(bullets) + "</ul>")
                bullets = []
            text = line.lstrip("# ").strip()
            blocks.append(f"<p>{_html_escape(text)}</p>")
    if bullets:
        blocks.append("<ul>" + "".join(bullets) + "</ul>")
    return f'<div class="rich-text">{"".join(blocks)}</div>'


def _render_kpi_html(items: list[Any]) -> str:
    cards = []
    for item in items:
        if not isinstance(item, dict):
            continue
        unit = str(item.get("unit", "") or "")
        cards.append(
            '<div class="kpi">'
            f'<div class="label">{_html_escape(item.get("label", ""))}</div>'
            f'<div class="value">{_html_escape(item.get("value", ""))}'
            + (f'<span class="unit">{_html_escape(unit)}</span>' if unit else "")
            + "</div>"
            + (
                f'<div class="note">{_html_escape(item["note"])}</div>'
                if item.get("note")
                else ""
            )
            + "</div>"
        )
    return f'<div class="kpi-grid">{"".join(cards)}</div>'


def _render_table_html(columns: list[Any], rows: list[Any]) -> str:
    header = "".join(f"<th>{_html_escape(col)}</th>" for col in columns)
    body_rows = []
    for row in rows:
        cells = row if isinstance(row, list) else [row]
        body_rows.append(
            "<tr>" + "".join(f"<td>{_html_escape(cell)}</td>" for cell in cells) + "</tr>"
        )
    return (
        '<div style="overflow-x:auto"><table class="data-table">'
        f"<thead><tr>{header}</tr></thead><tbody>{''.join(body_rows)}</tbody></table></div>"
    )


def _render_chart_html(section: dict[str, Any], index: int) -> str:
    option = _chart_option(section)
    fallback = _render_table_html(
        _as_list(section.get("columns")), _as_list(section.get("rows"))
    )
    if option is None:
        return fallback
    payload = json.dumps(option, ensure_ascii=False).replace("</", "<\\/")
    # Column/row data carried alongside so the report is readable without ECharts.
    return (
        f'<div data-chart-option="{_html_escape(payload)}">'
        f'<div class="chart-box" id="chart-{index}"></div>'
        f'<details><summary>查看图表数据</summary>{fallback}</details>'
        "</div>"
    )


def _render_lineage_html(items: list[Any]) -> str:
    blocks = []
    for item in items:
        if not isinstance(item, dict):
            blocks.append(f"<div class=\"prov-item\">{_html_escape(item)}</div>")
            continue
        parts = []
        if item.get("source"):
            parts.append(f"<div><strong>数据源：</strong>{_html_escape(item['source'])}</div>")
        if item.get("tables"):
            tables = item["tables"]
            text = ", ".join(map(str, tables)) if isinstance(tables, list) else str(tables)
            parts.append(f"<div><strong>来源表：</strong>{_html_escape(text)}</div>")
        if item.get("note"):
            parts.append(f"<div><strong>口径：</strong>{_html_escape(item['note'])}</div>")
        if item.get("sql"):
            parts.append(f"<pre>{_html_escape(item['sql'])}</pre>")
        blocks.append(f'<div class="prov-item">{"".join(parts)}</div>')
    return "".join(blocks)


def _render_report_html(title: str, subtitle: str, sections: list[dict[str, Any]]) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    body: list[str] = []
    provenance: list[str] = []
    for index, section in enumerate(sections):
        heading = _html_escape(section.get("heading", ""))
        kind = _section_type(section)
        if kind == "lineage":
            provenance.append(f"<h3 style=\"font-size:13px\">{heading}</h3>")
            provenance.append(_render_lineage_html(_as_list(section.get("items"))))
            continue
        if kind == "kpi":
            inner = _render_kpi_html(_as_list(section.get("items")))
        elif kind == "table":
            inner = _render_table_html(
                _as_list(section.get("columns")), _as_list(section.get("rows"))
            )
        elif kind == "chart":
            inner = _render_chart_html(section, index)
        else:
            inner = _render_text_html(str(section.get("content", "") or ""))
        body.append(f'<section class="card"><h2>{heading}</h2>{inner}</section>')

    provenance_html = ""
    if provenance:
        provenance_html = (
            '<details class="provenance"><summary>数据溯源（SQL / 来源表 / 口径）</summary>'
            + "".join(provenance)
            + "</details>"
        )
    subtitle_html = f'<p class="subtitle">{_html_escape(subtitle)}</p>' if subtitle else ""
    # Load ECharts from the Web workbench so live preview renders charts; an
    # offline copy simply keeps the data tables and the fallback <details>.
    return (
        "<!DOCTYPE html>\n"
        '<html lang="zh-CN">\n<head>\n<meta charset="utf-8" />\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1" />\n'
        f"<title>{_html_escape(title)}</title>\n"
        f"<style>{_HTML_STYLE}</style>\n"
        "</head>\n<body>\n<div class=\"wrap\">\n"
        f'<header class="hero"><h1>{_html_escape(title)}</h1>{subtitle_html}'
        f'<div class="meta">生成时间：{_html_escape(stamp)}</div></header>\n'
        + "\n".join(body)
        + "\n"
        + provenance_html
        + '\n<footer>由 Dawu Agent 生成的结论报告 · 数据来自受治理的只读查询与已确认口径'
        "</footer>\n"
        "</div>\n"
        '<script src="/vendor/echarts.min.js"></script>\n'
        f"<script>{_HTML_SCRIPT}</script>\n"
        "</body>\n</html>\n"
    )
