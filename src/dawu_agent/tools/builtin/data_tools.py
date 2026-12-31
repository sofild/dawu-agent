"""Data analysis tools for pandas/SQL operations."""

from __future__ import annotations

import ast
import html
import json
import re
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
            "      * text:   content (Markdown text: **bold**, lists, headings, `code`, "
            "links, tables, fenced code blocks; rendered natively in HTML reports). "
            "Keep it to short conclusion bullets (≤5 bullets, ~300 chars); put the "
            "numbers into kpi/table sections instead of repeating them in prose.\n"
            "      * kpi:    items=[{label, value, unit?, note?}]\n"
            "      * table:  columns=[...], rows=[[...], ...]\n"
            "      * chart:  PREFER data={title?, categories=[...], series=[{name, "
            "values=[...], type?}], type?, y_axis_name?} (compact values only; the "
            "server builds the styled ECharts option, colors and labels). Legacy "
            "content=full ECharts option object (no JS functions) is still accepted.\n"
            "      * lineage: items=[{source, tables?, sql?, note?}] (keep sql brief)\n"
            "  - format (string, required): 'markdown' or 'html'\n"
            "  - output_path (string, required): Path to save the report. "
            "If only a filename is given, it will be saved under reports/.\n"
            "  - template (string, optional): name of a saved skeleton under "
            "data_catalog/report_templates (e.g. library_assessment). With a template you may "
            "omit sections; the skeleton provides章节结构、KPI 卡片与图表位。\n"
            "  - params (object, optional): scalar values replacing {{placeholders}} in the "
            "template (title/subtitle/headings/items included).\n"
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
                            "data": {
                                "type": "object",
                                "description": (
                                    "Compact chart payload for type=chart: "
                                    "{title?, categories: [...], series: [{name, values, "
                                    "type?}], type?, y_axis_name?}"
                                ),
                            },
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
                "template": {
                    "type": "string",
                    "description": "Saved skeleton name under data_catalog/report_templates",
                },
                "params": {
                    "type": "object",
                    "description": "Scalar values replacing {{placeholders}} in the template",
                },
            },
            "required": ["format", "output_path"],
        }

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.DATA

    @property
    def concurrency_mode(self) -> ConcurrencyMode:
        return ConcurrencyMode.WRITE

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        try:
            fmt = str(arguments.get("format", "") or "")
            output_path = str(arguments.get("output_path", "") or "")
            if fmt not in {"markdown", "html"}:
                return ToolResult.error(f"Unknown format: {fmt or '(missing)'}")
            if not output_path:
                return ToolResult.error("'output_path' is required.")

            template_name = str(arguments.get("template", "") or "").strip()
            title = str(arguments.get("title", "") or "")
            subtitle = str(arguments.get("subtitle", "") or "")
            sections = arguments.get("sections")
            if template_name:
                loaded = _load_report_template(template_name)
                if isinstance(loaded, str):
                    return ToolResult.error(loaded)
                params = arguments.get("params") or {}
                if not isinstance(params, dict):
                    return ToolResult.error("'params' must be an object of scalar values.")
                rendered = _apply_template_params(
                    {
                        "title": title or loaded.get("title", ""),
                        "subtitle": subtitle or loaded.get("subtitle", ""),
                        "sections": sections or loaded.get("sections") or [],
                    },
                    {str(k): v for k, v in params.items()},
                )
                title = str(rendered["title"] or "")
                subtitle = str(rendered["subtitle"] or "")
                sections = rendered["sections"]
            if not title:
                return ToolResult.error("'title' is required (or provide a template).")
            if not isinstance(sections, list) or not sections:
                return ToolResult.error("'sections' is required (or provide a template).")

            if fmt == "markdown":
                content = _render_report_markdown(title, subtitle, sections)
            else:
                content = _render_report_html(title, subtitle, sections)

            out_path = _resolve_output_path(Path(output_path), "reports")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(content, encoding="utf-8")

            return ToolResult.ok(f"Report saved to: {out_path}")

        except Exception as e:
            return ToolResult.error(f"Report generation failed: {e}")


# ── Report renderer helpers ────────────────────────────────────────────────


_REPORT_TEMPLATE_PARAM = re.compile(r"\{\{\s*([A-Za-z_][\w.-]*)\s*\}\}")


def _report_templates_dir() -> Path:
    return Path("data_catalog/report_templates")


def _load_report_template(name: str) -> dict[str, Any] | str:
    """Load a report skeleton: ``{title, subtitle, sections}`` or an error string."""
    import yaml

    candidate = Path(name)
    if not candidate.suffix:
        candidate = _report_templates_dir() / f"{name}.yaml"
        if not candidate.exists():
            available = sorted(p.stem for p in _report_templates_dir().glob("*.yaml"))
            return (
                f"report template '{name}' not found"
                + (f"（可用: {', '.join(available)}）" if available else "")
            )
    if not candidate.exists():
        return f"report template file not found: {candidate}"
    try:
        data = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
    except (yaml.YAMLError, OSError) as e:  # noqa: BLE001 - surfaced to the model
        return f"report template '{name}' is unreadable: {e}"
    if not isinstance(data, dict):
        return f"report template '{name}' must be a mapping"
    return data


def _apply_template_params(obj: Any, params: dict[str, Any]) -> Any:
    """Replace ``{{key}}`` placeholders in every string of a template skeleton."""
    if isinstance(obj, str):
        def _sub(match: re.Match[str]) -> str:
            key = match.group(1)
            return str(params[key]) if key in params else match.group(0)

        return _REPORT_TEMPLATE_PARAM.sub(_sub, obj)
    if isinstance(obj, list):
        return [_apply_template_params(item, params) for item in obj]
    if isinstance(obj, dict):
        return {key: _apply_template_params(value, params) for key, value in obj.items()}
    return obj


def _section_type(section: dict[str, Any]) -> str:
    value = str(section.get("type", "text") or "text").lower()
    return value if value in {"text", "kpi", "table", "chart", "lineage"} else "text"


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


_CHART_PALETTE = (
    "#2f6fb3",
    "#c9d6e5",
    "#4a8cc7",
    "#d9534f",
    "#3f9d7a",
    "#8b5cf6",
)


def _build_chart_option(data: dict[str, Any]) -> dict[str, Any] | None:
    """Assemble a styled ECharts option from compact ``data`` (P3-1).

    The model only needs to emit ``categories`` + per-series ``values`` (plus
    optional title/type/axis name); colors, labels, grid and legend are filled
    here on the server. Returns None when the payload is unusable.
    """
    raw_categories = data.get("categories")
    raw_series = data.get("series")
    if not isinstance(raw_categories, list) or not isinstance(raw_series, list):
        return None
    categories = [str(c) for c in raw_categories]
    if not categories or not raw_series:
        return None

    series: list[dict[str, Any]] = []
    for index, item in enumerate(raw_series):
        if not isinstance(item, dict):
            continue
        values = item.get("values")
        if not isinstance(values, list):
            continue
        kind = str(item.get("type", "") or data.get("type", "") or "bar").lower()
        if kind not in ("bar", "line", "pie"):
            kind = "bar"
        entry: dict[str, Any] = {
            "name": str(item.get("name", "") or f"系列{index + 1}"),
            "type": kind,
            "data": values,
            "itemStyle": {"color": _CHART_PALETTE[index % len(_CHART_PALETTE)]},
        }
        if kind in ("bar", "line"):
            entry["label"] = {"show": True, "position": "top", "fontSize": 10}
        series.append(entry)
    if not series:
        return None

    option: dict[str, Any] = {
        "tooltip": {"trigger": "axis" if series[0]["type"] != "pie" else "item"},
        "series": series,
    }
    title = str(data.get("title", "") or "").strip()
    if title:
        option["title"] = {"text": title}

    if series[0]["type"] != "pie":
        option["xAxis"] = {
            "type": "category",
            "data": categories,
            "axisLabel": {
                "interval": 0,
                "rotate": 30 if len(categories) > 6 else 0,
                "fontSize": 10,
            },
        }
        y_axis: dict[str, Any] = {"type": "value"}
        y_name = str(data.get("y_axis_name", "") or "").strip()
        if y_name:
            y_axis["name"] = y_name
        option["yAxis"] = y_axis
        option["grid"] = {"left": 60, "right": 30, "bottom": 60, "top": 50}
        if len(series) > 1:
            option["legend"] = {
                "data": [item["name"] for item in series],
                "top": 30,
            }
    return option


def _chart_option(section: dict[str, Any]) -> dict[str, Any] | None:
    """Parse a section's chart payload into a dict.

    P3-1 compact form: ``data={categories, series=[{name, values, type?}]}``
    is assembled server-side. Legacy form: ``content`` holds a full ECharts
    option (object or JSON string).
    """
    compact = section.get("data")
    if isinstance(compact, dict):
        built = _build_chart_option(compact)
        if built is not None:
            return built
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


def _chart_table_data(section: dict[str, Any]) -> tuple[list[Any], list[Any]]:
    """Columns/rows backing a chart's fallback table (compact or explicit)."""
    columns = _as_list(section.get("columns"))
    rows = _as_list(section.get("rows"))
    if columns or rows:
        return columns, rows
    compact = section.get("data")
    if not isinstance(compact, dict):
        return [], []
    categories = _as_list(compact.get("categories"))
    series = [
        item for item in _as_list(compact.get("series"))
        if isinstance(item, dict) and isinstance(item.get("values"), list)
    ]
    if not categories or not series:
        return [], []
    table_columns = ["类别"] + [
        str(item.get("name", "") or f"系列{index + 1}") for index, item in enumerate(series)
    ]
    table_rows: list[list[Any]] = []
    for row_index, category in enumerate(categories):
        row: list[Any] = [category]
        for item in series:
            values = item["values"]
            row.append(values[row_index] if row_index < len(values) else "—")
        table_rows.append(row)
    return table_columns, table_rows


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
.rich-text p{margin:0 0 8px;}
.rich-text h3,.rich-text h4,.rich-text h5,.rich-text h6{margin:14px 0 8px;
font-size:15px;color:var(--ink);}
.rich-text strong{font-weight:700;color:#111827;}
.rich-text del{opacity:.65;}
.rich-text ul,.rich-text ol{margin:4px 0 8px;padding-left:22px;}
.rich-text li{margin:2px 0;}
.rich-text blockquote{margin:8px 0;padding:6px 12px;border-left:3px solid #bfdbfe;
background:#f8fafc;color:#374151;}
.rich-text hr{border:none;border-top:1px solid var(--line);margin:12px 0;}
.rich-text code.inline-code{background:#f1f5f9;border-radius:5px;padding:1px 5px;
font-size:12.5px;font-family:Consolas,Menlo,monospace;}
.rich-text .code-block{background:#f8fafc;border:1px solid var(--line);border-radius:10px;
margin:8px 0;overflow:hidden;}
.rich-text .code-block-head{padding:5px 12px;font-size:11.5px;color:var(--muted);
border-bottom:1px solid var(--line);}
.rich-text .code-block pre{margin:0;padding:10px 12px;overflow-x:auto;font-size:12.5px;
font-family:Consolas,Menlo,monospace;line-height:1.55;}
.rich-text table.data-table{margin:8px 0;}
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


_MD_ALLOWED_LINK_RE = re.compile(r"^(https?://|mailto:)", re.IGNORECASE)
_MD_FENCE_RE = re.compile(r"^(`{3,}|~{3,})\s*([\w.+-]*)\s*$")
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_MD_HR_RE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")
_MD_QUOTE_RE = re.compile(r"^>\s?")
_MD_UL_RE = re.compile(r"^\s*[-*+]\s+(.*)$")
_MD_OL_RE = re.compile(r"^\s*(\d+)\.\s+(.*)$")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")


def _render_inline_markdown(value: Any) -> str:
    """Escape raw HTML first, then apply a safe subset of inline Markdown.

    Supports ``code``, [links](https://...), **bold**, __bold__, ~~strike~~ and
    *italic*. Only http(s)/mailto links are kept; everything else stays escaped.
    """
    raw = "" if value is None else str(value)
    if not raw:
        return ""
    tokens: list[str] = []

    def stash(fragment: str) -> str:
        tokens.append(fragment)
        return f"\u0000{len(tokens) - 1}\u0000"

    raw = raw.replace("\u0000", "")
    raw = re.sub(
        r"`([^`\n]+)`",
        lambda m: stash(f'<code class="inline-code">{_html_escape(m.group(1))}</code>'),
        raw,
    )

    def replace_link(match: re.Match[str]) -> str:
        label, url = match.group(1), match.group(2)
        if not _MD_ALLOWED_LINK_RE.match(url):
            return label
        return stash(
            f'<a href="{_html_escape(url)}" target="_blank" rel="noopener noreferrer">'
            f"{_render_inline_markdown(label)}</a>"
        )

    raw = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", replace_link, raw)
    escaped = _html_escape(raw)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"__([^_]+)__", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"~~([^~]+)~~", r"<del>\1</del>", escaped)
    escaped = re.sub(r"(^|[^*])\*([^*\n]+)\*(?!\*)", r"\1<em>\2</em>", escaped)
    return re.sub(
        r"\u0000(\d+)\u0000",
        lambda m: tokens[int(m.group(1))] if int(m.group(1)) < len(tokens) else "",
        escaped,
    )


def _split_md_table_row(line: str) -> list[str]:
    text = line.strip()
    if text.startswith("|"):
        text = text[1:]
    if text.endswith("|"):
        text = text[:-1]
    return [cell.strip() for cell in text.split("|")]


def _md_table_alignments(separator_line: str, count: int) -> list[str]:
    cells = _split_md_table_row(separator_line)
    aligns: list[str] = []
    for index in range(count):
        cell = cells[index] if index < len(cells) else ""
        if cell.startswith(":") and cell.endswith(":"):
            aligns.append("center")
        elif cell.endswith(":"):
            aligns.append("right")
        else:
            aligns.append("left")
    return aligns


def _render_md_table(header_line: str, separator_line: str, body_lines: list[str]) -> str:
    headers = _split_md_table_row(header_line)
    aligns = _md_table_alignments(separator_line, len(headers))
    head_html = "".join(
        f'<th style="text-align:{aligns[index]}">{_render_inline_markdown(cell)}</th>'
        for index, cell in enumerate(headers)
    )
    body_html = "".join(
        "<tr>"
        + "".join(
            f'<td style="text-align:{aligns[index]}">{_render_inline_markdown(cell)}</td>'
            for index, cell in enumerate(_split_md_table_row(row)[: len(headers)])
        )
        + "</tr>"
        for row in body_lines
    )
    return (
        '<div style="overflow-x:auto"><table class="data-table">'
        f"<thead><tr>{head_html}</tr></thead><tbody>{body_html}</tbody></table></div>"
    )


def _md_is_block_start(lines: list[str], index: int) -> bool:
    line = lines[index]
    if (
        _MD_FENCE_RE.match(line)
        or _MD_HEADING_RE.match(line)
        or _MD_HR_RE.match(line)
        or _MD_QUOTE_RE.match(line)
        or _MD_UL_RE.match(line)
        or _MD_OL_RE.match(line)
    ):
        return True
    return (
        "|" in line
        and index + 1 < len(lines)
        and bool(_MD_TABLE_SEP_RE.match(lines[index + 1]))
    )


def _render_md_list(lines: list[str], start_index: int) -> tuple[str, int]:
    first = lines[start_index]
    ordered = bool(_MD_OL_RE.match(first))
    start_number = int(_MD_OL_RE.match(first).group(1)) if ordered else 1
    items: list[str] = []
    i = start_index
    while i < len(lines):
        current = lines[i]
        if not current.strip():
            break
        ul_match = _MD_UL_RE.match(current)
        ol_match = _MD_OL_RE.match(current)
        if ordered and ol_match:
            items.append(ol_match.group(2).strip())
            i += 1
            continue
        if not ordered and ul_match:
            items.append(ul_match.group(1).strip())
            i += 1
            continue
        if ul_match or ol_match:
            break
        if items and re.match(r"^\s{2,}\S", current):
            items[-1] += " " + current.strip()
            i += 1
            continue
        break
    tag = "ol" if ordered else "ul"
    start = f' start="{start_number}"' if ordered and start_number != 1 else ""
    body = "".join(f"<li>{_render_inline_markdown(item)}</li>" for item in items)
    return f"<{tag}{start}>{body}</{tag}>", i


def _render_markdown_blocks(content: str) -> str:
    """Render a Markdown-ish string to safe HTML (raw HTML always escaped)."""
    lines = str(content or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    parts: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue

        fence = _MD_FENCE_RE.match(line)
        if fence:
            marker = fence.group(1)[0]
            language = fence.group(2) or "code"
            code: list[str] = []
            i += 1
            close_re = re.compile(rf"^{re.escape(marker)}{{3,}}\s*$")
            while i < len(lines) and not close_re.match(lines[i]):
                code.append(lines[i])
                i += 1
            if i < len(lines):
                i += 1
            parts.append(
                '<div class="code-block">'
                f'<div class="code-block-head"><span>{_html_escape(language)}</span></div>'
                f"<pre><code>{_html_escape(chr(10).join(code))}</code></pre></div>"
            )
            continue

        heading = _MD_HEADING_RE.match(line)
        if heading:
            level = min(6, len(heading.group(1)) + 2)
            parts.append(
                f"<h{level}>{_render_inline_markdown(heading.group(2))}</h{level}>"
            )
            i += 1
            continue

        if _MD_HR_RE.match(line):
            parts.append("<hr />")
            i += 1
            continue

        if _MD_QUOTE_RE.match(line):
            quote_lines: list[str] = []
            while i < len(lines) and _MD_QUOTE_RE.match(lines[i]):
                quote_lines.append(_MD_QUOTE_RE.sub("", lines[i]))
                i += 1
            parts.append(f"<blockquote>{_render_markdown_blocks(chr(10).join(quote_lines))}</blockquote>")
            continue

        if (
            "|" in line
            and i + 1 < len(lines)
            and _MD_TABLE_SEP_RE.match(lines[i + 1])
        ):
            header_line, separator_line = line, lines[i + 1]
            body_lines: list[str] = []
            i += 2
            while i < len(lines) and lines[i].strip() and "|" in lines[i]:
                body_lines.append(lines[i])
                i += 1
            parts.append(_render_md_table(header_line, separator_line, body_lines))
            continue

        if _MD_UL_RE.match(line) or _MD_OL_RE.match(line):
            list_html, i = _render_md_list(lines, i)
            parts.append(list_html)
            continue

        paragraph: list[str] = []
        while i < len(lines) and lines[i].strip() and not _md_is_block_start(lines, i):
            paragraph.append(_render_inline_markdown(lines[i].strip()))
            i += 1
        if paragraph:
            parts.append(f"<p>{'<br />'.join(paragraph)}</p>")
        else:
            i += 1
    return "".join(parts)


def _render_text_html(content: str) -> str:
    """Render Markdown-ish text section content (bold/lists/headings/code/tables)."""
    return f'<div class="rich-text">{_render_markdown_blocks(content)}</div>'


def _render_kpi_html(items: list[Any]) -> str:
    cards = []
    for item in items:
        if not isinstance(item, dict):
            continue
        unit = str(item.get("unit", "") or "")
        cards.append(
            '<div class="kpi">'
            f'<div class="label">{_render_inline_markdown(item.get("label", ""))}</div>'
            f'<div class="value">{_render_inline_markdown(item.get("value", ""))}'
            + (f'<span class="unit">{_render_inline_markdown(unit)}</span>' if unit else "")
            + "</div>"
            + (
                f'<div class="note">{_render_inline_markdown(item["note"])}</div>'
                if item.get("note")
                else ""
            )
            + "</div>"
        )
    return f'<div class="kpi-grid">{"".join(cards)}</div>'


def _render_table_html(columns: list[Any], rows: list[Any]) -> str:
    header = "".join(f"<th>{_render_inline_markdown(col)}</th>" for col in columns)
    body_rows = []
    for row in rows:
        cells = row if isinstance(row, list) else [row]
        cells_html = "".join(f"<td>{_render_inline_markdown(cell)}</td>" for cell in cells)
        body_rows.append(f"<tr>{cells_html}</tr>")
    return (
        '<div style="overflow-x:auto"><table class="data-table">'
        f"<thead><tr>{header}</tr></thead><tbody>{''.join(body_rows)}</tbody></table></div>"
    )


def _render_chart_html(section: dict[str, Any], index: int) -> str:
    option = _chart_option(section)
    columns, rows = _chart_table_data(section)
    fallback = _render_table_html(columns, rows)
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
            blocks.append(f"<div class=\"prov-item\">{_render_inline_markdown(item)}</div>")
            continue
        parts = []
        if item.get("source"):
            parts.append(
                f"<div><strong>数据源：</strong>{_render_inline_markdown(item['source'])}</div>"
            )
        if item.get("tables"):
            tables = item["tables"]
            text = ", ".join(map(str, tables)) if isinstance(tables, list) else str(tables)
            parts.append(f"<div><strong>来源表：</strong>{_render_inline_markdown(text)}</div>")
        if item.get("note"):
            parts.append(f"<div><strong>口径：</strong>{_render_inline_markdown(item['note'])}</div>")
        if item.get("sql"):
            parts.append(f"<pre>{_html_escape(item['sql'])}</pre>")
        blocks.append(f'<div class="prov-item">{"".join(parts)}</div>')
    return "".join(blocks)


def _render_report_html(title: str, subtitle: str, sections: list[dict[str, Any]]) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    body: list[str] = []
    provenance: list[str] = []
    for index, section in enumerate(sections):
        heading = _render_inline_markdown(section.get("heading", ""))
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
    subtitle_html = (
        f'<p class="subtitle">{_render_inline_markdown(subtitle)}</p>' if subtitle else ""
    )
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
