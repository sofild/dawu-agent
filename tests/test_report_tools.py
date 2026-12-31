"""ReportGenerateTool: self-contained HTML conclusion report + Markdown lineage."""

from __future__ import annotations

from dawu_agent.tools.builtin.data_tools import ReportGenerateTool

SECTIONS = [
    {
        "heading": "核心指标",
        "type": "kpi",
        "items": [
            {"label": "生均图书", "value": 118.4, "unit": "册", "note": "全日制在校生口径"},
            {"label": "电子图书", "value": "305.99", "unit": "万册"},
        ],
    },
    {
        "heading": "在读规模",
        "type": "table",
        "columns": ["类别", "人数"],
        "rows": [["普通本科", 35732], ["硕士", 20113]],
    },
    {
        "heading": "资源结构",
        "type": "chart",
        "content": {
            "title": {"text": "资源结构"},
            "xAxis": {"type": "category", "data": ["图书", "电子图书"]},
            "yAxis": {"type": "value"},
            "series": [{"type": "bar", "data": [689, 306]}],
        },
    },
    {"heading": "解读", "type": "text", "content": "- 图书总量靠前\n- 生均处于中游"},
    {
        "heading": "数据溯源",
        "type": "lineage",
        "items": [
            {
                "source": "smart_data",
                "tables": ["DATA_D68__TSG"],
                "sql": "SELECT TS FROM DATA_D68__TSG",
                "note": "口径：XXDM=10486",
            }
        ],
    },
]


class TestHtmlReport:
    async def test_writes_self_contained_html(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        tool = ReportGenerateTool()
        result = await tool.execute(
            {
                "title": "武汉大学图书馆建设情况",
                "subtitle": "smart_data 基础库",
                "sections": SECTIONS,
                "format": "html",
                "output_path": "reports/lib.html",
            }
        )
        assert result.error is None
        target = tmp_path / "reports" / "lib.html"
        assert target.exists()
        html = target.read_text(encoding="utf-8")
        assert html.startswith("<!DOCTYPE html>")
        assert "武汉大学图书馆建设情况" in html
        assert "kpi-grid" in html and "118.4" in html
        assert "data-table" in html and "普通本科" in html
        assert "data-chart-option" in html
        assert "<details class=\"provenance\">" in html
        assert "DATA_D68__TSG" in html
        # Chart option embedded as attribute-escaped JSON, not raw JS code.
        assert "&quot;series&quot;" in html
        assert "data-chart-option" in html

    async def test_escapes_untrusted_text_and_cells(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        tool = ReportGenerateTool()
        sections = [
            {"heading": "<script>alert(1)</script>", "type": "text", "content": "<img onerror=1>"},
            {
                "heading": "明细",
                "type": "table",
                "columns": ["<b>x</b>"],
                "rows": [["<script>bad()</script>"]],
            },
        ]
        result = await tool.execute(
            {"title": "T", "sections": sections, "format": "html", "output_path": "r.html"}
        )
        assert result.error is None
        html = (tmp_path / "reports" / "r.html").read_text(encoding="utf-8")
        assert "<script>alert(1)</script>" not in html
        assert "<script>bad()</script>" not in html
        assert "&lt;script&gt;" in html

    async def test_text_section_renders_markdown(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        tool = ReportGenerateTool()
        content = (
            "## 小结\n"
            "结论 **重点结论** 含 `code` 和 [链接](https://example.com)。\n\n"
            "1. 第一项 **加粗**\n"
            "2. 第二项 ~~删除线~~\n\n"
            "> 引用 *斜体* 内容\n\n"
            "| 指标 | 值 |\n|---|---:|\n| **A** | 1 |\n\n"
            "```sql\nSELECT 1\n```\n"
        )
        result = await tool.execute(
            {
                "title": "T",
                "sections": [{"heading": "要点", "type": "text", "content": content}],
                "format": "html",
                "output_path": "md.html",
            }
        )
        assert result.error is None
        html = (tmp_path / "reports" / "md.html").read_text(encoding="utf-8")
        assert "**" not in html
        assert "<strong>重点结论</strong>" in html
        assert '<code class="inline-code">code</code>' in html
        assert 'href="https://example.com"' in html
        assert "<h4>小结</h4>" in html
        assert "<ol>" in html and "<li>第一项 <strong>加粗</strong></li>" in html
        assert "<del>删除线</del>" in html
        assert "<blockquote>" in html and "<em>斜体</em>" in html
        assert '<th style="text-align:left">指标</th>' in html
        assert '<th style="text-align:right">值</th>' in html
        assert '<div class="code-block">' in html and "SELECT 1" in html

    async def test_markdown_rejects_unsafe_links_and_html(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        tool = ReportGenerateTool()
        result = await tool.execute(
            {
                "title": "T",
                "sections": [
                    {
                        "heading": "x",
                        "type": "text",
                        "content": "[点我](javascript:alert(1)) **<script>x</script>**",
                    }
                ],
                "format": "html",
                "output_path": "safe.html",
            }
        )
        assert result.error is None
        html = (tmp_path / "reports" / "safe.html").read_text(encoding="utf-8")
        assert "javascript:" not in html
        assert "<script>x</script>" not in html
        assert "&lt;script&gt;x&lt;/script&gt;" in html

    async def test_lineage_only_report_still_renders(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        tool = ReportGenerateTool()
        result = await tool.execute(
            {
                "title": "溯源",
                "sections": [SECTIONS[-1]],
                "format": "html",
                "output_path": "reports/prov.html",
            }
        )
        assert result.error is None
        html = (tmp_path / "reports" / "prov.html").read_text(encoding="utf-8")
        assert "数据溯源" in html and "DATA_D68__TSG" in html


class TestCompactChartData:
    """P3-1: report_generate accepts compact chart data assembled server-side."""

    async def test_compact_chart_builds_option_and_fallback_table(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        tool = ReportGenerateTool()
        section = {
            "heading": "生均对比",
            "type": "chart",
            "data": {
                "title": "生均指标对比",
                "categories": ["纸质图书", "电子图书"],
                "series": [
                    {"name": "武汉大学", "values": [121.3, 53.9]},
                    {"name": "样本均值", "values": [114.3, 110.2]},
                ],
                "y_axis_name": "册/人",
            },
        }
        result = await tool.execute(
            {
                "title": "高校报告",
                "sections": [section],
                "format": "html",
                "output_path": "reports/compact.html",
            }
        )
        assert result.error is None
        html = (tmp_path / "reports" / "compact.html").read_text(encoding="utf-8")
        assert "data-chart-option" in html
        assert "&quot;categories&quot;" not in html  # raw compact payload not emitted
        assert "&quot;series&quot;" in html
        # Two series with server-filled colors/labels and a fallback data table.
        assert html.count("&quot;name&quot;: &quot;武汉大学&quot;") == 1
        assert '&quot;type&quot;: &quot;bar&quot;' in html
        assert "查看图表数据" in html and "121.3" in html

    async def test_compact_chart_in_markdown_report(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        tool = ReportGenerateTool()
        result = await tool.execute(
            {
                "title": "溯源",
                "sections": [
                    {
                        "heading": "资源结构",
                        "type": "chart",
                        "data": {
                            "categories": ["图书"],
                            "series": [{"name": "册数", "values": [689]}],
                            "type": "bar",
                        },
                    }
                ],
                "format": "markdown",
                "output_path": "compact.md",
            }
        )
        assert result.error is None
        md = (tmp_path / "reports" / "compact.md").read_text(encoding="utf-8")
        assert "```echarts" in md and '"categories"' not in md.split("```echarts")[1]
        assert "689" in md


class TestMarkdownReport:
    async def test_markdown_renders_sections_and_echarts(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        tool = ReportGenerateTool()
        result = await tool.execute(
            {
                "title": "溯源记录",
                "sections": SECTIONS,
                "format": "markdown",
                "output_path": "lib.md",
            }
        )
        assert result.error is None
        md = (tmp_path / "reports" / "lib.md").read_text(encoding="utf-8")
        assert md.startswith("# 溯源记录")
        assert "| 指标 | 数值 | 说明 |" in md
        assert "```echarts" in md
        assert "DATA_D68__TSG" in md

    async def test_legacy_text_section_unchanged(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        tool = ReportGenerateTool()
        result = await tool.execute(
            {
                "title": "Legacy",
                "sections": [{"heading": "结论", "content": "一段文字"}],
                "format": "markdown",
                "output_path": "legacy.md",
            }
        )
        assert result.error is None
        md = (tmp_path / "reports" / "legacy.md").read_text(encoding="utf-8")
        assert md == "# Legacy\n\n## 结论\n\n一段文字\n"
