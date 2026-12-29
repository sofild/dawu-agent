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
