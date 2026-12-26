"""Tests for the knowledge base: chunking, scoping, ranking, caching, rendering."""

from __future__ import annotations

import os
import time

from dawu_agent.data.knowledge import KnowledgeBase, chunk_document, tokenize


def _write(path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class TestChunking:
    def test_headings_become_title_path_and_paragraphs_split(self):
        text = (
            "# 指标口径\n"
            "## GMV\n"
            "GMV 只统计已支付订单，退款订单不计入。\n"
            "\n"
            "### 退款\n"
            "退款按支付时间归属。\n"
            "\n"
            "无标题段落\n"
        )
        chunks = chunk_document(text, source="shop", file="rules.md")
        titles = ["指标口径 › GMV", "指标口径 › GMV › 退款"]
        assert [c.title for c in chunks] == [*titles, titles[1]]
        assert chunks[0].text == "GMV 只统计已支付订单，退款订单不计入。"
        assert chunks[0].line == 3
        assert chunks[1].ref == "rules.md › 指标口径 › GMV › 退款"
        # The trailing paragraph after the last heading is a separate chunk in that section.
        assert chunks[2].text == "无标题段落"

    def test_overlong_paragraph_is_cut_under_limit(self):
        body = " ".join(f"word{i}" for i in range(400))
        chunks = chunk_document(body, "shop", "big.md")
        assert len(chunks) > 1
        assert all(len(c.text) <= 800 for c in chunks)
        assert " ".join(c.text for c in chunks).replace("\n", " ") == body

    def test_tokenize_is_cjk_aware(self):
        tokens = tokenize("GMV 口径 SUM")
        assert "gmv" in tokens and "sum" in tokens
        assert "口径" in tokens  # CJK bigram


class TestKnowledgeBase:
    def test_search_scopes_shared_plus_source_and_ranks_by_coverage(self, tmp_path):
        _write(
            tmp_path / "shared" / "glossary.md",
            "# 术语\nGMV 口径：成交总额，只含已支付订单。\n\n转化率：下单用户 / 访问用户。\n",
        )
        _write(
            tmp_path / "shop" / "rules.md",
            "# 退款规则\n退款订单不计入 GMV，按支付时间归属。\n",
        )
        _write(tmp_path / "crm" / "rules.md", "# 客户\n客户等级按近 90 天消费计算。\n")

        kb = KnowledgeBase(tmp_path)
        assert kb.sources() == ["crm", "shop"]

        hits = kb.search("GMV 的口径", source="shop")
        refs = [h["ref"] for h in hits]
        assert refs[0] == "glossary.md › 术语"  # both GMV and 口径 → highest coverage
        assert "rules.md › 退款规则" in refs
        assert not any("客户" in r for r in refs)  # crm docs are invisible to shop

        everything = kb.search("客户等级")
        assert everything and everything[0]["source"] == "crm"

        assert kb.search("口径", source="nope")  # shared still applies
        assert kb.search("", source="shop") == []
        assert KnowledgeBase(tmp_path / "missing").chunks() == []

    def test_cache_invalidates_on_file_change(self, tmp_path):
        path = tmp_path / "shop" / "rules.md"
        _write(path, "# 规则\n原始内容\n")
        kb = KnowledgeBase(tmp_path)
        assert len(kb.chunks("shop")) == 1

        _write(path, "# 规则\n原始内容\n\n新增段落\n")
        future = time.time() + 5
        os.utime(path, (future, future))  # same-size writes need an mtime bump
        assert len(kb.chunks("shop")) == 2
        assert kb.search("新增段落", source="shop")[0]["text"] == "新增段落"

    def test_render_trims_to_budget_and_cites_refs(self, tmp_path):
        _write(
            tmp_path / "shop" / "rules.md",
            "# 退款\n" + "退款规则说明。" * 40 + "\n\n# 其他\n" + "无关内容。" * 40 + "\n",
        )
        kb = KnowledgeBase(tmp_path)
        block = kb.render("退款规则", source="shop", top_k=2, max_chars=120)
        assert block.startswith("【rules.md › 退款】")
        assert len(block) <= 120
        assert kb.render("完全不相关的话题xyz", source="shop") == ""

    def test_failing_embedder_degrades_to_lexical_search(self, tmp_path):
        _write(tmp_path / "shop" / "rules.md", "# 退款规则\n退款订单不计入 GMV。\n")

        class Broken:
            calls = 0

            def embed(self, texts):
                Broken.calls += 1
                raise RuntimeError("404 Not Found /embeddings")

        kb = KnowledgeBase(tmp_path, embedder=Broken())
        hits = kb.search("退款规则", source="shop")
        assert hits and "退款订单不计入" in hits[0]["text"]
        kb.search("GMV", source="shop")
        assert Broken.calls == 1  # provider dropped after the first failure
