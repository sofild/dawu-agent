"""Knowledge-base retrieval over ``knowledge/<source>/`` documents.

Documents (``*.md`` / ``*.txt``) are the second data source the agent answers
from: business rules, metric definitions, SLAs and glossaries that never live
in a database. Retrieval is lexical — CJK-aware bigram coverage, the same
tokeniser the catalog uses for verified queries — so it works offline and for
any language; an embedding provider can be layered on later without changing
the callers.

Layout::

    knowledge/
    ├── shared/        # always searched (company glossary, global rules)
    └── <source>/      # documents scoped to one data source

Chunks are paragraph-sized and carry their heading path as ``title`` so the
model can cite ``file › heading``. Files are re-read only when mtime/size
changes, so repeated searches within one process cost nothing.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dawu_agent.context.embeddings import EmbeddingProvider, cosine

logger = logging.getLogger(__name__)

SHARED_SOURCE = "shared"
_CHUNK_CHARS = 800
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_DOC_SUFFIXES = (".md", ".txt")


@dataclass
class KnowledgeChunk:
    """One retrievable passage: a paragraph under a heading path."""

    source: str
    file: str
    title: str
    text: str
    line: int

    @property
    def ref(self) -> str:
        """Human-citable location, e.g. ``glossary.md › 指标口径 › GMV``."""
        return f"{self.file} › {self.title}" if self.title else self.file

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "file": self.file,
            "title": self.title,
            "ref": self.ref,
            "line": self.line,
            "text": self.text,
        }


def tokenize(text: str) -> set[str]:
    """Whitespace words + CJK character bigrams (Chinese has no spaces)."""
    normalized = text.lower()
    tokens = set(normalized.split())
    compact = "".join(normalized.split())
    tokens.update(compact[i : i + 2] for i in range(len(compact) - 1))
    return tokens


def chunk_document(text: str, source: str, file: str) -> list[KnowledgeChunk]:
    """Split a document on blank lines; markdown headings become the title path."""
    chunks: list[KnowledgeChunk] = []
    headings: list[str] = []
    buffer: list[str] = []
    buffer_line = 1

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            title = " › ".join(headings)
            for piece in _split_long(body):
                chunks.append(KnowledgeChunk(source, file, title, piece, buffer_line))
        buffer.clear()

    for lineno, raw in enumerate(text.splitlines(), start=1):
        match = _HEADING.match(raw)
        if match:
            flush()
            level = len(match.group(1))
            headings[:] = headings[: level - 1]
            headings.append(match.group(2))
            continue
        if not raw.strip():
            flush()
            continue
        if not buffer:
            buffer_line = lineno
        buffer.append(raw)
    flush()
    return chunks


def _split_long(body: str, limit: int = _CHUNK_CHARS) -> list[str]:
    """Keep chunks under ``limit`` chars: pack lines, cut over-long lines at word bounds."""
    if len(body) <= limit:
        return [body]
    pieces: list[str] = []
    current = ""
    for line in body.splitlines():
        while len(line) > limit:
            if current:
                pieces.append(current)
                current = ""
            cut = line.rfind(" ", 0, limit)
            if cut <= 0:  # no whitespace inside the window: hard cut
                cut = limit
            pieces.append(line[:cut].rstrip())
            line = line[cut:].lstrip()
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) > limit:
            pieces.append(current)
            current = line
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


class KnowledgeBase:
    """Chunked lexical index over the knowledge directory, with an mtime cache.

    With an ``embedder`` the lexical coverage score is blended with cosine
    similarity, so a question phrased differently from the document still finds
    the right paragraph.
    """

    def __init__(self, knowledge_dir: str | Path, embedder: EmbeddingProvider | None = None):
        self.root = Path(knowledge_dir)
        self.embedder = embedder
        self._cache: dict[Path, tuple[float, int, list[KnowledgeChunk]]] = {}
        self._vectors: dict[tuple[str, int], list[float]] = {}
        # Flipped by the first provider failure; retrieval then stays lexical.
        self._embedder_broken = False

    def sources(self) -> list[str]:
        """Source names that have a knowledge directory (``shared`` excluded)."""
        if not self.root.is_dir():
            return []
        return sorted(
            p.name for p in self.root.iterdir() if p.is_dir() and p.name != SHARED_SOURCE
        )

    def chunks(self, source: str = "") -> list[KnowledgeChunk]:
        """Chunks visible to ``source`` (shared + its own); everything when empty."""
        if not self.root.is_dir():
            return []
        if source:
            directories = [self.root / SHARED_SOURCE, self.root / source]
        else:
            directories = sorted(p for p in self.root.iterdir() if p.is_dir())
        out: list[KnowledgeChunk] = []
        for directory in directories:
            if not directory.is_dir():
                continue
            files: list[Path] = []
            for suffix in _DOC_SUFFIXES:
                files.extend(sorted(directory.glob(f"*{suffix}")))
            for path in files:
                out.extend(self._file_chunks(path, directory.name))
        return out

    def search(self, query: str, source: str = "", top_k: int = 5) -> list[dict[str, Any]]:
        """Rank chunks by query-token coverage (CJK-aware), best first.

        Coverage is measured against the *query* so a long document does not
        outrank a focused paragraph merely by containing more words; ties go
        to the shorter chunk. With an embedder the score becomes
        ``0.5 × coverage + 0.5 × cos(query, chunk)`` and chunks with no lexical
        overlap can still qualify.
        """
        target = tokenize(query)
        if not target:
            return []
        query_vector = self._embed_query(query)
        scored: list[tuple[float, int, KnowledgeChunk]] = []
        for chunk in self.chunks(source):
            coverage = len(target & tokenize(chunk.title + "\n" + chunk.text)) / len(target)
            score = coverage
            vector = self._vector(chunk) if query_vector is not None else None
            if vector is not None:
                score = 0.5 * coverage + 0.5 * max(cosine(query_vector, vector), 0.0)
            if score > (0.15 if vector is not None else 0):
                scored.append((score, len(chunk.text), chunk))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            {**chunk.to_dict(), "score": round(score, 3)}
            for score, _length, chunk in scored[:top_k]
        ]

    def _embed_query(self, query: str) -> list[float] | None:
        """Embed the query, or None when embeddings are off or the provider fails.

        Embeddings are best-effort: a gateway without an ``/embeddings`` route
        (DeepSeek, for example) must degrade to lexical retrieval, not raise
        out of the tool that called us. The provider is dropped for the rest
        of this process after the first failure.
        """
        if self.embedder is None or self._embedder_broken:
            return None
        try:
            return self.embedder.embed([query])[0]
        except Exception as e:  # noqa: BLE001 - any provider error means "no vectors"
            self._embedder_broken = True
            logger.warning("knowledge.embeddings_unavailable error=%s", e)
            return None

    def _vector(self, chunk: KnowledgeChunk) -> list[float] | None:
        key = (chunk.file, chunk.line)
        if key not in self._vectors:
            vector = self._embed_query(chunk.title + "\n" + chunk.text)
            if vector is None:
                return None
            self._vectors[key] = vector
        return self._vectors[key]

    def render(self, query: str, source: str = "", top_k: int = 3, max_chars: int = 1500) -> str:
        """Context block of the top chunks for injection into the LLM prompt."""
        hits = self.search(query, source=source, top_k=top_k)
        blocks: list[str] = []
        used = 0
        for hit in hits:
            block = f"【{hit['ref']}】\n{hit['text'].strip()}"
            if used + len(block) > max_chars:
                if not blocks:
                    blocks.append(block[:max_chars])
                break
            blocks.append(block)
            used += len(block)
        return "\n\n".join(blocks)

    # ── Helpers ────────────────────────────────────────────────────────

    def _file_chunks(self, path: Path, source: str) -> list[KnowledgeChunk]:
        try:
            stat = path.stat()
        except OSError:
            return []
        fingerprint = (stat.st_mtime, stat.st_size)
        cached = self._cache.get(path)
        if cached and cached[:2] == fingerprint:
            return cached[2]
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return []
        chunks = chunk_document(text, source, path.name)
        self._cache[path] = (stat.st_mtime, stat.st_size, chunks)
        return chunks
