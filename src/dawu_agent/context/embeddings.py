"""Embedding providers (P5): semantic vectors for memory retrieval.

The default :class:`HashEmbeddingProvider` is the historical deterministic
hash vector — no network, no model, but also no semantics. When the LLM profile
points at an OpenAI-compatible gateway, :func:`provider_from_settings` returns
an :class:`HttpEmbeddingProvider` so memories are retrieved by meaning instead
of by hash collisions. Dimensions must stay stable for a given ChromaDB
collection, so the provider is fixed at :class:`MemoryManager` construction.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Any, Protocol

from dawu_agent.config.loader import ModelProfile

HASH_DIM = 384


class EmbeddingProvider(Protocol):
    """Anything that can turn texts into fixed-size vectors."""

    model: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...  # pragma: no cover


class HashEmbeddingProvider:
    """Deterministic hash vectors (no dependencies, no semantics)."""

    model = "hash-384"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [_hash_vector(text) for text in texts]


def _hash_vector(text: str) -> list[float]:
    hash_bytes = hashlib.sha256(text.encode()).digest()
    vector = [((hash_bytes[i % 32] + i * 7) % 256 - 128) / 128.0 for i in range(HASH_DIM)]
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm > 0 else vector


class HttpEmbeddingProvider:
    """OpenAI-compatible ``POST {base_url}/embeddings`` (also serves local gateways)."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        import httpx

        response = httpx.post(
            f"{self.base_url}/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "input": list(texts)},
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload: dict[str, Any] = response.json()
        items = sorted(payload["data"], key=lambda item: item.get("index", 0))
        vectors = [[float(x) for x in item["embedding"]] for item in items]
        if len(vectors) != len(texts):
            raise ValueError(f"embedding count mismatch: {len(vectors)} != {len(texts)}")
        return vectors


def provider_from_settings(
    profile: ModelProfile | None, embedding_model: str = ""
) -> EmbeddingProvider:
    """HTTP embeddings when the profile has a gateway; hash vectors otherwise."""
    if profile is None or not profile.api_key or not profile.base_url:
        return HashEmbeddingProvider()
    model = embedding_model or getattr(profile, "embedding_model", "") or "text-embedding-3-small"
    return HttpEmbeddingProvider(profile.base_url, profile.api_key, model, profile.timeout_seconds)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0
