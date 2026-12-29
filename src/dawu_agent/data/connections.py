"""External data-source connection management.

One entry per configured ``data.sources`` item (or added at runtime through the
``db_connect`` tool). Engines are cached per source name. Credentials stay in
the SQLAlchemy URL — which is resolved from ``${ENV}`` interpolation at config
load time — and are never persisted into the catalog: only a masked URL is.
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine, make_url

from dawu_agent.config.loader import DataConfig, DataSourceConfig
from dawu_agent.data.dialects import DialectAdapter, get_adapter


class DataSourceError(RuntimeError):
    """Raised for unknown sources, unreachable databases or bad URLs."""


def mask_url(url: str) -> str:
    """Render a SQLAlchemy URL with its password hidden (safe for logs/catalog)."""
    try:
        return str(make_url(url).render_as_string(hide_password=True))
    except Exception:
        return "<invalid-url>"


class ConnectionManager:
    """Registry of data sources with cached, read-only-enforced engines."""

    def __init__(self) -> None:
        self._sources: dict[str, DataSourceConfig] = {}
        self._engines: dict[str, Engine] = {}

    # ── Source registration ────────────────────────────────────────────

    def load_from_config(self, config: DataConfig) -> int:
        """Register every configured source; returns the number added."""
        for source in config.sources:
            self.add_source(source)
        return len(config.sources)

    def load_from_store(self, path: Path) -> int:
        """Register sources persisted by earlier ``db_connect`` calls.

        Config-declared sources win over the store when both define the same
        name (so an operator can override a runtime-added source in YAML).
        Returns the number of sources added from the store.
        """
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return 0
        entries = payload.get("sources", []) if isinstance(payload, dict) else payload
        added = 0
        for entry in entries or []:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name", "")).strip()
            url = str(entry.get("url", "")).strip()
            if not name or not url or name in self._sources:
                continue
            raw_schemas = entry.get("include_schemas") or []
            self.add_source(
                DataSourceConfig(
                    name=name,
                    url=url,
                    description=str(entry.get("description", "")),
                    read_only=bool(entry.get("read_only", True)),
                    include_schemas=[str(s) for s in raw_schemas if str(s).strip()],
                )
            )
            added += 1
        return added

    def persist_sources(self, path: Path) -> None:
        """Write every registered source (including its URL) to ``path``.

        The file is a local, credential-bearing store (excluded from git);
        the catalog SQLite only ever gets the masked URL.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "sources": [
                {
                    "name": s.name,
                    "url": s.url,
                    "description": s.description,
                    "read_only": s.read_only,
                    "include_schemas": list(s.include_schemas),
                }
                for s in self._sources.values()
            ]
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        with contextlib.suppress(OSError):
            os.chmod(path, 0o600)

    def add_source(self, config: DataSourceConfig) -> None:
        self._sources[config.name] = config
        self._engines.pop(config.name, None)

    def remove_source(self, name: str) -> None:
        """Drop a source from the in-memory registry (rollback on failed connect)."""
        self._sources.pop(name, None)
        engine = self._engines.pop(name, None)
        if engine is not None:
            engine.dispose()

    def get_source(self, name: str) -> DataSourceConfig:
        try:
            return self._sources[name]
        except KeyError as e:
            raise DataSourceError(
                f"Unknown data source '{name}'. Known: {sorted(self._sources)} "
                f"(configure under data.sources or call db_connect first)."
            ) from e

    def list_sources(self) -> list[dict[str, Any]]:
        return [
            {
                "name": s.name,
                "url": mask_url(s.url),
                "description": s.description,
                "read_only": s.read_only,
                "dialect": dialect_of(s.url),
                "include_schemas": list(s.include_schemas),
            }
            for s in self._sources.values()
        ]

    # ── Engines ────────────────────────────────────────────────────────

    def get_engine(self, name: str, read_only: bool | None = None) -> Engine:
        """Return a cached engine for ``name``, enforcing read-only when requested."""
        source = self.get_source(name)
        if name in self._engines:
            return self._engines[name]
        if not source.url:
            raise DataSourceError(f"Data source '{name}' has no url configured.")
        engine = self._build_engine(source, source.read_only if read_only is None else read_only)
        self._engines[name] = engine
        return engine

    def _build_engine(self, source: DataSourceConfig, read_only: bool) -> Engine:
        adapter = get_adapter(dialect_of(source.url))
        connect_args: dict[str, Any] = {}
        if read_only:
            try:
                connect_args.update(adapter.read_only_connect_args(make_url(source.url)))
            except Exception:
                connect_args = {}
        engine = create_engine(source.url, pool_pre_ping=True, connect_args=connect_args)

        if read_only:
            # Per-connection hook (e.g. SQLite PRAGMA query_only). Registered on
            # this engine only, so the catalog's own SQLite connections stay writable.
            event.listen(engine, "connect", lambda dbapi_conn, _rec: adapter.on_connect(dbapi_conn))
        return engine

    def test_connection(self, name: str) -> tuple[bool, str]:
        """Try a trivial query; returns (ok, detail)."""
        try:
            engine = self.get_engine(name)
            with engine.connect() as conn:
                conn.exec_driver_sql("SELECT 1")
            return True, "connection ok"
        except Exception as e:  # noqa: BLE001 - surfaced verbatim to the caller
            self._engines.pop(name, None)
            return False, f"{type(e).__name__}: {e}"

    def dispose(self) -> None:
        for engine in self._engines.values():
            engine.dispose()
        self._engines.clear()


def dialect_of(url: str) -> str:
    """Dialect name of a SQLAlchemy URL (empty string when unparsable)."""
    return DialectAdapter.dialect_of(url)
