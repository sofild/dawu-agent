"""YAML semantic layer: metric definitions humans can read, edit and version.

One file per metric under ``<semantic_dir>/metrics/<name>.yaml``. The store is
the source of truth for metric semantics; :meth:`SemanticStore.sync_to_catalog`
mirrors it into the catalog's ``metrics`` table for retrieval, and
:meth:`SemanticStore.resolve` performs alias→metric resolution (unique hits
resolve automatically, ambiguous ones are surfaced to the caller).

Metric YAML schema::

    name: gmv
    display_name: GMV
    source: shop
    aliases: [成交额, 销售额]
    expression: SUM(orders.amount)
    filters: ["orders.status = 'paid'"]
    dimensions: [orders.region, orders.created_at]
    grain: order
    owner: data-team
    version: 1
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from dawu_agent.data.catalog import DataCatalog


class MetricValidationError(ValueError):
    """A metric YAML file violates the schema."""


@dataclass
class MetricDefinition:
    """One metric's semantic definition."""

    name: str
    display_name: str = ""
    expression: str = ""
    source: str = ""
    aliases: list[str] = field(default_factory=list)
    filters: list[str] = field(default_factory=list)
    dimensions: list[str] = field(default_factory=list)
    grain: str = ""
    owner: str = ""
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "display_name": self.display_name,
            "source": self.source,
            "aliases": self.aliases,
            "expression": self.expression,
            "filters": self.filters,
            "dimensions": self.dimensions,
            "grain": self.grain,
            "owner": self.owner,
            "version": self.version,
        }


class SemanticStore:
    """Read/write metric YAML files and keep the catalog in sync."""

    def __init__(self, semantic_dir: str | Path) -> None:
        self.metrics_dir = Path(semantic_dir) / "metrics"
        self.metrics_dir.mkdir(parents=True, exist_ok=True)

    # ── CRUD ──────────────────────────────────────────────────────────

    def load_metric(self, name: str) -> MetricDefinition:
        path = self._path(name)
        if not path.exists():
            raise FileNotFoundError(f"metric '{name}' not found under {self.metrics_dir}")
        return self._parse(path.read_text(encoding="utf-8"), source=str(path))

    def load_metrics(self) -> list[MetricDefinition]:
        metrics: list[MetricDefinition] = []
        for path in sorted(self.metrics_dir.glob("*.yaml")):
            try:
                metrics.append(self._parse(path.read_text(encoding="utf-8"), source=str(path)))
            except (MetricValidationError, yaml.YAMLError):
                continue  # a broken file must not take the whole store down
        return metrics

    def save_metric(self, metric: MetricDefinition) -> Path:
        name = metric.name.strip()
        expression = metric.expression.strip()
        if not name or not expression:
            raise MetricValidationError(
                f"metric '{name or '?'}': 'name' and 'expression' are required"
            )
        metric.name = name
        metric.expression = expression
        path = self._path(name)
        path.write_text(
            yaml.safe_dump(metric.to_dict(), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        return path

    def delete_metric(self, name: str) -> bool:
        path = self._path(name)
        if path.exists():
            path.unlink()
            return True
        return False

    # ── Resolution & sync ──────────────────────────────────────────────

    def metrics_for(self, source: str = "") -> list[MetricDefinition]:
        """Metrics visible to ``source``: its own plus source-agnostic ones."""
        metrics = self.load_metrics()
        if not source:
            return metrics
        return [m for m in metrics if not m.source or m.source == source]

    def resolve(
        self, alias: str, source: str = ""
    ) -> tuple[MetricDefinition | None, list[MetricDefinition]]:
        """Alias→metric resolution: (unique_match, all_candidates).

        Unique hits return ``(metric, [metric])``; ambiguity returns
        ``(None, candidates)``; a miss returns ``(None, [])``.
        """
        needle = alias.strip().lower()
        candidates = [
            m
            for m in self.metrics_for(source)
            if needle == m.name.lower()
            or needle == m.display_name.lower()
            or needle in [a.lower() for a in m.aliases]
        ]
        if len(candidates) == 1:
            return candidates[0], candidates
        return None, candidates

    def search(self, term: str, source: str = "", limit: int = 5) -> list[MetricDefinition]:
        """Substring suggestions over name/display name/aliases (for near misses)."""
        needle = term.strip().lower()
        if not needle:
            return []
        hits = []
        for metric in self.metrics_for(source):
            names = [metric.name.lower(), metric.display_name.lower()]
            names += [a.lower() for a in metric.aliases]
            if any(needle in name for name in names if name):
                hits.append(metric)
        return hits[:limit]

    def sync_to_catalog(self, catalog: DataCatalog) -> int:
        """Mirror every YAML metric into the catalog; returns the count synced."""
        count = 0
        for metric in self.load_metrics():
            catalog.upsert_metric(
                name=metric.name,
                display_name=metric.display_name,
                aliases=metric.aliases,
                expression=metric.expression,
                filters=metric.filters,
                dimensions=metric.dimensions,
                grain=metric.grain,
                owner=metric.owner,
                version=metric.version,
                source_name=metric.source,
                source_yaml=f"metrics/{metric.name}.yaml",
            )
            count += 1
        return count

    # ── Helpers ────────────────────────────────────────────────────────

    def _path(self, name: str) -> Path:
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
        return self.metrics_dir / f"{safe}.yaml"

    @staticmethod
    def _parse(text: str, source: str) -> MetricDefinition:
        try:
            data = yaml.safe_load(text) or {}
        except yaml.YAMLError as e:
            raise MetricValidationError(f"{source}: invalid YAML ({e})") from e
        if not isinstance(data, dict):
            raise MetricValidationError(f"{source}: expected a mapping")
        name = str(data.get("name", "")).strip()
        expression = str(data.get("expression", "")).strip()
        if not name or not expression:
            raise MetricValidationError(f"{source}: 'name' and 'expression' are required")
        return MetricDefinition(
            name=name,
            display_name=str(data.get("display_name", "")),
            source=str(data.get("source", "")),
            aliases=[str(a) for a in data.get("aliases", []) or []],
            expression=expression,
            filters=[str(f) for f in data.get("filters", []) or []],
            dimensions=[str(d) for d in data.get("dimensions", []) or []],
            grain=str(data.get("grain", "")),
            owner=str(data.get("owner", "")),
            version=int(data.get("version", 1) or 1),
        )
