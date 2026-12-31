"""Per-agent data subsystem wiring: connections + catalog + executor.

Built once from ``Settings`` during agent initialization and shared by the
database tools. Tools receive it (possibly None when initialization failed)
so a broken catalog path never prevents the agent itself from starting.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dawu_agent.context.embeddings import provider_from_settings
from dawu_agent.data.budget import DataBudget
from dawu_agent.data.catalog import DataCatalog
from dawu_agent.data.connections import ConnectionManager
from dawu_agent.data.entities import EntityResolver
from dawu_agent.data.executor import ReadOnlyExecutor
from dawu_agent.data.knowledge import KnowledgeBase
from dawu_agent.data.recipes import RecipeStore
from dawu_agent.data.semantic_store import SemanticStore

if TYPE_CHECKING:
    from dawu_agent.config.loader import Settings


@dataclass
class DataSubsystem:
    """Shared data-access stack for the database tools."""

    manager: ConnectionManager
    catalog: DataCatalog
    executor: ReadOnlyExecutor
    # YAML metric definitions (source of truth, mirrored into the catalog).
    semantic: SemanticStore
    # Lexical retrieval over knowledge/<source>/ documents.
    knowledge: KnowledgeBase
    # Survey parameters (used by survey_datasource / profile_column).
    base_dir: Path = Path("data_catalog")
    sample_rows: int = 5000
    # Local credential store for runtime-added sources (sources.json, gitignored).
    sources_store_path: Path = Path("data_catalog/sources.json")
    # Optional LLM client for intent parsing / SQL generation inside the analyst
    # (链路 B); set by the agent after construction so tools share one client.
    llm: Any = None
    # 实体映射解析器（P4-1）：把问句里的实体名解析为业务编码。
    entity_resolver: Any = None
    # 参数化 SQL 配方仓库（P4-3）：经验复用的存档。
    recipe_store: Any = None

    @classmethod
    def from_settings(cls, settings: Settings) -> DataSubsystem:
        data_config = settings.data
        manager = ConnectionManager()
        manager.load_from_config(data_config)
        store_path = Path(data_config.catalog_path).parent / "sources.json"
        # Runtime sources survive restarts via sources.json; config wins on clash.
        manager.load_from_store(store_path)
        catalog = DataCatalog(data_config.catalog_path)
        executor = ReadOnlyExecutor(
            manager,
            catalog=catalog,
            inline_max_rows=data_config.inline_max_rows,
            results_dir=data_config.results_dir,
            mask_pii=data_config.mask_pii,
            budget=DataBudget(
                max_queries=data_config.max_queries_per_session,
                max_rows=data_config.max_rows_per_session,
                max_ms=data_config.max_query_ms_per_session,
            ),
        )
        semantic = SemanticStore(data_config.semantic_dir)
        # YAML is the source of truth for metric semantics; mirror it into the
        # catalog so search/lookup tools see the same definitions every start.
        semantic.sync_to_catalog(catalog)
        base_dir = Path(data_config.catalog_path).parent
        entities_dir = Path(
            getattr(data_config, "entities_dir", "")
            or (Path(data_config.semantic_dir) / "entities")
        )
        recipes_dir = Path(getattr(data_config, "recipes_dir", "") or (base_dir / "recipes"))
        return cls(
            manager=manager,
            catalog=catalog,
            executor=executor,
            semantic=semantic,
            knowledge=KnowledgeBase(
                data_config.knowledge_dir, embedder=provider_from_settings(settings.llm.default)
            ),
            # Archived data maps live next to the catalog DB
            # (data_catalog/catalog.db -> data_catalog/<source>/data_map.md).
            base_dir=base_dir,
            sample_rows=data_config.survey_sample_rows,
            sources_store_path=store_path,
            entity_resolver=EntityResolver(executor, entities_dir),
            recipe_store=RecipeStore(recipes_dir),
        )

    def reload_sources(self, settings: Settings) -> None:
        """Re-register configured sources (after a config change or db_connect)."""
        self.manager.load_from_config(settings.data)
