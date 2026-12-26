"""Data subsystem: external data-source access, schema survey and asset catalog.

Implements the two blueprint pipelines on top of the generic agent core:

- Offline survey (链路 A): connect → extract structure → profile → infer
  relationships → semantic completion → archive into the catalog, so every
  later question reuses the archived context instead of re-exploring DDL.
- Online retrieval (链路 B): parse intent → check availability → plan →
  guarded read-only execution → deliver with lineage (added in P3).

Design rules (see AGENTS.md and the blueprint):

- Read-only is enforced three times: at the connection level, by
  :mod:`dawu_agent.data.sqlguard` (single SELECT whitelist) and by the
  executor (row caps / spill-to-disk). Prompt text is never a security layer.
- No business-specific table/column names appear anywhere in this package;
  semantics come from the catalog and the semantic layer at runtime.
- New database engines are added under :mod:`dawu_agent.data.dialects` and
  registered in ``DIALECT_REGISTRY`` — upper layers never branch on engines.
"""

from __future__ import annotations
