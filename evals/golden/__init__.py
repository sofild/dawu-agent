"""Golden fixtures for the ``data_qa`` suite.

``build_fixture()`` materialises :data:`SHOP_SQL` into a throw-away SQLite file
under a process-wide temp directory and returns its path; the eval runner
registers that file as the agent's only data source (``eval_shop``). Nothing
under the repository is written at eval time, so repeated runs always start
from the same known data.
"""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

GOLDEN_DIR = Path(__file__).resolve().parent
SHOP_SQL = GOLDEN_DIR / "shop_sqlite.sql"
# Documents the agent must consult for 口径 (GMV = paid only, etc.).
KNOWLEDGE_DIR = GOLDEN_DIR / "knowledge"
# Name under which the fixture is registered as a data source for the agent.
FIXTURE_SOURCE = "eval_shop"

_fixture_dir: Path | None = None
_fixture_path: Path | None = None
_fixture_seq = 0


def build_fixture(fresh: bool = False) -> Path:
    """Materialise the SQLite fixture and return its path.

    The first call builds it; later calls reuse that file. ``fresh=True``
    builds a *new* file instead of overwriting: pooled connections from an
    earlier run may still hold the old one open (Windows forbids deleting it),
    and a brand-new path sidesteps that without any cross-module teardown.
    """
    global _fixture_dir, _fixture_path, _fixture_seq
    if _fixture_dir is None:
        _fixture_dir = Path(tempfile.mkdtemp(prefix="dawu-eval-golden-"))
    if _fixture_path is not None and not fresh:
        return _fixture_path
    _fixture_seq += 1
    path = _fixture_dir / f"shop_{_fixture_seq}.db"
    conn = sqlite3.connect(path)
    try:
        conn.executescript(SHOP_SQL.read_text(encoding="utf-8"))
        conn.commit()
    finally:
        conn.close()
    _fixture_path = path
    return path
