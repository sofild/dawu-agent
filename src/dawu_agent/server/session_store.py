"""Read-only view over Web session WAL files.

Web sessions use a ``web-`` prefix so they are isolated from CLI/test logs and
cannot escape the ``sessions/`` directory.  The event log is append-only; this
module only reads it and derives UI metadata (title, artifacts, replay events).
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dawu_agent.server.files import (
    extract_file_paths,
    get_download_roots,
    is_under_download_roots,
)

WEB_SESSION_PREFIX = "web-"
_SESSION_ID_RE = re.compile(r"^web-[A-Za-z0-9_-]{6,64}$")
_MAX_REPLAY_EVENTS = 5000


def is_valid_session_id(session_id: str) -> bool:
    return bool(session_id and _SESSION_ID_RE.fullmatch(session_id))


def _iso_mtime(path: Path) -> str:
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return ""
    return datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat(timespec="seconds")


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _read_events(path: Path, limit: int | None = None) -> tuple[list[dict[str, Any]], bool]:
    """Parse JSONL events, skipping corrupt lines.

    with ``limit`` only the newest ``limit`` events are returned; the boolean
    flags whether older events were dropped.
    """
    events: list[dict[str, Any]] = []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            raw = line.strip()
            if not raw:
                continue
            try:
                item = json.loads(raw)
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(item, dict) and isinstance(item.get("type"), str):
                events.append(item)
    if limit is not None and len(events) > limit:
        return events[-limit:], True
    return events, False


class SessionStore:
    """List, summarize and replay ``sessions/web-*.jsonl`` files."""

    def __init__(
        self,
        root: Path,
        project_root: Path,
        *,
        handoff_dir: Path | None = None,
    ) -> None:
        self.root = root
        self.project_root = project_root
        self.handoff_dir = handoff_dir or (root / "handoffs")
        self._download_roots = get_download_roots(project_root)

    def _path(self, session_id: str) -> Path | None:
        if not is_valid_session_id(session_id):
            return None
        return self.root / f"{session_id}.jsonl"

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        if not self.root.exists():
            return []
        entries: list[dict[str, Any]] = []
        for path in self.root.glob(f"{WEB_SESSION_PREFIX}*.jsonl"):
            session_id = path.stem
            if not is_valid_session_id(session_id):
                continue
            try:
                events, _ = _read_events(path)
            except OSError:
                continue
            title = ""
            first_user = ""
            message_count = 0
            for event in events:
                if event.get("type") != "user_message":
                    continue
                message_count += 1
                text = _clean_text(event.get("content"))
                if not first_user:
                    first_user = text
                if not title and text:
                    title = _truncate(text, 40)
                    break
            if not title:
                title = "新会话"
            try:
                mtime = path.stat().st_mtime
            except OSError:
                continue
            entries.append(
                {
                    "id": session_id,
                    "title": title,
                    "preview": _truncate(first_user, 120),
                    "message_count": message_count,
                    "updated_at": _iso_mtime(path),
                    "_mtime": mtime,
                }
            )
        entries.sort(key=lambda item: float(item["_mtime"]), reverse=True)
        result = entries[: max(1, int(limit))]
        for item in result:
            item.pop("_mtime", None)
        return result

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        path = self._path(session_id)
        if path is None or not path.is_file():
            return None
        events, truncated = _read_events(path, limit=_MAX_REPLAY_EVENTS)
        title = ""
        first_user = ""
        for event in events:
            if event.get("type") == "user_message":
                text = _clean_text(event.get("content"))
                if text:
                    first_user = text
                    title = _truncate(text, 40)
                    break
        artifacts: list[dict[str, str]] = []
        seen_paths: set[str] = set()
        for event in events:
            if event.get("type") != "tool_result":
                continue
            for rel_path in extract_file_paths(str(event.get("content") or ""), self.project_root):
                if rel_path in seen_paths:
                    continue
                full = (self.project_root / rel_path).resolve()
                if not is_under_download_roots(full, self._download_roots):
                    continue
                seen_paths.add(rel_path)
                artifacts.append({"path": rel_path, "name": Path(rel_path).name})
        return {
            "id": session_id,
            "title": title or "新会话",
            "preview": _truncate(first_user, 120),
            "updated_at": _iso_mtime(path),
            "events": events,
            "artifacts": artifacts,
            "truncated": truncated,
        }
