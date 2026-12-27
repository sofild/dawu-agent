"""File-discovery and download-whitelist helpers shared by the web server."""

from __future__ import annotations

import re
from pathlib import Path

DOWNLOAD_ROOT_NAMES = ("reports", "workspace", "sessions")

_FILE_PATH_RE = re.compile(
    r"(?:saved to|saved as|written to|report saved to|chart saved to"
    r"|file written successfully)\s*[:：]\s*(.+?)(?:\n|$)",
    re.IGNORECASE,
)


def normalize_path(path: str) -> str:
    return path.replace("\\", "/")


def get_download_roots(project_root: Path) -> list[Path]:
    roots: list[Path] = []
    for name in DOWNLOAD_ROOT_NAMES:
        candidate = project_root / name
        if candidate.exists():
            roots.append(candidate.resolve())
    return roots


def is_under_download_roots(target: Path, roots: list[Path]) -> bool:
    resolved = target.resolve()
    for root in roots:
        try:
            resolved.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def extract_file_paths(text: str, project_root: Path) -> list[str]:
    """Extract file paths from tool result text and make them project-relative."""
    paths: list[str] = []
    for match in _FILE_PATH_RE.finditer(text):
        path = match.group(1).strip().strip("'\"`")
        if not path:
            continue
        path = normalize_path(path)
        candidate = Path(path)
        if candidate.is_absolute():
            try:
                rel = candidate.resolve().relative_to(project_root.resolve())
                path = normalize_path(str(rel))
            except ValueError:
                # Outside the project root; keep as-is and let the security check filter it.
                pass
        paths.append(path)
    return paths


def scan_new_files(
    roots: list[Path], session_start: float, seen: set[str], project_root: Path
) -> list[dict[str, str]]:
    """Scan allowed directories for files newer than session_start."""
    new_files: list[dict[str, str]] = []
    for root in roots:
        if not root.exists():
            continue
        for f in root.rglob("*"):
            if not f.is_file():
                continue
            try:
                mtime = f.stat().st_mtime
            except OSError:
                continue
            key = str(f.resolve())
            if mtime > session_start and key not in seen:
                seen.add(key)
                try:
                    rel = f.resolve().relative_to(project_root.resolve())
                    path_str = normalize_path(str(rel))
                except ValueError:
                    path_str = normalize_path(str(f))
                new_files.append({"path": path_str, "name": f.name})
    return new_files
