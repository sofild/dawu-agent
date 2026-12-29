"""File-discovery and download-whitelist helpers shared by the web server."""

from __future__ import annotations

import base64
import csv
import io
import re
from pathlib import Path
from typing import Any

DOWNLOAD_ROOT_NAMES = ("reports", "workspace", "sessions")

PREVIEW_MAX_BYTES = 512_000
PREVIEW_MAX_ROWS = 200
PREVIEW_MAX_IMAGE_BYTES = 20 * 1024 * 1024

PREVIEW_MARKDOWN_SUFFIXES = {".md", ".markdown"}
PREVIEW_CSV_SUFFIXES = {".csv", ".tsv"}
PREVIEW_JSON_SUFFIXES = {".json"}
PREVIEW_TEXT_SUFFIXES = {
    ".txt",
    ".text",
    ".log",
    ".jsonl",
    ".yml",
    ".yaml",
    ".toml",
    ".ini",
    ".cfg",
    ".conf",
    ".py",
    ".js",
    ".ts",
    ".css",
    ".xml",
    ".sql",
    ".sh",
    ".bat",
    ".ps1",
    ".r",
    ".java",
    ".go",
}
PREVIEW_HTML_SUFFIXES = {".html", ".htm"}
PREVIEW_IMAGE_MIMES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}

_FILE_PATH_RE = re.compile(
    r"(?:saved to|saved as|written to|report saved to|chart saved to"
    r"|file written successfully)\s*[:：]\s*(.+?)(?:\n|$)",
    re.IGNORECASE,
)


def _read_text_limited(target: Path, max_bytes: int) -> str:
    with target.open("rb") as handle:
        raw = handle.read(max_bytes + 1)
    text = raw[:max_bytes].decode("utf-8", errors="replace")
    return text.lstrip("\ufeff")


def _build_csv_preview(text: str, suffix: str, max_rows: int) -> dict[str, Any]:
    delimiter = "\t" if suffix == ".tsv" else ","
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    columns: list[str] = []
    rows: list[list[str]] = []
    truncated = False
    for index, row in enumerate(reader):
        if index == 0:
            columns = [str(cell) for cell in row]
            continue
        if len(rows) >= max_rows:
            truncated = True
            break
        rows.append([str(cell) for cell in row])
    return {
        "kind": "csv",
        "columns": columns,
        "rows": rows,
        "row_count": len(rows),
        "truncated": truncated,
    }


def build_file_preview(path: str, roots: list[Path]) -> dict[str, Any]:
    """Build a safe, size-limited preview payload for a whitelisted file.

    Raises ``ValueError`` for paths outside the download roots and
    ``FileNotFoundError`` for missing files.
    """
    target = Path(path.replace("\\", "/"))
    if not is_under_download_roots(target, roots):
        raise ValueError("Access denied")
    target = target.resolve()
    if not target.exists() or not target.is_file():
        raise FileNotFoundError(path)

    suffix = target.suffix.lower()
    size = target.stat().st_size
    meta: dict[str, Any] = {
        "path": normalize_path(path),
        "name": target.name,
        "suffix": suffix.lstrip("."),
        "size": size,
    }
    unsupported = {**meta, "kind": "binary", "reason": "该文件类型暂不支持在线预览，请下载查看"}

    if suffix in PREVIEW_IMAGE_MIMES:
        if size > PREVIEW_MAX_IMAGE_BYTES:
            return {**meta, "kind": "binary", "reason": "图片体积过大，请下载查看"}
        encoded = base64.b64encode(target.read_bytes()).decode("ascii")
        return {
            **meta,
            "kind": "image",
            "mime": PREVIEW_IMAGE_MIMES[suffix],
            "data_url": f"data:{PREVIEW_IMAGE_MIMES[suffix]};base64,{encoded}",
        }

    supported = (
        suffix in PREVIEW_MARKDOWN_SUFFIXES
        or suffix in PREVIEW_CSV_SUFFIXES
        or suffix in PREVIEW_JSON_SUFFIXES
        or suffix in PREVIEW_TEXT_SUFFIXES
        or suffix in PREVIEW_HTML_SUFFIXES
    )
    if not supported:
        return unsupported

    truncated = size > PREVIEW_MAX_BYTES
    text = _read_text_limited(target, PREVIEW_MAX_BYTES) if size else ""

    if suffix in PREVIEW_MARKDOWN_SUFFIXES:
        return {**meta, "kind": "markdown", "content": text, "truncated": truncated}
    if suffix in PREVIEW_HTML_SUFFIXES:
        # Rendered in a sandboxed iframe by the workbench; source comes back as-is.
        return {**meta, "kind": "html", "content": text, "truncated": truncated}
    if suffix in PREVIEW_CSV_SUFFIXES:
        if "\x00" in text[:1000]:
            return {**meta, "kind": "binary", "reason": "文件包含二进制内容，请下载查看"}
        preview = _build_csv_preview(text, suffix, PREVIEW_MAX_ROWS)
        return {**meta, **preview, "truncated": truncated or preview["truncated"]}
    if suffix in PREVIEW_JSON_SUFFIXES:
        return {**meta, "kind": "json", "content": text, "truncated": truncated}
    if suffix == ".jsonl":
        lines = [line for line in text.splitlines() if line.strip()][:PREVIEW_MAX_ROWS]
        return {
            **meta,
            "kind": "jsonl",
            "lines": lines,
            "truncated": truncated or len(lines) >= PREVIEW_MAX_ROWS,
        }
    if "\x00" in text[:1000]:
        return {**meta, "kind": "binary", "reason": "文件包含二进制内容，请下载查看"}
    return {
        **meta,
        "kind": "text",
        "content": text,
        "language": suffix.lstrip(".") or "text",
        "truncated": truncated,
    }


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
