"""PII governance (P4): mask sensitive values before rows leave the executor.

Two layers, applied to every result set:

1. **Column flags** — columns the survey marked ``pii`` (name, phone, ID …)
   are masked whatever the value.
2. **Value shape** — strings that look like a mobile number, an ID card, a
   bank card or an e-mail are masked even when the column was never flagged,
   because free-text columns routinely contain them.

Masking is deterministic and keeps one leading character so grouping and
counting stay meaningful while the raw value never reaches the model or a
spill file.
"""

from __future__ import annotations

import re
from typing import Any

MASK = "***"

_SENSITIVE_SHAPES = [
    re.compile(r"^1[3-9]\d{9}$"),  # CN mobile
    re.compile(r"^\d{15}$|^\d{17}[\dXx]$"),  # ID card
    re.compile(r"^\d{16,19}$"),  # bank card
    re.compile(r"^[\w.+-]+@[\w-]+\.[\w.]+$"),  # e-mail
]


def mask_value(value: Any) -> Any:
    """``张三丰`` → ``张***``; None and numbers that are not sensitive pass through."""
    if value is None:
        return None
    text = str(value)
    head = text[:1]
    return f"{head}{MASK}"


def looks_sensitive(value: Any) -> bool:
    return isinstance(value, str) and any(p.match(value.strip()) for p in _SENSITIVE_SHAPES)


def mask_rows(
    rows: list[dict[str, Any]], pii_columns: set[str]
) -> tuple[list[dict[str, Any]], list[str]]:
    """Return masked copies of ``rows`` plus the column names that were masked."""
    if not rows:
        return rows, []
    masked: list[dict[str, Any]] = []
    touched: set[str] = set()
    for row in rows:
        out: dict[str, Any] = {}
        for key, value in row.items():
            if (key in pii_columns and value is not None) or looks_sensitive(value):
                out[key] = mask_value(value)
                touched.add(key)
            else:
                out[key] = value
        masked.append(out)
    return masked, sorted(touched)
