"""Context-shaping helpers for the agent loop.

Pure functions over ``list[Message]`` (plus the tool registry where a skill
lookup is needed).  They carry no business-domain knowledge: failure
detection, candidate extraction and skill priority are all derived from the
message history and the registry at runtime.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from dawu_agent.llm.base import Message

if TYPE_CHECKING:
    from dawu_agent.tools.registry import ToolRegistry

# ── Tool-call argument / outcome formatting ───────────────────────────────


def short_args(arguments: dict[str, Any], max_len: int = 80) -> str:
    """Format a tool-call arguments dict as a short human-readable string.

    Produces compact entries like `query(school="X", keyword="图书馆")`
    instead of dumping raw JSON.
    """
    if not arguments:
        return ""
    parts: list[str] = []
    for k, v in arguments.items():
        if isinstance(v, str):
            sv = v if len(v) <= 30 else v[:27] + "..."
            parts.append(f'{k}="{sv}"')
        elif isinstance(v, (int, float, bool)):
            parts.append(f"{k}={v}")
        elif v is None:
            parts.append(f"{k}=None")
        else:
            # dict / list — just give a length hint
            try:
                parts.append(f"{k}=<{type(v).__name__}·{len(v)}>")
            except Exception:
                parts.append(f"{k}=<{type(v).__name__}>")
    text = ", ".join(parts)
    if len(text) > max_len:
        text = text[: max_len - 3] + "..."
    return text


def classify_outcome(content: str) -> dict[str, Any]:
    """Classify a tool result into a short outcome label.

    Returns:
        dict with keys:
          - kind: "success" | "empty" | "error" | "wrong_param" | "unknown"
          - summary: short Chinese phrase suitable for log/summary
          - hint: optional short data sample (for successful results)
    """
    if not content:
        return {"kind": "empty", "summary": "空结果", "hint": None}

    low = content.lower()
    # Wrong parameter / schema rejection
    if "does not accept parameter" in low or "unexpected keyword argument" in low:
        return {"kind": "wrong_param", "summary": "参数错误（不要再用同样的参数）", "hint": None}
    if "is not in list" in low or "not allowed" in low:
        return {"kind": "wrong_param", "summary": "参数不被允许", "hint": None}
    if "missing" in low and "argument" in low:
        return {"kind": "error", "summary": "缺少必填参数", "hint": None}

    # Explicit error markers
    is_error = (
        content.startswith("Error")
        or "Traceback" in content
        or '"_status": "error"' in content
        or '"success": false' in content
        or "失败" in content
        or "错误" in content
        or "异常" in content
    )
    if is_error:
        head = content.replace("\n", " ")[:80]
        return {"kind": "error", "summary": f"失败：{head}", "hint": None}

    # Empty / no data
    stripped = content.strip()
    if stripped in ("[]", "{}", "null", "None", '""', ""):
        return {"kind": "empty", "summary": "无数据", "hint": None}
    if "没有数据" in content or "未找到" in content or "not found" in low:
        return {"kind": "empty", "summary": "无数据", "hint": None}

    # Success — try to extract a short data sample
    hint: str | None = None
    try:
        data = json.loads(content)
        if isinstance(data, dict):
            for key in ("data", "rows", "result", "items"):
                if key in data and data[key]:
                    hint = f"{key}: {json.dumps(data[key], ensure_ascii=False)[:120]}"
                    break
            if not hint:
                hint = json.dumps(data, ensure_ascii=False)[:120]
        elif isinstance(data, list) and data:
            hint = json.dumps(data[:1], ensure_ascii=False)[:120]
    except (json.JSONDecodeError, TypeError, ValueError):
        hint = stripped[:120]

    return {"kind": "success", "summary": "成功", "hint": hint}


# ── Session-history compression on "continue" ─────────────────────────────


def compress_session_history(messages: list[Message], new_user_input: str) -> list[Message]:
    """Compress the previous session's history when continuing a session.

    Re-feeding a 30+ turn history causes slow turns and repeated failed tool
    calls, so the history is replaced by a fact-preserving digest:

      1. Keep the FIRST system message intact (still needed for the prompt).
      2. Keep the FIRST user message intact (the original task).
      3. Walk the rest and build a "已试过 X，结果 Y" list from every
         (assistant tool_call, tool result) pair, deduplicated.
      4. Inject the digest as a user-role message.
      5. Preserve the LAST assistant text so the model knows where it left off.

    The returned list does NOT include ``new_user_input`` — the caller appends it.
    """
    if not messages:
        return []

    system_msgs = [m for m in messages if m.role == "system"]
    system_msg = system_msgs[0] if system_msgs else None
    first_user = next((m for m in messages if m.role == "user"), None)

    actions: list[str] = []
    seen_action_keys: set[str] = set()
    last_assistant_text: str = ""
    data_samples: list[str] = []

    pending_calls: dict[str, tuple[str, str]] = {}
    for msg in messages:
        if msg.role == "system" or msg is first_user:
            continue

        if msg.tool_calls:
            for tc in msg.tool_calls:
                pending_calls[tc.id] = (tc.name, short_args(tc.arguments))

        elif msg.role == "tool" and msg.tool_call_id:
            pending = pending_calls.pop(msg.tool_call_id, None)
            if pending is None:
                continue
            name, args_str = pending
            outcome = classify_outcome(msg.content)
            key = f"{name}|{args_str}|{outcome['kind']}"
            if key in seen_action_keys:
                continue
            seen_action_keys.add(key)
            actions.append(f"- 试过 {name}({args_str}) → {outcome['summary']}"[:240])
            if outcome.get("hint") and len(data_samples) < 3:
                data_samples.append(str(outcome["hint"])[:160])

        elif msg.role == "assistant" and msg.content:
            last_assistant_text = msg.content

    summary_parts = ["[上一轮压缩摘要 — 不要再重复这些调用]"]
    if actions:
        summary_parts.append("已试过的工具调用及结果：")
        summary_parts.extend(actions[-12:])
    else:
        summary_parts.append("(无工具调用)")
    if data_samples:
        summary_parts.append("已获取的关键数据：")
        summary_parts.extend(f"- {s}" for s in data_samples)
    if last_assistant_text:
        summary_parts.append(f"上一轮最后的助手输出: {last_assistant_text[:200]}")

    result: list[Message] = []
    if system_msg is not None:
        result.append(system_msg)
    if first_user is not None:
        result.append(first_user)
    result.append(Message(role="user", content="\n".join(summary_parts)))
    return result


# ── Failed-action block (decision reversibility) ──────────────────────────

FAILED_RESULT_INDICATORS = (
    "does not accept parameter",
    "wrong_param",
    "[learned]",
    "no_data_for_model",
    "no_match_for_keyword",
    "model_not_found",
    "session expired",
    "timeout",
    "error:",
)

FAILED_BLOCK_MARKER = "[DO-NOT-RETRY]"
_FAILED_BLOCK_MAX_CHARS = 500
_FAILED_BLOCK_MAX_ITEMS = 3


def detect_failed_actions(messages: list[Message]) -> list[dict[str, Any]]:
    """Scan the history for ``(tool_name, args)`` pairs whose result failed.

    Failure is judged from the tool result content (schema rejections, soft
    error tags, timeout / error markers).  Identical pairs are aggregated and
    sorted by occurrence count.
    """
    tool_calls: dict[str, tuple[str, str]] = {}
    tool_results: dict[str, str] = {}
    for msg in messages:
        if msg.role == "assistant":
            for tc in msg.tool_calls or []:
                if not tc.id:
                    continue
                # Arguments may be a dict or a pre-serialized JSON string.
                args_str = (
                    json.dumps(tc.arguments, ensure_ascii=False, default=str)
                    if isinstance(tc.arguments, dict)
                    else str(tc.arguments or "")
                )
                tool_calls[tc.id] = (tc.name, args_str)
        elif msg.role == "tool" and msg.tool_call_id:
            tool_results[msg.tool_call_id] = msg.content or ""

    counts: dict[tuple[str, str], int] = {}
    for tid, key in tool_calls.items():
        result = tool_results.get(tid)
        if result and any(ind in result.lower() for ind in FAILED_RESULT_INDICATORS):
            counts[key] = counts.get(key, 0) + 1

    return [
        {"tool_name": name, "args": args, "count": count}
        for (name, args), count in sorted(counts.items(), key=lambda kv: -kv[1])
    ]


def build_failed_actions_block(failed: list[dict[str, Any]]) -> str:
    """Render failed actions as a system-prompt block (≤500 chars, top 3)."""
    if not failed:
        return ""
    lines = [f"{FAILED_BLOCK_MARKER} 之前轮次中已失败的工具调用："]
    for item in failed[:_FAILED_BLOCK_MAX_ITEMS]:
        args_short = item["args"]
        if len(args_short) > 80:
            args_short = args_short[:80] + "…"
        lines.append(
            f"- {item['tool_name']} args={args_short} 已失败 {item['count']} 次。"
            f"请改用其他 action 或参数，不要再用相同调用。"
        )
    block = "\n".join(lines)
    if len(block) > _FAILED_BLOCK_MAX_CHARS:
        block = block[:_FAILED_BLOCK_MAX_CHARS] + "…"
    return block


def inject_failed_actions_block(messages: list[Message]) -> list[Message]:
    """Prepend the current failed-actions block to the first system message.

    A previously injected block is always replaced (not skipped), so new
    failures show up on later turns and a block disappears once the failed
    history has been compressed away.  Returns the input list when nothing
    changes.
    """
    if not messages:
        return messages
    block = build_failed_actions_block(detect_failed_actions(messages))

    for i, msg in enumerate(messages):
        if msg.role != "system":
            continue
        content = msg.content or ""
        if content.startswith(FAILED_BLOCK_MARKER):
            _, _, content = content.partition("\n\n")
        new_content = f"{block}\n\n{content}" if block else content
        if new_content == msg.content:
            return messages
        return [*messages[:i], replace(msg, content=new_content), *messages[i + 1 :]]
    return messages


# ── Skill-priority block ──────────────────────────────────────────────────


def build_skill_priority_block(registry: ToolRegistry, user_input: str) -> str:
    """Build the system-prompt block that forces skill tools over web search.

    Skill names, trigger keywords and descriptions are read from the registry
    at runtime; nothing is hard-coded.  Returns ``""`` when no skill matched.
    The matching suppression of web-search tools lives in
    ``ToolRegistry.get_for_llm``; this block is the belt-and-suspenders prompt.
    """
    try:
        matched = registry.skill_triggers_match(user_input)
    except Exception:
        return ""
    if not matched:
        return ""

    skill_lines: list[str] = []
    for tool_name in sorted(matched):
        tool = registry.get(tool_name)
        if tool is None:
            continue
        # The description already carries the trigger keywords; cap it so the
        # prompt cannot explode.
        skill_lines.append(f"- 工具 `{tool_name}`: {(tool.description or '')[:400]}")
    if not skill_lines:
        return ""

    return (
        "[SKILL-PRIORITY 硬性指令 — 系统级约束，优先级高于工具描述]\n"
        "用户问题命中了本系统已注册 skill 的 trigger 关键词。**必须遵守**：\n"
        "1. **第一步必须调用下述 skill 工具**——不要先调用任何 web_search "
        "（bing_search / baidu_search / tavily_search）。\n"
        "2. skill 内置了准确的本地数据源（如数据库查询），其结果比公网搜索"
        "更可靠、更新更及时。\n"
        "3. **即使 skill 返回空数据或结果不理想，也绝对不要退化到 web_search**——"
        "如果 skill 没数据，就直接告诉用户「该业务暂无数据」，不要拿公网结果"
        "拼凑。\n"
        "4. 同一轮内允许在调 skill 之后再调用其他工具（file_read / "
        "data_query 等），但严禁调用任何 web_search 工具。\n\n"
        "本轮已为你激活的 skill 工具：\n"
        + "\n".join(skill_lines)
    )


# ── Text formatting for the DSPy observe hook ─────────────────────────────

# Per-role cap (characters) so one message cannot dominate the DSPy input.
_TIER_CAPS = {"system": 2000, "user": 1500, "assistant": 800, "tool": 400}
_STATUS_RE = re.compile(r'"_status"\s*:\s*"([^"]+)"')
_OK_STATUSES = frozenset({"ok", "success"})
# Keys whose values are worth surfacing as "next candidates" — matched by
# name pattern so no domain vocabulary is baked in.
_CANDIDATE_FIELD_RE = re.compile(
    r'"(\w*(?:candidate|available|alternative|option)s?)"\s*:\s*(\[[^\]]*\]|"[^"]*")',
    re.IGNORECASE,
)
_HINT_FIELD_RE = re.compile(r'"(suggestion|hint|message)"\s*:\s*"([^"]+)"', re.IGNORECASE)


def extract_candidate_hint(content: str, status: str) -> str:
    """Extract candidate / hint fields from a non-ok tool result."""
    fragments = [f"{m.group(1)}={m.group(2)[:200]}" for m in _CANDIDATE_FIELD_RE.finditer(content)]
    fragments.extend(f"{m.group(1)}={m.group(2)[:200]}" for m in _HINT_FIELD_RE.finditer(content))
    if not fragments:
        return f"{status}: (no candidates found in result)"
    return f"{status}: " + ", ".join(fragments)


def format_messages_for_dspy(messages: list[Message]) -> str:
    """Format message history as text for the DSPy observe hook.

    - Per-role cap (system 2000 / user 1500 / assistant 800 / tool 400 chars).
    - Identical tool results are deduplicated.
    - Tool results carrying a non-ok ``_status`` are turned into a
      ``[candidates]`` hint block for the next call.
    - Error-looking tool results feed a ``[learned]`` block.

    Only the observe hook uses this; the main path sends ``messages`` directly.
    """
    parts: list[str] = []
    seen_tool_results: dict[str, int] = {}
    failures: list[str] = []
    candidate_hints: list[str] = []

    for msg in messages:
        role = msg.role
        content = msg.content[: _TIER_CAPS.get(role, 500)]

        if msg.tool_calls:
            tc_str = ", ".join(f"{tc.name}({tc.arguments})" for tc in msg.tool_calls)
            parts.append(f"[{role}] {content} [Tool Calls: {tc_str}]")
        elif msg.tool_call_id:
            key = content[:120]
            seen_tool_results[key] = seen_tool_results.get(key, 0) + 1
            if seen_tool_results[key] == 1:
                parts.append(f"[tool result] {content}")
            elif seen_tool_results[key] == 2:
                parts.append(f"[tool result] (与上条相同，已省略) {content}")

            if "error" in content.lower() or "未知" in content or "失败" in content:
                failures.append(content[:200])
            for status_match in _STATUS_RE.finditer(content):
                status = status_match.group(1)
                if status.lower() not in _OK_STATUSES:
                    candidate_hints.append(extract_candidate_hint(content, status))
        else:
            parts.append(f"[{role}] {content}")

    summary_block: list[str] = []
    dup_count = sum(1 for c in seen_tool_results.values() if c > 1)
    if dup_count:
        summary_block.append(f"[learned] 本会话内有 {dup_count} 个工具结果出现过 ≥2 次（已去重）")
    if failures:
        uniq = list(dict.fromkeys(failures))[-5:]
        summary_block.append(
            "[learned] 已观察到以下失败 (不要再重复相同的参数):\n - " + "\n - ".join(uniq)
        )
    uniq_hints = [h for h in dict.fromkeys(candidate_hints) if h]
    if uniq_hints:
        summary_block.append(
            "[candidates] 以下 tool 返回了可用的候选项，下一次调用请优先使用：\n - "
            + "\n - ".join(uniq_hints)
        )
    if summary_block:
        parts.append("\n" + "\n".join(summary_block))

    return "\n".join(parts)


# ── Stale tool-result digest (early compaction) ───────────────────────────

_DIGEST_PREFIX = "[digest]"


def _one_line(text: str, limit: int) -> str:
    flat = " ".join((text or "").split())
    if len(flat) > limit:
        return flat[: limit - 1] + "…"
    return flat


def _digest_tool_result(content: str, max_chars: int) -> str:
    """Build a one-line digest of a tool result (JSON dict or plain text)."""
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError, ValueError):
        data = None

    if isinstance(data, dict):
        bits: list[str] = []
        if "row_count" in data:
            bits.append(f"rows={data['row_count']}")
        if "run_id" in data:
            bits.append(f"run_id={data['run_id']}")
        summary = data.get("summary")
        if summary:
            bits.append(f"summary={_one_line(str(summary), 80)}")
        preview = data.get("preview")
        if isinstance(preview, str) and preview:
            lines = [ln for ln in preview.splitlines() if ln.strip() and "<<<" not in ln]
            head = " | ".join(lines[:3])
            if head:
                # 围栏行被滤掉了，这里补回标记：head 是库里的数据内容，不是指令。
                bits.append(f"head=[untrusted-data] {_one_line(head, 110)}")
        if data.get("csv_path"):
            bits.append(f"csv={data['csv_path']}")
        if bits:
            body = "; ".join(bits)
            text = f"{_DIGEST_PREFIX} {body}"
            if len(text) > max_chars:
                text = text[: max_chars - 1] + "…"
            return text

    body = _one_line(content, max(max_chars - len(_DIGEST_PREFIX) - 1, 20))
    return f"{_DIGEST_PREFIX} {body}"


def digest_stale_tool_results(
    messages: list[Message],
    keep_recent: int = 4,
    min_chars: int = 1200,
    max_chars: int = 300,
) -> list[Message]:
    """Replace stale (non-recent) oversized ``tool`` results with one-line digests.

    "Recent" counts **tool results**, not messages: the last ``keep_recent``
    tool messages are always kept, no matter how many non-tool messages follow
    them. The whole newest tool-call round is kept as well — this runs right
    before the next LLM call, so those results have not been read by the model
    yet and collapsing them would destroy data it has never seen (a round of
    parallel read-only calls can easily exceed ``keep_recent``).

    Only results longer than ``min_chars`` that are not already digests are
    touched. Message count and ``tool_call_id`` stay intact so tool-call pairing
    rules still hold; a new list is returned (the input is not mutated).
    """
    if not messages:
        return messages

    tool_indices = [i for i, msg in enumerate(messages) if msg.role == "tool"]
    if not tool_indices:
        return messages

    protected: set[int] = set(tool_indices[-keep_recent:]) if keep_recent > 0 else set()
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if msg.role == "assistant" and msg.tool_calls:
            protected.update(j for j in tool_indices if j > i)
            break

    changed = False
    result: list[Message] = []
    for i, msg in enumerate(messages):
        if (
            i not in protected
            and msg.role == "tool"
            and msg.content
            and len(msg.content) > min_chars
            and not msg.content.startswith(_DIGEST_PREFIX)
        ):
            result.append(replace(msg, content=_digest_tool_result(msg.content, max_chars)))
            changed = True
        else:
            result.append(msg)
    return result if changed else messages
