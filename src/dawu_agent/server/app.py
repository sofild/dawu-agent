"""FastAPI application factory with health checks, API routes, and web UI backend."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import hmac
import json
import os
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from dawu_agent.config.loader import Settings
from dawu_agent.core.agent import Agent
from dawu_agent.core.events import (
    AgentEvent,
    ToolResultEvent,
)
from dawu_agent.core.handoff import resume_from_handoff, save_agent_handoff
from dawu_agent.observability.telemetry import TelemetryManager
from dawu_agent.server.data_views import (
    build_overview,
    get_source_tables,
    get_table_detail,
    list_relationships,
    update_relationship,
)
from dawu_agent.server.files import (
    build_file_preview,
    extract_file_paths,
    get_download_roots,
    is_under_download_roots,
    scan_new_files,
)
from dawu_agent.server.session_store import (
    WEB_SESSION_PREFIX,
    SessionStore,
    is_valid_session_id,
)


# ---------------------------------------------------------------------------
# Request/response schemas
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


class ChatStreamRequest(BaseModel):
    message: str
    session_id: str | None = None


class ChatResponse(BaseModel):
    response: str
    session_id: str
    tokens_used: int = 0


class ClearRequest(BaseModel):
    session_id: str | None = None


class PermissionResponseRequest(BaseModel):
    session_id: str
    tool_use_id: str | None = None
    approved: bool
    always_allow: bool = False


class ConfirmAnswerRequest(BaseModel):
    """「确认正确」：把会话里最近一次成功查询沉淀为可信解法。"""

    session_id: str
    run_id: int | None = None
    question: str = ""
    notes: str = ""
    metric_name: str = ""
    expression: str = ""
    display_name: str = ""


class RelationshipUpdateRequest(BaseModel):
    status: str


class HealthResponse(BaseModel):
    status: str
    version: str = "0.1.0"


class LoginRequest(BaseModel):
    password: str


class LoginResponse(BaseModel):
    success: bool
    message: str


# ---------------------------------------------------------------------------
# Simple signed-session manager (no extra dependencies)
# ---------------------------------------------------------------------------
class SessionManager:
    """HMAC-SHA256 signed session cookie manager."""

    COOKIE_NAME = "dawu_session"

    def __init__(self, settings: Settings) -> None:
        password = os.getenv("WEB_UI_PASSWORD", "")
        explicit_secret = os.getenv("WEB_SESSION_SECRET", "")
        if explicit_secret:
            self._secret = explicit_secret.encode()
        elif password:
            self._secret = hashlib.sha256(password.encode()).digest()
        else:
            # Fallback for development only; sessions do not survive restarts.
            self._secret = os.urandom(32)

    def create_session(self, data: dict[str, Any]) -> str:
        """Sign session data and return a cookie-safe string."""
        payload = base64.urlsafe_b64encode(
            json.dumps(data, ensure_ascii=False).encode()
        ).decode()
        sig = hmac.new(self._secret, payload.encode(), hashlib.sha256).hexdigest()
        return f"{payload}.{sig}"

    def verify_session(self, cookie_value: str | None) -> dict[str, Any] | None:
        """Verify signature and return session payload."""
        if not cookie_value or "." not in cookie_value:
            return None
        payload, sig = cookie_value.rsplit(".", 1)
        expected = hmac.new(self._secret, payload.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return None
        try:
            return json.loads(base64.urlsafe_b64decode(payload.encode()).decode())
        except Exception:
            return None


# ---------------------------------------------------------------------------
# Event serialization helpers
# ---------------------------------------------------------------------------
def _event_to_dict(event: AgentEvent) -> dict[str, Any]:
    """Convert an AgentEvent dataclass to a JSON-serializable dict."""
    result: dict[str, Any] = {"type": event.type, "timestamp": event.timestamp}
    for attr in (
        "old",
        "new",
        "reason",
        "turn",
        "duration",
        "content",
        "is_final",
        "tool_name",
        "tool_input",
        "tool_use_id",
        "is_error",
        "error_type",
        "action",
        "detail",
        "text",
        "llm_ms",
        "ttft_ms",
        "tool_ms",
        "prompt_tokens",
        "cached_tokens",
        "output_tokens",
        "reasoning_tokens",
        "duration_ms",
        "finish_reason",
        "tool_calls",
        "tool_count",
    ):
        if hasattr(event, attr):
            value = getattr(event, attr)
            if value is not None:
                result[attr] = value
    return result


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------
def create_app(settings: Settings) -> FastAPI:
    """Create and configure the FastAPI application."""
    telemetry = TelemetryManager(settings)
    session_manager = SessionManager(settings)
    agent_sessions: dict[str, Agent] = {}
    project_root = Path(".").resolve()
    download_roots = get_download_roots(project_root)
    sessions_root = project_root / "sessions"
    handoffs_dir = sessions_root / "handoffs"
    session_store = SessionStore(sessions_root, project_root, handoff_dir=handoffs_dir)
    data_state: dict[str, Any] = {"subsystem": None}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        telemetry.initialize()
        telemetry.logger.info("server.starting")
        yield
        telemetry.logger.info("server.shutting_down")
        telemetry.shutdown()

    app = FastAPI(
        title="Dawu Agent API",
        description="Enterprise AI Agent for data analysis and report generation",
        version="0.1.0",
        lifespan=lifespan,
    )

    # -----------------------------------------------------------------------
    # Auth helpers
    # -----------------------------------------------------------------------
    async def require_auth(request: Request) -> dict[str, Any]:
        session = session_manager.verify_session(request.cookies.get(SessionManager.COOKIE_NAME))
        if not session:
            raise HTTPException(status_code=401, detail="Not authenticated")
        return session

    @app.post("/api/auth/login", response_model=LoginResponse)
    async def login(
        request: LoginRequest,
        response: Response,
    ) -> LoginResponse:
        expected = os.getenv("WEB_UI_PASSWORD", "")
        if not expected:
            raise HTTPException(status_code=500, detail="WEB_UI_PASSWORD not configured")
        if request.password != expected:
            raise HTTPException(status_code=401, detail="Invalid password")
        token = session_manager.create_session({"auth": True, "ts": time.time()})
        response.set_cookie(
            key=SessionManager.COOKIE_NAME,
            value=token,
            httponly=True,
            max_age=7 * 24 * 3600,
            samesite="lax",
        )
        return LoginResponse(success=True, message="Login successful")

    @app.post("/api/auth/logout")
    async def logout(response: Response) -> dict[str, str]:
        response.delete_cookie(SessionManager.COOKIE_NAME)
        return {"message": "Logged out"}

    @app.get("/api/auth/me")
    async def me(user: dict[str, Any] = Depends(require_auth)) -> dict[str, Any]:
        return {"authenticated": True}

    # -----------------------------------------------------------------------
    # Existing endpoints
    # -----------------------------------------------------------------------
    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(status="healthy")

    @app.post("/chat", response_model=ChatResponse)
    async def chat(request: ChatRequest) -> ChatResponse:
        # Legacy echo endpoint kept for compatibility with early integrations.
        return ChatResponse(
            response=f"Echo: {request.message}",
            session_id=request.session_id or "new-session",
        )

    @app.get("/metrics")
    async def metrics() -> str:
        from prometheus_client import generate_latest

        return generate_latest()

    # -----------------------------------------------------------------------
    # Agent / session helpers
    # -----------------------------------------------------------------------
    def _resolve_session_id(session_id: str | None) -> str:
        if session_id is None or not session_id.strip():
            return f"{WEB_SESSION_PREFIX}{uuid.uuid4().hex}"
        cleaned = session_id.strip()
        if not is_valid_session_id(cleaned):
            raise HTTPException(status_code=400, detail="Invalid session id")
        return cleaned

    async def _ensure_agent(web_session_id: str) -> Agent:
        if not is_valid_session_id(web_session_id):
            raise HTTPException(status_code=400, detail="Invalid session id")
        agent = agent_sessions.get(web_session_id)
        if agent is None:
            agent = Agent(settings=settings, telemetry=telemetry)
            await agent.initialize(session_id=web_session_id)
            handoff_file = handoffs_dir / f"{web_session_id}.handoff.json"
            if handoff_file.exists():
                try:
                    await resume_from_handoff(
                        agent, web_session_id, handoff_dir=str(handoffs_dir)
                    )
                except Exception as e:  # noqa: BLE001 - a bad snapshot must not block the chat
                    telemetry.logger.warning(
                        "server.handoff_restore_failed",
                        session_id=web_session_id,
                        error=str(e),
                    )
            agent.set_permission_responder(None, timeout_seconds=300.0)
            agent_sessions[web_session_id] = agent
        return agent

    async def _chat_stream_generator(
        web_session_id: str, message: str
    ) -> AsyncGenerator[str, None]:
        session_start = time.time()
        seen_files: set[str] = set()
        loop = asyncio.get_running_loop()
        agent: Agent | None = None
        event_stream: Any = None

        # Initial scan to ignore pre-existing files.
        scan_new_files(download_roots, session_start, seen_files, project_root)

        try:
            agent = await _ensure_agent(web_session_id)
            event_stream = agent.run_stream(message, continue_session=True)
            async for event in event_stream:
                event_dict = _event_to_dict(event)
                yield f"data: {json.dumps(event_dict, ensure_ascii=False)}\n\n"

                # Detect files announced in tool results.
                if isinstance(event, ToolResultEvent):
                    for path in extract_file_paths(event.content or "", project_root):
                        full = (project_root / path).resolve()
                        if is_under_download_roots(full, download_roots):
                            key = str(full)
                            if key not in seen_files:
                                seen_files.add(key)
                                payload = {
                                    "type": "file_ready",
                                    "path": path,
                                    "name": Path(path).name,
                                }
                                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

                # Opportunistic directory scan between events.
                new_files = await loop.run_in_executor(
                    None, scan_new_files, download_roots, session_start, seen_files, project_root
                )
                for f in new_files:
                    yield f"data: {json.dumps({'type': 'file_ready', **f}, ensure_ascii=False)}\n\n"

            # Final directory scan after the stream ends.
            new_files = await loop.run_in_executor(
                None, scan_new_files, download_roots, session_start, seen_files, project_root
            )
            for f in new_files:
                yield f"data: {json.dumps({'type': 'file_ready', **f}, ensure_ascii=False)}\n\n"

        except Exception as e:
            telemetry.logger.error("server.stream_error", error=str(e))
            payload = {"type": "error", "error_type": "stream_error", "detail": str(e)}
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        finally:
            # Client aborts close the outer generator without draining the
            # agent's generator; close it explicitly so its `finally` resets
            # the RUNNING state before the next message arrives.
            if event_stream is not None:
                aclose = getattr(event_stream, "aclose", None)
                if aclose is not None:
                    with contextlib.suppress(Exception):
                        await aclose()
            if agent is not None:
                with contextlib.suppress(Exception):
                    agent.respond_permission(False)
                try:
                    if getattr(agent, "_state", None) is not None:
                        save_agent_handoff(agent, web_session_id, str(handoffs_dir))
                except Exception as e:  # noqa: BLE001 - snapshot is best-effort
                    telemetry.logger.warning(
                        "server.handoff_save_failed",
                        session_id=web_session_id,
                        error=str(e),
                    )

    def _sse_response(web_session_id: str, message: str) -> StreamingResponse:
        return StreamingResponse(
            _chat_stream_generator(web_session_id, message),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Session-Id": web_session_id,
            },
        )

    # -----------------------------------------------------------------------
    # Chat streaming (SSE)
    # -----------------------------------------------------------------------
    @app.post("/api/chat/stream")
    async def chat_stream_post(
        payload: ChatStreamRequest,
        user: dict[str, Any] = Depends(require_auth),
    ) -> StreamingResponse:
        message = payload.message.strip()
        if not message:
            raise HTTPException(status_code=400, detail="Message cannot be empty")
        web_session_id = _resolve_session_id(payload.session_id)
        return _sse_response(web_session_id, message)

    @app.get("/api/chat/stream")
    async def chat_stream_legacy(
        message: str,
        session_id: str | None = None,
        user: dict[str, Any] = Depends(require_auth),
    ) -> StreamingResponse:
        if not message.strip():
            raise HTTPException(status_code=400, detail="Message cannot be empty")
        web_session_id = _resolve_session_id(session_id)
        return _sse_response(web_session_id, message)

    @app.post("/api/chat/permission")
    async def chat_permission(
        payload: PermissionResponseRequest,
        user: dict[str, Any] = Depends(require_auth),
    ) -> dict[str, Any]:
        if not is_valid_session_id(payload.session_id):
            raise HTTPException(status_code=400, detail="Invalid session id")
        agent = agent_sessions.get(payload.session_id)
        if agent is None:
            raise HTTPException(status_code=404, detail="Session not running")
        answered = agent.respond_permission(
            payload.approved,
            payload.tool_use_id,
            always_allow=payload.always_allow,
        )
        if not answered:
            raise HTTPException(status_code=409, detail="No matching pending permission request")
        return {
            "ok": True,
            "approved": payload.approved,
            "tool_use_id": payload.tool_use_id,
            "always_allow": payload.always_allow,
        }

    @app.post("/api/chat/confirm")
    async def chat_confirm(
        payload: ConfirmAnswerRequest,
        user: dict[str, Any] = Depends(require_auth),
    ) -> dict[str, Any]:
        """Promote the session's latest successful query to the verified library.

        The ledger id comes from the caller or from the session log (any tool
        result carrying ``run_id``), so no tool name is involved.  The write
        goes through ``SaveVerifiedQueryTool`` — the same guardrails as when the
        model asks for it: only successful runs, SQL copied from the ledger.
        """
        if not is_valid_session_id(payload.session_id):
            raise HTTPException(status_code=400, detail="Invalid session id")
        run_id = payload.run_id
        question = payload.question.strip()
        if run_id is None or not question:
            latest = session_store.last_query_run(payload.session_id)
            if latest is None:
                raise HTTPException(status_code=409, detail="当前会话没有可沉淀的查询结果")
            run_id = run_id or latest["run_id"]
            question = question or latest["question"]
        subsystem = _get_data_subsystem()
        from dawu_agent.tools.builtin.db_tools import SaveVerifiedQueryTool

        result = await SaveVerifiedQueryTool(subsystem).execute(
            {
                "question": question,
                "run_id": run_id,
                "notes": payload.notes or "web 端确认正确",
                "metric_name": payload.metric_name,
                "expression": payload.expression,
                "display_name": payload.display_name,
            }
        )
        if not result.success:
            raise HTTPException(status_code=400, detail=result.error or "沉淀失败")
        data = dict(result.data or {})
        telemetry.logger.info(
            "server.answer_confirmed",
            session_id=payload.session_id,
            run_id=run_id,
            verified_query_id=data.get("id"),
        )
        return {"ok": True, **data}

    @app.post("/api/chat/clear")
    async def chat_clear(
        session_id: str | None = None,
        payload: ClearRequest | None = None,
        user: dict[str, Any] = Depends(require_auth),
    ) -> dict[str, str]:
        target = session_id or (payload.session_id if payload else None)
        if target:
            if not is_valid_session_id(target):
                raise HTTPException(status_code=400, detail="Invalid session id")
            agent = agent_sessions.pop(target, None)
            if agent:
                try:
                    await agent.shutdown()
                except Exception as e:  # noqa: BLE001 - clearing must still succeed
                    telemetry.logger.warning("server.agent_shutdown_failed", error=str(e))
        return {"message": "Session cleared"}

    # -----------------------------------------------------------------------
    # Session history / replay
    # -----------------------------------------------------------------------
    @app.get("/api/sessions")
    async def list_sessions(
        limit: int = 50,
        user: dict[str, Any] = Depends(require_auth),
    ) -> dict[str, Any]:
        safe_limit = max(1, min(int(limit), 100))
        return {"sessions": session_store.list_sessions(limit=safe_limit)}

    @app.get("/api/sessions/{session_id}")
    async def get_session(
        session_id: str,
        user: dict[str, Any] = Depends(require_auth),
    ) -> dict[str, Any]:
        if not is_valid_session_id(session_id):
            raise HTTPException(status_code=400, detail="Invalid session id")
        data = session_store.get_session(session_id)
        if data is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return data

    # -----------------------------------------------------------------------
    # Agent runtime info
    # -----------------------------------------------------------------------
    @app.get("/api/agent/info")
    async def agent_info(
        user: dict[str, Any] = Depends(require_auth),
    ) -> dict[str, Any]:
        skills: list[dict[str, Any]] = []
        try:
            from dawu_agent.tools.skill_loader import SkillLoader

            for definition in SkillLoader(project_root / "skills").discover():
                skills.append(
                    {
                        "name": definition.name,
                        "description": definition.description,
                        "triggers": definition.triggers[:12],
                    }
                )
        except Exception as e:  # noqa: BLE001 - info endpoint stays available
            telemetry.logger.warning("server.skills_discovery_failed", error=str(e))
        return {
            "name": settings.agent.name,
            "description": settings.agent.description,
            "model": settings.llm.default.name or settings.llm.model,
            "permission_mode": settings.permissions.default_mode,
            "features": {
                "multi_agent": bool(settings.enable_multi_agent),
                "vector_memory": bool(settings.enable_vector_memory),
                "sandbox": bool(settings.enable_sandbox),
                "audit_log": bool(settings.enable_audit_log),
            },
            "skills": skills,
        }

    # -----------------------------------------------------------------------
    # Data assets (catalog / semantic layer / ledger)
    # -----------------------------------------------------------------------
    def _get_data_subsystem() -> Any:
        cached = data_state.get("subsystem")
        if cached is not None:
            return cached
        try:
            from dawu_agent.data.context import DataSubsystem

            subsystem = DataSubsystem.from_settings(settings)
        except Exception as e:  # noqa: BLE001 - surface a clear 503
            telemetry.logger.error("server.data_subsystem_unavailable", error=str(e))
            raise HTTPException(
                status_code=503, detail="Data subsystem is not available"
            ) from e
        data_state["subsystem"] = subsystem
        return subsystem

    @app.get("/api/data/overview")
    async def data_overview(
        user: dict[str, Any] = Depends(require_auth),
    ) -> dict[str, Any]:
        return build_overview(_get_data_subsystem(), settings)

    @app.get("/api/data/sources/{source}/tables")
    async def data_source_tables(
        source: str,
        user: dict[str, Any] = Depends(require_auth),
    ) -> dict[str, Any]:
        tables = get_source_tables(_get_data_subsystem(), source)
        if tables is None:
            raise HTTPException(status_code=404, detail="Data source not found")
        return {"source": source, "tables": tables}

    @app.get("/api/data/table")
    async def data_table_detail(
        source: str,
        table: str,
        schema: str = "",
        user: dict[str, Any] = Depends(require_auth),
    ) -> dict[str, Any]:
        detail = get_table_detail(_get_data_subsystem(), source, schema, table)
        if detail is None:
            raise HTTPException(status_code=404, detail="Table not found")
        return detail

    @app.get("/api/data/relationships")
    async def data_relationships(
        status: str = "",
        user: dict[str, Any] = Depends(require_auth),
    ) -> dict[str, Any]:
        try:
            relationships = list_relationships(_get_data_subsystem(), status)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return {"status": status, "relationships": relationships}

    @app.post("/api/data/relationships/{rel_id}")
    async def data_relationship_update(
        rel_id: int,
        payload: RelationshipUpdateRequest,
        user: dict[str, Any] = Depends(require_auth),
    ) -> dict[str, Any]:
        try:
            updated = update_relationship(_get_data_subsystem(), rel_id, payload.status)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        if not updated:
            raise HTTPException(status_code=404, detail="Relationship not found")
        return {"id": rel_id, "status": payload.status}

    # -----------------------------------------------------------------------
    # File download & preview
    # -----------------------------------------------------------------------
    @app.get("/api/download")
    async def download(
        path: str,
        user: dict[str, Any] = Depends(require_auth),
    ) -> FileResponse:
        target = project_root / path
        if not is_under_download_roots(target, download_roots):
            raise HTTPException(status_code=403, detail="Access denied")
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(
            target,
            filename=target.name,
            content_disposition_type="attachment",
        )

    @app.get("/api/preview")
    async def preview(
        path: str,
        user: dict[str, Any] = Depends(require_auth),
    ) -> dict[str, Any]:
        try:
            return build_file_preview(path, download_roots)
        except ValueError:
            raise HTTPException(status_code=403, detail="Access denied") from None
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="File not found") from None

    return app
