"""Web server endpoints: auth, sessions, chat streaming, permissions and data views."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from dawu_agent.config.loader import Settings
from dawu_agent.data.catalog import DataCatalog
from dawu_agent.data.dialects.base import ColumnMeta
from dawu_agent.data.semantic_store import MetricDefinition, SemanticStore
from dawu_agent.server import app as server_app
from dawu_agent.server.session_store import SessionStore


@pytest.fixture()
def web_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WEB_UI_PASSWORD", "test-pass")
    monkeypatch.setenv("WEB_SESSION_SECRET", "unit-test-secret")
    (tmp_path / "sessions").mkdir()
    (tmp_path / "workspace").mkdir()
    settings = Settings()
    settings.data.catalog_path = str(tmp_path / "data_catalog" / "catalog.db")
    settings.data.semantic_dir = str(tmp_path / "data_catalog" / "semantic")
    settings.data.knowledge_dir = str(tmp_path / "knowledge")
    settings.data.results_dir = str(tmp_path / "workspace" / "results")
    return settings


def _login(client: TestClient) -> None:
    response = client.post("/api/auth/login", json={"password": "test-pass"})
    assert response.status_code == 200
    assert response.json()["success"] is True


def _parse_sse(response) -> list[dict]:
    events = []
    for line in response.iter_lines():
        if not line.startswith("data: "):
            continue
        events.append(json.loads(line[6:]))
    return events


class FakeAgent:
    instances: list[FakeAgent] = []

    def __init__(self, settings, telemetry):
        self.settings = settings
        self.telemetry = telemetry
        self.session_id = None
        self.permission_timeout = None
        self.responded: list[tuple[bool, str | None, bool]] = []
        FakeAgent.instances.append(self)

    async def initialize(self, *, session_id=None):
        self.session_id = session_id

    def set_permission_responder(self, responder, timeout_seconds=0.0):
        self.permission_timeout = timeout_seconds

    def respond_permission(self, approved, tool_use_id=None, *, always_allow=False):
        self.responded.append((approved, tool_use_id, always_allow))
        return False

    async def run_stream(self, message, *, continue_session=False):
        from dawu_agent.core.events import (
            AssistantTextEvent,
            FinalResponseEvent,
            StateChangeEvent,
            TurnStartEvent,
            UserMessageEvent,
        )

        yield StateChangeEvent(old="idle", new="running")
        yield UserMessageEvent(content=message)
        yield TurnStartEvent(turn=1)
        yield AssistantTextEvent(content="Hello ")
        yield AssistantTextEvent(content="world")
        yield FinalResponseEvent(text="Hello world")
        yield StateChangeEvent(old="running", new="idle", reason="complete")

    async def shutdown(self):
        return None


class FakePermissionAgent(FakeAgent):
    def __init__(self, settings, telemetry):
        super().__init__(settings, telemetry)
        self._decision: asyncio.Future[bool] | None = None
        self._answered = False
        self._last_answer = False
        self.awaiting_permission = asyncio.Event()

    async def run_stream(self, message, *, continue_session=False):
        from dawu_agent.core.events import (
            FinalResponseEvent,
            PermissionRequestEvent,
            ToolResultEvent,
            ToolUseEvent,
            TurnStartEvent,
            UserMessageEvent,
        )

        loop = asyncio.get_running_loop()
        self._decision = loop.create_future()
        yield UserMessageEvent(content=message)
        yield TurnStartEvent(turn=1)
        yield ToolUseEvent(
            tool_name="file_write",
            tool_input={"path": "workspace/a.txt", "content": "hi"},
            tool_use_id="call-perm-1",
        )
        yield PermissionRequestEvent(
            tool_name="file_write",
            tool_input={"path": "workspace/a.txt", "content": "hi"},
            tool_use_id="call-perm-1",
            reason="write requires approval",
        )
        self.awaiting_permission.set()
        approved = await asyncio.wait_for(self._decision, timeout=5)
        yield ToolResultEvent(
            tool_use_id="call-perm-1",
            content="ok" if approved else "Permission denied: denied by user",
            is_error=not approved,
        )
        yield FinalResponseEvent(text="done")

    def respond_permission(self, approved, tool_use_id=None, *, always_allow=False):
        if self._answered or self._decision is None or self._decision.done():
            return False
        if tool_use_id is not None and tool_use_id != "call-perm-1":
            return False
        self._answered = True
        self._last_answer = approved
        self._decision.set_result(approved)
        self.responded.append((approved, tool_use_id, always_allow))
        return True


class TestHandoff:
    def test_resume_does_not_lower_configured_max_turns(self, tmp_path):
        """An old snapshot with max_turns=50 must not cap a session configured for 100."""
        from types import SimpleNamespace

        from dawu_agent.core.budget import Budget
        from dawu_agent.core.handoff import resume_from_handoff, save_agent_handoff
        from dawu_agent.core.state import AgentRunState
        from dawu_agent.llm.base import Message

        old_state = AgentRunState(
            messages=[Message(role="system", content="sys"), Message(role="user", content="hi")],
            max_turns=50,
            turn_number=50,
        )
        agent = SimpleNamespace(_state=old_state, _budget=Budget(), _session_log=None)
        handoff_dir = tmp_path / "handoffs"
        save_agent_handoff(agent, "web-handoff-max", str(handoff_dir))

        target = SimpleNamespace(
            _state=AgentRunState(max_turns=100), _budget=Budget(), _session_log=None
        )
        asyncio.run(resume_from_handoff(target, "web-handoff-max", handoff_dir=str(handoff_dir)))
        assert target._state.max_turns == 100

    def test_resume_keeps_higher_snapshot_limit(self, tmp_path):
        from types import SimpleNamespace

        from dawu_agent.core.budget import Budget
        from dawu_agent.core.handoff import resume_from_handoff, save_agent_handoff
        from dawu_agent.core.state import AgentRunState

        agent = SimpleNamespace(
            _state=AgentRunState(max_turns=200), _budget=Budget(), _session_log=None
        )
        handoff_dir = tmp_path / "handoffs"
        save_agent_handoff(agent, "web-handoff-high", str(handoff_dir))

        target = SimpleNamespace(
            _state=AgentRunState(max_turns=100), _budget=Budget(), _session_log=None
        )
        asyncio.run(resume_from_handoff(target, "web-handoff-high", handoff_dir=str(handoff_dir)))
        assert target._state.max_turns == 200

    def test_save_and_resume_handoff_roundtrip(self, tmp_path):
        from types import SimpleNamespace

        from dawu_agent.core.budget import Budget
        from dawu_agent.core.handoff import resume_from_handoff, save_agent_handoff
        from dawu_agent.core.state import AgentRunState
        from dawu_agent.llm.base import Message

        state = AgentRunState(
            messages=[Message(role="system", content="sys"), Message(role="user", content="hi")],
            turn_number=2,
        )
        budget = Budget()
        budget._tokens_used = 123
        budget._turns_used = 2
        agent = SimpleNamespace(_state=state, _budget=budget, _session_log=None)
        handoff_dir = tmp_path / "handoffs"
        path = save_agent_handoff(agent, "web-handoff-001", str(handoff_dir))
        assert path.exists()

        target = SimpleNamespace(
            _state=AgentRunState(),
            _budget=Budget(),
            _session_log=None,
        )
        handoff = asyncio.run(
            resume_from_handoff(target, "web-handoff-001", handoff_dir=str(handoff_dir))
        )
        assert handoff.session_id == "web-handoff-001"
        assert [message.content for message in target._state.messages] == ["sys", "hi"]
        assert target._state.turn_number == 2
        assert target._budget._tokens_used == 123
        assert target._budget._turns_used == 2


class TestAuthAndSessions:
    def test_auth_required_and_login_works(self, web_settings):
        app = server_app.create_app(web_settings)
        with TestClient(app) as client:
            assert client.get("/api/sessions").status_code == 401
            assert client.get("/api/data/overview").status_code == 401
            _login(client)
            me = client.get("/api/auth/me")
            assert me.status_code == 200
            assert me.json() == {"authenticated": True}
            info = client.get("/api/agent/info")
            assert info.status_code == 200
            payload = info.json()
            assert payload["permission_mode"] == "default"
            assert "model" in payload
            assert isinstance(payload["skills"], list)
            assert isinstance(payload["features"], dict)

    def test_session_store_lists_replays_and_filters_artifacts(self, web_settings, tmp_path):
        sessions_dir = tmp_path / "sessions"
        log_file = sessions_dir / "web-session-001.jsonl"
        events = [
            {
                "type": "user_message",
                "timestamp": 1.0,
                "content": "分析一下销售数据并输出报告",
            },
            {
                "type": "tool_result",
                "timestamp": 2.0,
                "tool_use_id": "c1",
                "content": "File written successfully: workspace/report.md",
                "is_error": False,
            },
            {
                "type": "tool_result",
                "timestamp": 3.0,
                "tool_use_id": "c2",
                "content": "File written successfully: /etc/passwd",
                "is_error": False,
            },
        ]
        with open(log_file, "w", encoding="utf-8") as handle:
            for event in events:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")
            handle.write("not-json\n")
        # Non-web sessions and directories must never be listed.
        (sessions_dir / "cli-session.jsonl").write_text("{}\n", encoding="utf-8")

        store = SessionStore(
            sessions_dir,
            tmp_path,
            handoff_dir=sessions_dir / "handoffs",
        )
        listed = store.list_sessions()
        assert [item["id"] for item in listed] == ["web-session-001"]
        assert listed[0]["title"] == "分析一下销售数据并输出报告"
        assert listed[0]["message_count"] == 1

        session = store.get_session("web-session-001")
        assert session is not None
        assert len(session["events"]) == 3
        assert session["artifacts"] == [{"path": "workspace/report.md", "name": "report.md"}]
        assert store.get_session("../sessions/web-session-001") is None
        assert store.get_session("web-abc") is None

    def test_session_api_validation_and_replay(self, web_settings, tmp_path):
        sessions_dir = tmp_path / "sessions"
        log_file = sessions_dir / "web-session-002.jsonl"
        log_file.write_text(
            json.dumps({"type": "user_message", "content": "你好"}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        app = server_app.create_app(web_settings)
        with TestClient(app) as client:
            _login(client)
            listed = client.get("/api/sessions").json()["sessions"]
            assert [item["id"] for item in listed] == ["web-session-002"]
            detail = client.get("/api/sessions/web-session-002")
            assert detail.status_code == 200
            assert detail.json()["events"][0]["content"] == "你好"
            assert client.get("/api/sessions/not-valid").status_code == 400
            assert client.get("/api/sessions/web-missing-id").status_code == 404
            assert client.get("/api/sessions/web-../secret").status_code in (400, 404)


class TestChatStreaming:
    def test_stream_uses_session_id_and_emits_events(self, web_settings, monkeypatch):
        FakeAgent.instances.clear()
        monkeypatch.setattr(server_app, "Agent", FakeAgent)
        app = server_app.create_app(web_settings)
        with TestClient(app) as client:
            _login(client)
            with client.stream(
                "POST",
                "/api/chat/stream",
                json={"message": "hello", "session_id": "web-stream-001"},
            ) as response:
                assert response.status_code == 200
                assert response.headers["x-session-id"] == "web-stream-001"
                events = _parse_sse(response)
            assert [event["type"] for event in events] == [
                "state_change",
                "user_message",
                "turn_start",
                "assistant_text",
                "assistant_text",
                "final_response",
                "state_change",
            ]
            assert events[-2]["text"] == "Hello world"
            agent = FakeAgent.instances[-1]
            assert agent.session_id == "web-stream-001"
            assert agent.permission_timeout == 300.0

    def test_stream_rejects_invalid_session_id(self, web_settings, monkeypatch):
        monkeypatch.setattr(server_app, "Agent", FakeAgent)
        app = server_app.create_app(web_settings)
        with TestClient(app) as client:
            _login(client)
            response = client.post(
                "/api/chat/stream",
                json={"message": "hello", "session_id": "../../etc"},
            )
            assert response.status_code == 400

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("approved", "expected_error"),
        [(True, False), (False, True)],
    )
    async def test_permission_request_can_be_answered(
        self, web_settings, monkeypatch, approved, expected_error
    ):
        FakeAgent.instances.clear()
        monkeypatch.setattr(server_app, "Agent", FakePermissionAgent)
        app = server_app.create_app(web_settings)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            login = await client.post("/api/auth/login", json={"password": "test-pass"})
            assert login.status_code == 200
            stream_task = asyncio.create_task(
                client.post(
                    "/api/chat/stream",
                    json={"message": "write a file", "session_id": "web-perm-001"},
                )
            )
            for _ in range(200):
                if FakeAgent.instances:
                    break
                await asyncio.sleep(0.01)
            assert FakeAgent.instances
            agent = FakeAgent.instances[-1]
            await asyncio.wait_for(agent.awaiting_permission.wait(), timeout=3)
            answer = await client.post(
                "/api/chat/permission",
                json={
                    "session_id": "web-perm-001",
                    "tool_use_id": "call-perm-1",
                    "approved": approved,
                    "always_allow": approved,
                },
            )
            assert answer.status_code == 200
            assert answer.json()["always_allow"] is approved
            assert agent.responded[-1] == (approved, "call-perm-1", approved)
            response = await asyncio.wait_for(stream_task, timeout=5)
            assert response.status_code == 200
            events = [
                json.loads(line[6:])
                for line in response.text.splitlines()
                if line.startswith("data: ")
            ]
            assert "permission_request" in [event["type"] for event in events]
            result = next(event for event in events if event["type"] == "tool_result")
            assert result["is_error"] is expected_error
            assert ("Permission denied" in result["content"]) is expected_error
            final = next(event for event in events if event["type"] == "final_response")
            assert final["text"] == "done"

    @pytest.mark.asyncio
    async def test_permission_without_pending_request_returns_conflict(
        self, web_settings, monkeypatch
    ):
        FakeAgent.instances.clear()
        monkeypatch.setattr(server_app, "Agent", FakePermissionAgent)
        app = server_app.create_app(web_settings)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            await client.post("/api/auth/login", json={"password": "test-pass"})
            response = await client.post(
                "/api/chat/permission",
                json={
                    "session_id": "web-perm-404",
                    "tool_use_id": "x",
                    "approved": True,
                },
            )
            assert response.status_code in (404, 409)


class TestFilePreview:
    def test_html_report_preview_returns_kind_html(self, web_settings, tmp_path):
        (tmp_path / "reports").mkdir()
        report = tmp_path / "reports" / "lib.html"
        report.write_text(
            "<!DOCTYPE html><html><body><h1>报告</h1></body></html>", encoding="utf-8"
        )
        app = server_app.create_app(web_settings)
        with TestClient(app) as client:
            _login(client)
            response = client.get("/api/preview", params={"path": "reports/lib.html"})
            assert response.status_code == 200
            payload = response.json()
            assert payload["kind"] == "html"
            assert "<h1>报告</h1>" in payload["content"]

    def test_preview_outside_roots_is_forbidden(self, web_settings, tmp_path):
        (tmp_path / "outside.txt").write_text("secret", encoding="utf-8")
        app = server_app.create_app(web_settings)
        with TestClient(app) as client:
            _login(client)
            response = client.get("/api/preview", params={"path": "outside.txt"})
            assert response.status_code == 403


class TestDataApi:
    def test_overview_tables_and_relationship_actions(self, web_settings, tmp_path):
        catalog_path = Path(web_settings.data.catalog_path)
        catalog = DataCatalog(catalog_path)
        source_id = catalog.ensure_source(
            "shop",
            dialect="sqlite",
            url_masked="sqlite:///tmp/shop.db",
            description="演示商店库",
            read_only=True,
        )
        catalog.mark_surveyed("shop")
        table_id = catalog.upsert_table(source_id, "", "orders", comment="订单表")
        catalog.upsert_column(
            table_id, ColumnMeta(name="id", type="INTEGER", primary_key=True, nullable=False)
        )
        catalog.upsert_column(table_id, ColumnMeta(name="amount", type="REAL", comment="金额"))
        relation_id = catalog.upsert_relationship(
            source_id,
            ("", "orders", ["customer_id"]),
            ("", "customers", ["id"]),
            "n:1",
            0.9,
            [{"kind": "fk"}],
            status="candidate",
        )
        catalog.record_query_run("shop", "SELECT 1", "ok", rows=1, latency_ms=4)
        catalog.add_data_gap("缺少客户画像", "shop", "customers.profile", "补充数据")

        semantic = SemanticStore(web_settings.data.semantic_dir)
        semantic.save_metric(
            MetricDefinition(
                name="gmv",
                display_name="GMV",
                expression="SUM(orders.amount)",
                source="shop",
                aliases=["成交额"],
            )
        )
        (tmp_path / "knowledge" / "shop").mkdir(parents=True)
        (tmp_path / "knowledge" / "shop" / "glossary.md").write_text("# 口径\nGMV",
                                                                  encoding="utf-8")

        app = server_app.create_app(web_settings)
        with TestClient(app) as client:
            _login(client)
            overview = client.get("/api/data/overview")
            assert overview.status_code == 200
            data = overview.json()
            assert data["stats"]["sources"] == 1
            assert data["stats"]["tables"] == 1
            assert data["stats"]["metrics"] == 1
            assert data["stats"]["pending_relationships"] == 1
            assert data["stats"]["knowledge_docs"] == 1
            assert data["sources"][0]["name"] == "shop"
            assert data["sources"][0]["url_masked"] == "sqlite:///tmp/shop.db"
            assert data["pending_relationships"][0]["id"] == relation_id
            assert data["metrics"][0]["name"] == "gmv"
            assert data["recent_runs"][0]["status"] == "ok"
            assert data["data_gaps"][0]["request"] == "缺少客户画像"

            tables = client.get("/api/data/sources/shop/tables")
            assert tables.status_code == 200
            assert tables.json()["tables"][0]["table_name"] == "orders"
            assert client.get("/api/data/sources/nope/tables").status_code == 404

            detail = client.get("/api/data/table", params={"source": "shop", "table": "orders"})
            assert detail.status_code == 200
            columns = detail.json()["columns"]
            assert {column["name"] for column in columns} == {"id", "amount"}
            assert next(column for column in columns if column["name"] == "id")["primary_key"]
            assert client.get(
                "/api/data/table", params={"source": "shop", "table": "missing"}
            ).status_code == 404

            pending = client.get("/api/data/relationships", params={"status": "candidate"})
            assert pending.status_code == 200
            assert len(pending.json()["relationships"]) == 1

            confirmed = client.post(
                f"/api/data/relationships/{relation_id}", json={"status": "confirmed"}
            )
            assert confirmed.status_code == 200
            assert confirmed.json()["status"] == "confirmed"
            saved = catalog.list_relationships("shop")[0]
            assert saved["status"] == "confirmed"
            assert saved["confirmed_by"] == "web"

            rejected = client.post(
                f"/api/data/relationships/{relation_id}", json={"status": "rejected"}
            )
            assert rejected.status_code == 200
            assert catalog.list_relationships("shop")[0]["status"] == "rejected"

            assert client.post(
                f"/api/data/relationships/{relation_id}", json={"status": "pending"}
            ).status_code == 400
            assert client.post(
                "/api/data/relationships/99999", json={"status": "confirmed"}
            ).status_code == 404
            assert client.get(
                "/api/data/relationships", params={"status": "bogus"}
            ).status_code == 400


class TestConfirmAnswer:
    """「确认正确」：把会话最近一次成功查询沉淀为可信解法。"""

    @staticmethod
    def _write_session(session_id: str, events: list[dict]) -> None:
        directory = Path("sessions")
        directory.mkdir(exist_ok=True)
        (directory / f"{session_id}.jsonl").write_text(
            "\n".join(json.dumps(event, ensure_ascii=False) for event in events) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def _seed_run(web_settings, sql: str = "SELECT SUM(amount) AS total FROM orders") -> int:
        catalog = DataCatalog(Path(web_settings.data.catalog_path))
        catalog.ensure_source(
            "shop", dialect="sqlite", url_masked="sqlite:///tmp/shop.db", read_only=True
        )
        return catalog.record_query_run("shop", sql, "ok", rows=1, latency_ms=5)

    def test_confirm_promotes_latest_successful_run(self, web_settings):
        run_id = self._seed_run(web_settings)
        session_id = "web-confirm-0001"
        self._write_session(
            session_id,
            [
                {"type": "user_message", "content": "本月成交总额是多少？"},
                {"type": "tool_use", "tool_name": "some_tool", "tool_use_id": "t1"},
                {
                    "type": "tool_result",
                    "tool_use_id": "t1",
                    "is_error": False,
                    "content": json.dumps({"run_id": run_id, "row_count": 1}),
                },
                {"type": "final_response", "text": "总额 537 元"},
            ],
        )
        app = server_app.create_app(web_settings)
        with TestClient(app) as client:
            _login(client)
            response = client.post("/api/chat/confirm", json={"session_id": session_id})
            assert response.status_code == 200
            body = response.json()
            assert body["ok"] is True
            assert body["question"] == "本月成交总额是多少？"
            assert body["sql"] == "SELECT SUM(amount) AS total FROM orders"
            assert body["source"] == "shop"
            assert body["id"] > 0
            assert "recipe" in body["hint"]

    def test_confirm_uses_explicit_run_and_saves_metric(self, web_settings):
        run_id = self._seed_run(web_settings)
        session_id = "web-confirm-0002"
        self._write_session(session_id, [{"type": "user_message", "content": "其它问题"}])
        app = server_app.create_app(web_settings)
        with TestClient(app) as client:
            _login(client)
            response = client.post(
                "/api/chat/confirm",
                json={
                    "session_id": session_id,
                    "run_id": run_id,
                    "question": "订单金额合计",
                    "metric_name": "gmv",
                    "expression": "SUM(orders.amount)",
                    "display_name": "GMV",
                },
            )
            assert response.status_code == 200
            body = response.json()
            assert body["question"] == "订单金额合计"
            assert body["metric"]["name"] == "gmv"
        metrics = SemanticStore(web_settings.data.semantic_dir).metrics_for("shop")
        assert [metric.name for metric in metrics] == ["gmv"]

    def test_confirm_without_any_run_is_conflict(self, web_settings):
        session_id = "web-confirm-0003"
        self._write_session(session_id, [{"type": "user_message", "content": "只是聊天"}])
        app = server_app.create_app(web_settings)
        with TestClient(app) as client:
            _login(client)
            response = client.post("/api/chat/confirm", json={"session_id": session_id})
            assert response.status_code == 409
            assert "可沉淀" in response.json()["detail"]

    def test_confirm_rejects_failed_run(self, web_settings):
        catalog = DataCatalog(Path(web_settings.data.catalog_path))
        catalog.ensure_source(
            "shop", dialect="sqlite", url_masked="sqlite:///tmp/shop.db", read_only=True
        )
        run_id = catalog.record_query_run("shop", "SELECT 1", "error", error="boom")
        app = server_app.create_app(web_settings)
        with TestClient(app) as client:
            _login(client)
            response = client.post(
                "/api/chat/confirm",
                json={"session_id": "web-confirm-0004", "run_id": run_id, "question": "x"},
            )
            assert response.status_code == 400
            assert "status 'error'" in response.json()["detail"]

    def test_last_query_run_tolerates_truncated_json(self, web_settings):
        store = SessionStore(Path("sessions"), Path(".").resolve())
        session_id = "web-confirm-0005"
        self._write_session(
            session_id,
            [
                {"type": "user_message", "content": "上一轮问题"},
                {
                    "type": "tool_result",
                    "is_error": False,
                    "content": '{"source": "shop", "run_id": 42, "preview": "<<<DATA ...',
                },
            ],
        )
        found = store.last_query_run(session_id)
        assert found == {"run_id": 42, "question": "上一轮问题"}
