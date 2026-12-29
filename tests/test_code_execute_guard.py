"""python_execute must refuse database connections (governance bypass guard)."""

from __future__ import annotations

import pytest

from dawu_agent.tools.builtin.code_execute_tool import PythonExecuteTool, find_db_access


class TestFindDbAccess:
    def test_detects_pymysql_connect(self):
        hits = find_db_access("import pymysql\npymysql.connect(host='h', user='u', password='p')")
        assert "pymysql" in hits

    @pytest.mark.parametrize(
        "code",
        [
            "import sqlite3\ncon = sqlite3.connect('x.db')",
            "from sqlalchemy import create_engine\ncreate_engine('sqlite:///x.db')",
            "import duckdb\nduckdb.connect()",
            "import MySQLdb",
            "import mysql.connector",
        ],
    )
    def test_detects_other_drivers(self, code):
        assert find_db_access(code)

    @pytest.mark.parametrize(
        "code",
        [
            "import pandas as pd\nprint(pd.DataFrame({'a':[1]}).sum())",
            "text = 'pymysql is a driver name mentioned in a string'\nprint(text)",
            "import json\nprint(json.dumps({'ok': True}))",
        ],
    )
    def test_allows_plain_local_code(self, code):
        assert find_db_access(code) == []


class TestPythonExecuteGuard:
    async def test_blocked_code_never_reaches_subprocess(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        tool = PythonExecuteTool()
        result = await tool.execute(
            {"code": "import pymysql\npymysql.connect(host='h', user='u', password='p')"}
        )
        assert result.error
        assert "blocked" in result.error.lower()
        assert "run_readonly_sql" in result.error
        # No temporary script should be left behind in the workspace.
        workspace = tmp_path / "workspace"
        assert not workspace.exists() or not list(workspace.glob("tmp_*.py"))

    async def test_non_db_code_still_executes(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        tool = PythonExecuteTool()
        result = await tool.execute({"code": "print(6 * 7)"})
        assert result.error is None
        assert "42" in str(result.data)
