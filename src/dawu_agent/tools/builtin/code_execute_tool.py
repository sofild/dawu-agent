"""Code execution tool for running Python scripts in a sandboxed subprocess."""

from __future__ import annotations

import ast
import re
import uuid
from pathlib import Path
from typing import Any

from dawu_agent.security.sandbox import SandboxManager
from dawu_agent.tools.base import ConcurrencyMode, Tool, ToolCategory, ToolResult

# Database drivers/clients that must never be reached from ad-hoc scripts:
# external sources are governed by the read-only executor (SQLGuard + ledger +
# PII masking), and direct connects bypass every one of those controls.
_DB_MODULES = frozenset({
    "pymysql",
    "MySQLdb",
    "mysql",
    "mysql.connector",
    "psycopg",
    "psycopg2",
    "asyncpg",
    "sqlalchemy",
    "sqlite3",
    "duckdb",
    "pyodbc",
    "cx_Oracle",
    "oracledb",
    "aiomysql",
    "asyncmy",
    "pymssql",
})

# Text fallback for code that fails to parse or hides the import (e.g. via
# importlib / __import__): driver names and explicit connect() calls.
_DB_TEXT_RE = re.compile(
    r"(?:"
    + "|".join(re.escape(m) for m in sorted(_DB_MODULES, key=len, reverse=True))
    + r"|create_engine\s*\(|\.connect\s*\(|connect\s*\(\s*(?:host|user|password|db|database)\s*=)"
    , re.DOTALL,
)


def _dotted_module(node: ast.expr) -> list[str]:
    """Possible dotted paths for an import target (``mysql.connector`` etc.)."""
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        return [*_dotted_module(node.value), node.attr]
    return []


def find_db_access(code: str) -> list[str]:
    """Return the database-access hints found in ``code`` (empty when clean).

    Parses the AST first (so a plain-text mention in a string literal does not
    trigger), then falls back to a text scan when the source cannot be parsed.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        match = _DB_TEXT_RE.search(code or "")
        return [match.group(0)] if match else []
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                head = alias.name.split(".")[0]
                if alias.name in _DB_MODULES or head in _DB_MODULES:
                    hits.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            head = module.split(".")[0]
            if module in _DB_MODULES or head in _DB_MODULES:
                hits.append(module)
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name in {"connect", "create_engine", "create_async_engine"}:
                calls_connect = any(
                    isinstance(arg, ast.keyword)
                    and arg.arg in {"host", "user", "password", "db", "database", "dsn"}
                    for arg in node.keywords
                )
                if calls_connect or name != "connect":
                    hits.append(f"{name}()")
    return sorted(set(hits))


class PythonExecuteTool(Tool):
    """Execute Python code in a sandboxed subprocess for complex data analysis.

    Writes code to a temporary script in the workspace, executes it via
    subprocess, and returns stdout/stderr. The script is cleaned up after
    execution.

    Use this when data_query's pandas expressions are insufficient, e.g.:
    - Multi-step data transformations
    - Statistical modeling (regression, clustering, etc.)
    - Complex aggregations with custom logic
    - Machine learning inference
    """

    # Default workspace directory for scripts
    WORKSPACE_DIR = "./workspace"

    @property
    def name(self) -> str:
        return "python_execute"

    @property
    def description(self) -> str:
        return (
            "Execute Python code in a sandboxed subprocess for complex data analysis "
            "and statistical computations. Use this when data_query is insufficient "
            "for multi-step transformations, statistical modeling, or custom logic.\n"
            "Do NOT connect to databases from this tool (no pymysql/psycopg/sqlite3/"
            "sqlalchemy/duckdb calls): external sources must go through "
            "run_readonly_sql / data_plan_and_execute / survey_datasource, and local "
            "CSV/Excel files through data_query.\n"
            "The code runs in an isolated subprocess with timeout protection.\n"
            "Output via print() will be captured and returned.\n"
            "Parameters:\n"
            "  - code (string, required): Python source code to execute\n"
            "  - timeout (integer, optional): Max execution seconds (default: 60)\n"
            "  - save_result (boolean, optional): Save stdout to a file (default: false)\n"
            "  - result_path (string, optional): Path to save result file\n"
            "Returns: stdout, stderr, and exit_code of the execution"
        )

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python source code to execute. Use print() for output.",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Maximum execution time in seconds (default: 60)",
                },
                "save_result": {
                    "type": "boolean",
                    "description": "Whether to save stdout to a file for later use",
                },
                "result_path": {
                    "type": "string",
                    "description": "Path to save the result file (required if save_result is true)",
                },
            },
            "required": ["code"],
        }

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.DATA

    @property
    def concurrency_mode(self) -> ConcurrencyMode:
        # Writing files + executing subprocess — must be serialized
        return ConcurrencyMode.WRITE

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        code = arguments.get("code", "")
        if not code or not code.strip():
            return ToolResult.error("No code provided to execute")

        db_hits = find_db_access(code)
        if db_hits:
            return ToolResult.error(
                "Database access from python_execute is blocked (found: "
                f"{', '.join(db_hits)}). Use run_readonly_sql / data_plan_and_execute / "
                "survey_datasource for external databases, or data_query for local "
                "CSV/Excel files."
            )

        timeout = arguments.get("timeout", 60)
        save_result = arguments.get("save_result", False)
        result_path = arguments.get("result_path", "")

        if save_result and not result_path:
            return ToolResult.error("result_path is required when save_result is true")

        # Generate a unique script filename
        script_name = f"tmp_{uuid.uuid4().hex[:12]}.py"
        # Absolute: the command below runs with the script's own directory as
        # workdir, so a relative path would resolve to workspace/workspace/...
        script_path = Path(self.WORKSPACE_DIR).resolve() / script_name

        # Ensure workspace directory exists
        script_path.parent.mkdir(parents=True, exist_ok=True)

        # Initialize sandbox manager for path validation and execution
        sandbox = SandboxManager(
            isolation_level="path",
            allowed_paths=["./workspace", "./data", "./uploads"],
            resource_limits={"cpu": "1.0", "memory": "512m", "timeout": str(timeout)},
        )

        try:
            # Validate the script path is within allowed directories
            path_decision = sandbox.validate_path(str(script_path), "write")
            if not path_decision.allowed:
                return ToolResult.error(f"Script path denied: {path_decision.reason}")

            # Write the code to the script file
            script_path.write_text(code, encoding="utf-8")

            # Execute via sandbox subprocess
            result = await sandbox.execute(
                command=f"python {script_path}",
                workdir=str(script_path.parent),
            )

            exit_code = result.get("exit_code", -1)
            stdout = result.get("stdout", "")
            stderr = result.get("stderr", "")

            # Build output
            output_parts = []
            if stdout:
                output_parts.append(f"[stdout]\n{stdout.rstrip()}")
            if stderr:
                output_parts.append(f"[stderr]\n{stderr.rstrip()}")
            if not output_parts:
                output_parts.append("[no output]")

            output = f"Exit code: {exit_code}\n\n" + "\n\n".join(output_parts)

            # Save result to file if requested
            if save_result and exit_code == 0 and stdout:
                try:
                    out_path = Path(result_path)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    out_path.write_text(stdout, encoding="utf-8")
                    output += f"\n\nResult saved to: {result_path}"
                except Exception as e:
                    output += f"\n\nFailed to save result: {e}"

            return ToolResult.ok(output)

        except Exception as e:
            return ToolResult.error(f"Code execution failed: {e}")

        finally:
            # Clean up the temporary script file
            try:
                if script_path.exists():
                    script_path.unlink()
            except OSError:
                pass
