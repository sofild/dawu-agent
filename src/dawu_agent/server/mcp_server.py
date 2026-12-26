"""Data MCP server (P5): expose the data service to any MCP client.

Runs the same :class:`Tool` objects the agent uses, so an external MCP client
(Claude Desktop, another agent, a notebook) gets identical guarding, budgeting
and PII masking. Start it with::

    python -m dawu_agent.server.mcp_server            # stdio transport
    python -m dawu_agent.server.mcp_server --http     # streamable HTTP

The server is read-only by construction: every exposed tool lives in
``READ_ONLY_TOOLS`` and every SQL statement passes the guard. Raw SQL
(``run_readonly_sql``) and cross-source joins are intentionally not exposed —
MCP clients go through the intent pipeline like the agent does.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dawu_agent.config.loader import ConfigLoader, Settings
from dawu_agent.data.context import DataSubsystem
from dawu_agent.tools.base import Tool, ToolResult
from dawu_agent.tools.builtin.data_tools import DataVisualizeTool
from dawu_agent.tools.builtin.db_tools import (
    DataCheckAvailabilityTool,
    DataPlanAndExecuteTool,
    DescribeTableTool,
    ListSourcesTool,
    ProfileColumnTool,
    SearchCatalogTool,
)

# MCP tool name → factory building the agent tool for a given subsystem.
EXPOSED: dict[str, Callable[[DataSubsystem], Tool]] = {
    "list_sources": ListSourcesTool,
    "catalog_search": SearchCatalogTool,
    "catalog_describe_table": DescribeTableTool,
    "data_check_availability": DataCheckAvailabilityTool,
    "data_plan_and_execute": DataPlanAndExecuteTool,
    "data_profile_column": ProfileColumnTool,
    "viz_render": lambda _subsystem: DataVisualizeTool(),
}


def build_server(subsystem: DataSubsystem) -> Any:
    """Create a FastMCP server whose tools delegate to the agent's data tools."""
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as e:  # pragma: no cover - optional dependency
        raise SystemExit("mcp package missing: pip install 'dawu-agent[mcp]'") from e

    server = FastMCP("dawu-data")

    def _register(name: str, tool: Tool) -> None:
        # FastMCP derives the MCP schema from the handler's signature, so the
        # handler is generated with one explicitly typed parameter per property.
        schema = tool.input_schema
        required = set(schema.get("required", []))
        properties = schema.get("properties", {})
        # Required parameters first so optional (defaulted) ones never precede them.
        ordered = sorted(properties, key=lambda key: key not in required)
        params = ", ".join(
            f"{key}: {_TYPE_NAMES.get(properties[key].get('type', 'string'), 'str')}"
            + ("" if key in required else " = None")
            for key in ordered
        )
        namespace: dict[str, Any] = {"_call": tool.execute, "_dump": _dump}
        source = (
            f"async def handler({params}):\n"
            "    payload = {k: v for k, v in locals().items() if v is not None}\n"
            "    return _dump(await _call(payload))"
        )
        # dont_inherit: keep real type objects (not strings) for FastMCP's introspection.
        code = compile(source, f"<mcp handler {name}>", "exec", dont_inherit=True)
        exec(code, namespace)  # noqa: S102 - source is built from our own schemas
        handler = namespace["handler"]
        handler.__name__ = name
        handler.__doc__ = tool.description
        server.tool(name=name, description=tool.description)(handler)

    for name, build in EXPOSED.items():
        _register(name, build(subsystem))
    return server


_TYPE_NAMES = {
    "string": "str",
    "integer": "int",
    "number": "float",
    "boolean": "bool",
    "array": "list",
    "object": "dict",
}


def _dump(result: ToolResult) -> str:
    payload: dict[str, Any] = {"ok": result.success}
    key = "data" if result.success else "error"
    payload[key] = result.data if result.success else result.error
    return json.dumps(payload, ensure_ascii=False, default=str)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="dawu-mcp", description=__doc__.splitlines()[0])
    parser.add_argument("--http", action="store_true", help="streamable HTTP instead of stdio")
    parser.add_argument("--host", default="", help="override mcp_server.host")
    parser.add_argument("--port", type=int, default=0, help="override mcp_server.port")
    parser.add_argument("--config", default="config", help="config directory")
    parser.add_argument("--env", default="development", help="config environment name")
    args = parser.parse_args(argv)

    settings: Settings = ConfigLoader(config_dir=Path(args.config)).load(env=args.env)
    server = build_server(DataSubsystem.from_settings(settings))
    if args.http:
        server.settings.host = args.host or settings.mcp_server.host
        server.settings.port = args.port or settings.mcp_server.port
        server.run(transport="streamable-http")
    else:
        server.run(transport="stdio")


if __name__ == "__main__":  # pragma: no cover - manual entry point
    main()
