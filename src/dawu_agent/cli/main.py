"""Dawu Agent CLI entry point using Typer and Rich."""

from __future__ import annotations

import os

# Disable LiteLLM's remote model-cost-map fetch before any transitive
# import (DSPy -> LiteLLM) reads it. The remote endpoint at
# raw.githubusercontent.com frequently times out from restricted
# networks, producing a noisy WARNING on every agent startup even
# though LiteLLM falls back to a local backup just fine.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import asyncio
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from dawu_agent.config.loader import ConfigLoader
from dawu_agent.observability.telemetry import TelemetryManager

app = typer.Typer(
    name="dawu",
    help="Enterprise AI Agent for data analysis and report generation",
    rich_markup_mode="rich",
)
console = Console()


def _print_banner() -> None:
    """Print the Dawu Agent banner."""
    banner = Text()
    banner.append("╔══════════════════════════════════════╗\n", style="bold cyan")
    banner.append("║     ", style="bold cyan")
    banner.append("Dawu Agent", style="bold yellow")
    banner.append("  v0.1.0     ║\n", style="bold cyan")
    banner.append("║  Enterprise Data Analysis Platform   ║\n", style="bold cyan")
    banner.append("╚══════════════════════════════════════╝", style="bold cyan")
    console.print(banner)


@app.command()
def init(
    path: Path = typer.Option(".", "--path", "-p", help="Project initialization path"),
) -> None:
    """Initialize a new Dawu Agent project."""
    console.print(f"[green]Initializing Dawu Agent project at {path.absolute()}[/green]")
    # Project scaffolding logic here
    console.print("[green]Done! Edit .env and config/ to customize.[/green]")


@app.command()
def run(
    config: Path = typer.Option("config", "--config", "-c", help="Configuration directory"),
    env: str = typer.Option("development", "--env", "-e", help="Environment name"),
    interactive: bool = typer.Option(True, "--interactive/--no-interactive", "-i/-I"),
) -> None:
    """Start the Dawu Agent."""
    _print_banner()

    # Load configuration
    loader = ConfigLoader(config_dir=config)
    settings = loader.load(env=env)

    # Initialize observability
    telemetry = TelemetryManager(settings)
    telemetry.initialize()
    logger = telemetry.logger
    logger.info("dawu_agent.starting", env=env, config_dir=str(config))

    console.print(Panel.fit(
        f"[bold]Environment:[/bold] {env}\n"
        f"[bold]LLM Provider:[/bold] {settings.llm.provider}\n"
        f"[bold]Model:[/bold] {settings.llm.model}\n"
        f"[bold]Multi-Agent:[/bold] {'enabled' if settings.enable_multi_agent else 'disabled'}\n"
        f"[bold]Vector Memory:[/bold] {'enabled' if settings.enable_vector_memory else 'disabled'}",
        title="Configuration",
        border_style="green",
    ))

    if interactive:
        asyncio.run(_interactive_loop(settings, telemetry))
    else:
        console.print("[yellow]Non-interactive mode not yet implemented.[/yellow]")


async def _interactive_loop(settings, telemetry) -> None:
    """Run the interactive agent loop with streaming event output."""
    from dawu_agent.core.agent import Agent

    agent = Agent(settings=settings, telemetry=telemetry)
    await agent.initialize()
    # ASK permission decisions (default mode: write/execute tools) are
    # confirmed on the console by `_stream_to_console`, which answers via
    # `agent.respond_permission()`. The agent waits up to 5 minutes per call.
    agent.set_permission_responder(None, timeout_seconds=300.0)

    session_id = (
        agent._session_log.session_id
        if agent._session_log is not None
        else "n/a"
    )
    detail_log_path = (
        agent._session_log.detail_log_file
        if agent._session_log is not None
        else "n/a"
    )
    console.print(
        f"[dim]session:[/dim] [bold]{session_id}[/bold]    "
        f"[dim]详细日志:[/dim] [bold]{detail_log_path}[/bold]"
    )
    console.print("\n[bold green]Agent ready. Type your message or 'exit' to quit.[/bold green]\n")

    first_interaction = True

    while True:
        try:
            user_input = console.input("[bold blue]You:[/bold blue] ")
            if user_input.lower() in ("exit", "quit", "bye"):
                console.print("[yellow]Shutting down...[/yellow]")
                await agent.shutdown()
                break
            if not user_input.strip():
                console.print("[yellow]请输入内容（直接回车不会触发 Agent）[/yellow]\n")
                continue

            with telemetry.tracer.start_as_current_span("agent.turn") as span:
                span.set_attribute("user.input_length", len(user_input))
                final_text = await _stream_to_console(
                    agent, user_input, telemetry,
                    continue_session=not first_interaction,
                )

            first_interaction = False

            # Final aggregated response, kept visually distinct from the
            # intermediate streaming text already printed.
            console.print(f"\n[bold green]Agent:[/bold green] {final_text}\n")

        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted. Goodbye![/yellow]")
            await agent.shutdown()
            break
        except Exception as e:
            telemetry.logger.error("agent.error", error=str(e))
            console.print(f"[red]Error: {e}[/red]")


async def _stream_to_console(
    agent, user_input: str, telemetry, *, continue_session: bool = False,
) -> str:
    """Consume `agent.run_stream()` and print key events as they happen.

    Returns the final aggregated response text (joined from all is_final=True
    AssistantTextEvent and FinalResponseEvent payloads). Final response is
    NOT printed here so the caller can render it with its own framing.
    """
    from dawu_agent.core.events import (
        AssistantTextEvent,
        CompactionEvent,
        ErrorEvent,
        FinalResponseEvent,
        PermissionRequestEvent,
        StateChangeEvent,
        ToolResultEvent,
        ToolUseEvent,
        TurnStartEvent,
    )

    final_parts: list[str] = []
    printed_first_assistant_text = False
    spinner_ctx = console.status("[bold cyan]Agent 思考中...[/bold cyan]", spinner="dots")

    with spinner_ctx:
        try:
            async for event in agent.run_stream(
                user_input, continue_session=continue_session,
            ):
                if isinstance(event, StateChangeEvent):
                    # Quiet — just show transitions to running/idle/error.
                    if event.new in ("running", "idle", "error", "expired", "paused"):
                        spinner_ctx.update(f"[bold cyan]Agent {event.new}...[/bold cyan]")

                elif isinstance(event, TurnStartEvent):
                    console.print(f"[bold cyan]── Turn {event.turn} ──[/bold cyan]")

                elif isinstance(event, AssistantTextEvent):
                    if event.is_final:
                        final_parts.append(event.content)
                    else:
                        # Do NOT echo raw LLM chunks here — they arrive one
                        # fragment per line (`报告。\n`, `---\n`, …) and
                        # produce the vertical scattered noise the user
                        # complained about. Instead just bump the spinner
                        # status once to "正在生成回复..." and let the final
                        # consolidated answer render after the run ends.
                        if not printed_first_assistant_text:
                            spinner_ctx.update("[bold cyan]正在生成回复...[/bold cyan]")
                            printed_first_assistant_text = True

                elif isinstance(event, ToolUseEvent):
                    arg_preview = str(event.tool_input)
                    if len(arg_preview) > 120:
                        arg_preview = arg_preview[:120] + "…"
                    spinner_ctx.stop()
                    try:
                        console.print(
                            f"[yellow]🔧 调用工具:[/yellow] "
                            f"[bold]{event.tool_name}[/bold] [dim]({arg_preview})[/dim]"
                        )
                    finally:
                        spinner_ctx.start()

                elif isinstance(event, ToolResultEvent):
                    content = event.content or ""
                    spinner_ctx.stop()
                    try:
                        # markup=False so LLM-produced content (which can
                        # contain Rich look-alikes like `**` or `[/dim]`)
                        # is not interpreted as console markup.
                        preview = content[:200]
                        if len(content) > 200:
                            preview += "…"
                        if event.is_error:
                            console.print(
                                "[red]❌ 工具失败:[/red] ", end=""
                            )
                            console.print(preview, markup=False, highlight=False)
                        else:
                            console.print(
                                "[dim]📦 结果(前 200 字):[/dim] ", end=""
                            )
                            console.print(preview, markup=False, highlight=False)
                    finally:
                        spinner_ctx.start()

                elif isinstance(event, CompactionEvent):
                    spinner_ctx.stop()
                    try:
                        console.print(f"[dim]🗜 上下文压缩: {event.detail}[/dim]")
                    finally:
                        spinner_ctx.start()

                elif isinstance(event, PermissionRequestEvent):
                    spinner_ctx.stop()
                    try:
                        from rich.prompt import Prompt

                        arg_preview = str(event.tool_input)
                        if len(arg_preview) > 160:
                            arg_preview = arg_preview[:160] + "…"
                        choice = Prompt.ask(
                            f"[yellow]🔐 请求执行工具[/yellow] [bold]{event.tool_name}[/bold] "
                            f"[dim]({arg_preview})[/dim]\n"
                            f"[dim]原因: {event.reason}[/dim]\n"
                            "允许执行？[bold]y[/bold]=允许一次 / "
                            "[bold]a[/bold]=本会话始终允许 / [bold]n[/bold]=拒绝",
                            choices=["y", "a", "n"],
                            default="n",
                        )
                        approved = choice in ("y", "a")
                        agent.respond_permission(
                            approved,
                            tool_use_id=event.tool_use_id,
                            always_allow=choice == "a",
                        )
                        if choice == "a":
                            console.print(
                                f"[green]✓ 已允许，本会话内不再询问 {event.tool_name}[/green]"
                            )
                        elif approved:
                            console.print("[green]✓ 已允许[/green]")
                        else:
                            console.print("[red]✗ 已拒绝[/red]")
                    finally:
                        spinner_ctx.start()

                elif isinstance(event, ErrorEvent):
                    detail = event.detail or ""
                    spinner_ctx.stop()
                    try:
                        console.print(
                            f"[red]⚠ {event.error_type}[/red] "
                            f"[dim](turn={event.turn}, action={event.action})[/dim] ",
                            end="",
                        )
                        console.print(detail[:200], markup=False, highlight=False)
                    finally:
                        spinner_ctx.start()
                    telemetry.logger.error(
                        "agent.event_error",
                        error_type=event.error_type,
                        detail=detail,
                        turn=event.turn,
                    )

                elif isinstance(event, FinalResponseEvent) and event.text:
                    final_parts.append(event.text)
        except Exception as e:
            # Re-raise so the outer loop's handler can log/display it; we
            # also surface a single line so the user knows the run aborted.
            console.print(f"[red]⚠ 流式中断: {e}[/red]")
            telemetry.logger.error("agent.stream_error", error=str(e))
            raise

    if printed_first_assistant_text or final_parts:
        # The final reply is rendered with its own "Agent: …" prefix by the
        # caller, so just leave a blank line for visual separation.
        console.print("")

    return "".join(final_parts)


@app.command()
def server(
    host: str = typer.Option("0.0.0.0", "--host", "-h"),
    port: int = typer.Option(8000, "--port", "-p"),
    config: Path = typer.Option("config", "--config", "-c"),
) -> None:
    """Start the Dawu Agent API server."""
    import uvicorn

    from dawu_agent.server.app import create_app

    loader = ConfigLoader(config_dir=config)
    settings = loader.load()
    app = create_app(settings)

    console.print(f"[green]Starting server on {host}:{port}[/green]")
    uvicorn.run(app, host=host, port=port)


@app.command()
def health() -> None:
    """Check agent health status."""
    console.print("[green]Health check: OK[/green]")
    # TODO: Implement actual health checks


# ── `dawu catalog …` — data catalog curation (链路 A 的确认检查点) ────────

catalog_app = typer.Typer(
    name="catalog",
    help="调研数据源、查看并确认表关系（只有 confirmed 关系会用于自动 JOIN）",
    rich_markup_mode="rich",
)
app.add_typer(catalog_app)


def _load_data_subsystem(config: Path, env: str):
    from dawu_agent.config.loader import ConfigLoader
    from dawu_agent.data.context import DataSubsystem

    settings = ConfigLoader(config_dir=config).load(env=env)
    return DataSubsystem.from_settings(settings), settings


@catalog_app.command("survey")
def catalog_survey(
    source: str = typer.Argument("", help="Data source name (see `dawu catalog sources`)"),
    all_sources: bool = typer.Option(False, "--all", help="Survey every configured source"),
    include_schemas: str = typer.Option(
        "", "--include-schemas", help="Comma-separated schemas to survey (default: source's own DB)"
    ),
    config: Path = typer.Option("config", "--config", "-c"),
    env: str = typer.Option("development", "--env", "-e"),
) -> None:
    """Run the offline survey (discover → profile → relationships → semantic → archive)."""
    from rich.table import Table

    from dawu_agent.data.survey import DataSurveyor

    subsystem, _ = _load_data_subsystem(config, env)
    sources = subsystem.manager.list_sources()
    names = [s["name"] for s in sources]
    targets = names if all_sources else [source]
    if not all_sources and source not in names:
        console.print(f"[red]Unknown source '{source}'. Known: {', '.join(names)}[/red]")
        raise typer.Exit(code=1)

    surveyor = DataSurveyor(
        subsystem.manager,
        subsystem.catalog,
        base_dir=subsystem.base_dir,
        knowledge_dir=subsystem.knowledge.root,
        sample_rows=subsystem.sample_rows,
    )
    scoped = [s.strip() for s in include_schemas.split(",") if s.strip()]
    for name in targets:
        console.print(f"[bold cyan]Surveying[/bold cyan] {name} …")
        report = surveyor.survey(name, include_schemas=scoped or None)
        table = Table(title=f"Survey report — {name} ({report.version})", border_style="cyan")
        table.add_column("item")
        table.add_column("value")
        table.add_row("schemas", ", ".join(report.schemas))
        table.add_row("tables", str(report.tables))
        table.add_row("columns", str(report.columns))
        table.add_row("relationships", str(report.relationships))
        table.add_row("pending confirmations", str(report.pending_confirmations))
        if report.added_tables:
            table.add_row("added tables", ", ".join(report.added_tables))
        if report.removed_tables:
            table.add_row("removed tables", ", ".join(report.removed_tables))
        if report.pruned_tables:
            table.add_row("pruned out-of-scope", f"{len(report.pruned_tables)} table(s)")
        if report.doc_conflicts:
            table.add_row("doc conflicts", "\n".join(report.doc_conflicts))
        console.print(table)
        console.print(f"[dim]data map:[/dim] {report.files.get('data_map', '')}")
        console.print(f"[dim]handbook:[/dim] {report.files.get('query_handbook', '')}")
        if report.pending_confirmations:
            console.print(
                f"[yellow]{report.pending_confirmations} 条候选关系待确认："
                f"`dawu catalog pending {name}` 查看后用 `dawu catalog confirm <id>`[/yellow]"
            )


@catalog_app.command("sources")
def catalog_sources(
    config: Path = typer.Option("config", "--config", "-c"),
    env: str = typer.Option("development", "--env", "-e"),
) -> None:
    """List configured data sources (URLs are password-masked)."""
    from rich.table import Table

    subsystem, _ = _load_data_subsystem(config, env)
    table = Table(title="Data sources", border_style="cyan")
    for column in ("name", "url", "dialect", "read_only", "surveyed"):
        table.add_column(column)
    for source in subsystem.manager.list_sources():
        surveyed = "✓" if subsystem.catalog.get_source_id(source["name"]) is not None else ""
        table.add_row(
            source["name"], source["url"], source["dialect"], str(source["read_only"]), surveyed
        )
    console.print(table)


@catalog_app.command("sync-sources")
def catalog_sync_sources(
    config: Path = typer.Option("config", "--config", "-c"),
    env: str = typer.Option("development", "--env", "-e"),
) -> None:
    """Backfill catalog source rows (dialect/url/description) from sources.json."""
    subsystem, _ = _load_data_subsystem(config, env)
    updated = 0
    for source in subsystem.manager.list_sources():
        subsystem.catalog.ensure_source(
            source["name"],
            dialect=source.get("dialect", ""),
            url_masked=source.get("url", ""),
            description=source.get("description", ""),
            read_only=bool(source.get("read_only", True)),
        )
        subsystem.catalog.update_source_meta(
            source["name"],
            dialect=source.get("dialect", ""),
            url_masked=source.get("url", ""),
            description=source.get("description", ""),
            read_only=bool(source.get("read_only", True)),
        )
        updated += 1
    console.print(f"[green]Synced {updated} data source(s) into the catalog.[/green]")


@catalog_app.command("pending")
def catalog_pending(
    source: str = typer.Argument("", help="Restrict to one source"),
    config: Path = typer.Option("config", "--config", "-c"),
    env: str = typer.Option("development", "--env", "-e"),
) -> None:
    """List candidate relationships awaiting human confirmation."""
    from rich.table import Table

    subsystem, _ = _load_data_subsystem(config, env)
    rows = [
        r
        for r in subsystem.catalog.list_relationships(source_name=source, status="candidate")
        if float(r["confidence"]) < 0.8
    ]
    if not rows:
        console.print("[green]No pending relationship confirmations.[/green]")
        return
    table = Table(title="Pending relationship confirmations", border_style="yellow")
    for column in ("id", "source", "src", "dst", "confidence", "evidence"):
        table.add_column(column)
    for rel in rows:
        evidence = ", ".join(
            str(e.get("kind")) if isinstance(e, dict) else str(e) for e in rel["evidence"]
        )
        table.add_row(
            str(rel["id"]),
            str(rel["source_name"]),
            f"{rel['src_table']}.{rel['src_columns'][0]}",
            f"{rel['dst_table']}.{rel['dst_columns'][0]}",
            f"{float(rel['confidence']):.2f}",
            evidence,
        )
    console.print(table)
    console.print("[dim]确认：dawu catalog confirm <id>   拒绝：dawu catalog reject <id>[/dim]")


@catalog_app.command("confirm")
def catalog_confirm(
    rel_id: int = typer.Argument(...),
    by: str = typer.Option("cli", "--by", help="Who confirmed (recorded in the catalog)"),
    config: Path = typer.Option("config", "--config", "-c"),
    env: str = typer.Option("development", "--env", "-e"),
) -> None:
    """Promote a relationship to `confirmed` so it may drive automatic JOINs."""
    subsystem, _ = _load_data_subsystem(config, env)
    if subsystem.catalog.set_relationship_status(rel_id, "confirmed", confirmed_by=by):
        console.print(f"[green]Relationship #{rel_id} confirmed.[/green]")
    else:
        console.print(f"[red]Relationship #{rel_id} not found.[/red]")
        raise typer.Exit(code=1)


@catalog_app.command("reject")
def catalog_reject(
    rel_id: int = typer.Argument(...),
    by: str = typer.Option("cli", "--by"),
    config: Path = typer.Option("config", "--config", "-c"),
    env: str = typer.Option("development", "--env", "-e"),
) -> None:
    """Reject a relationship candidate; re-surveys will not resurrect it."""
    subsystem, _ = _load_data_subsystem(config, env)
    if subsystem.catalog.set_relationship_status(rel_id, "rejected", confirmed_by=by):
        console.print(f"[green]Relationship #{rel_id} rejected.[/green]")
    else:
        console.print(f"[red]Relationship #{rel_id} not found.[/red]")
        raise typer.Exit(code=1)


@catalog_app.command("search")
def catalog_search(
    keyword: str = typer.Argument(...),
    source: str = typer.Argument(""),
    config: Path = typer.Option("config", "--config", "-c"),
    env: str = typer.Option("development", "--env", "-e"),
) -> None:
    """Search tables and columns by keyword (name, comment, business name)."""
    from rich.table import Table

    subsystem, _ = _load_data_subsystem(config, env)
    hits = subsystem.catalog.search(keyword, source_name=source)
    if not hits:
        console.print(f"[yellow]No catalog hits for '{keyword}'.[/yellow]")
        return
    table = Table(title=f"Catalog hits — '{keyword}'", border_style="cyan")
    for column in ("table", "column", "role", "pii", "comment"):
        table.add_column(column)
    for hit in hits[:50]:
        table.add_row(
            f"{hit['schema_name'] + '.' if hit['schema_name'] else ''}{hit['table_name']}",
            str(hit["column_name"] or ""),
            str(hit["semantic_role"] or ""),
            "🔒" if hit["pii"] else "",
            str(hit["column_comment"] or hit["table_comment"] or ""),
        )
    console.print(table)


@catalog_app.command("link")
def catalog_link(
    left: str = typer.Option(..., "--left", help="source.table(column[,column])"),
    right: str = typer.Option(..., "--right", help="source.table(column[,column])"),
    note: str = typer.Option("", "--note"),
    config: Path = typer.Option("config", "--config", "-c"),
    env: str = typer.Option("development", "--env", "-e"),
) -> None:
    """Register a cross-source key pair, e.g. --left crm.users(id) --right shop.orders(user_id)."""
    subsystem, _ = _load_data_subsystem(config, env)
    parsed = []
    for spec in (left, right):
        source, _, rest = spec.partition(".")
        table, _, cols = rest.partition("(")
        if not source or not table or not cols.strip(")"):
            raise typer.BadParameter(f"expected source.table(column[,column]), got '{spec}'")
        parsed.append((source, table.strip(), [c.strip() for c in cols.strip(")").split(",")]))
    a, b = parsed
    link_id = subsystem.catalog.add_cross_source_link(*a, *b, note=note)
    console.print(f"[green]cross-source link #{link_id} registered[/green]")
    console.print(f"[dim]{a[0]}.{a[1]}{tuple(a[2])} ↔ {b[0]}.{b[1]}{tuple(b[2])}[/dim]")


@catalog_app.command("links")
def catalog_links(
    source: str = typer.Argument(""),
    config: Path = typer.Option("config", "--config", "-c"),
    env: str = typer.Option("development", "--env", "-e"),
) -> None:
    """List registered cross-source key pairs."""
    from rich.table import Table

    subsystem, _ = _load_data_subsystem(config, env)
    links = subsystem.catalog.list_cross_source_links(source)
    if not links:
        console.print("[yellow]No cross-source links.[/yellow]")
        return
    table = Table(title="Cross-source links", border_style="cyan")
    for column in ("id", "a", "b", "status", "note"):
        table.add_column(column)
    for link in links:
        table.add_row(
            str(link["id"]),
            f"{link['source_a']}.{link['table_a']}{tuple(link['columns_a'])}",
            f"{link['source_b']}.{link['table_b']}{tuple(link['columns_b'])}",
            str(link["status"]),
            str(link["note"] or ""),
        )
    console.print(table)


@catalog_app.command("snapshot")
def catalog_snapshot(
    label: str = typer.Argument("manual", help="Label for the snapshot"),
    config: Path = typer.Option("config", "--config", "-c"),
    env: str = typer.Option("development", "--env", "-e"),
) -> None:
    """Snapshot the catalog DB (take one before a risky survey or rollback)."""
    subsystem, _ = _load_data_subsystem(config, env)
    path = subsystem.catalog.snapshot(label)
    console.print(f"[green]snapshot written:[/green] {path}")


@catalog_app.command("snapshots")
def catalog_snapshots(
    config: Path = typer.Option("config", "--config", "-c"),
    env: str = typer.Option("development", "--env", "-e"),
) -> None:
    """List catalog snapshots, newest first."""
    from rich.table import Table

    subsystem, _ = _load_data_subsystem(config, env)
    snapshots = subsystem.catalog.list_snapshots()
    if not snapshots:
        console.print("[yellow]No snapshots yet (`dawu catalog snapshot before-upgrade`).[/yellow]")
        return
    table = Table(title="Catalog snapshots", border_style="cyan")
    for column in ("name", "size_bytes", "created_at"):
        table.add_column(column)
    for snap in snapshots:
        table.add_row(snap["name"], str(snap["size_bytes"]), snap["created_at"])
    console.print(table)


@catalog_app.command("rollback")
def catalog_rollback(
    name: str = typer.Argument(..., help="Snapshot file name from `dawu catalog snapshots`"),
    config: Path = typer.Option("config", "--config", "-c"),
    env: str = typer.Option("development", "--env", "-e"),
) -> None:
    """Restore the catalog from a snapshot (current state is saved as pre-rollback)."""
    subsystem, _ = _load_data_subsystem(config, env)
    try:
        path = subsystem.catalog.rollback(name)
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1) from e
    console.print(f"[green]catalog restored from:[/green] {path}")


@app.command()
def optimize(
    output_path: str = typer.Option(
        "dspy_optimized.json", "--output", "-o",
        help="Output path for optimized module",
    ),
) -> None:
    """Optimize the agent's DSPy modules using collected training data."""
    _print_banner()
    console.print("[bold cyan]Running DSPy optimization...[/bold cyan]")

    try:
        from dawu_agent.dspy_integration.optimizer import (
            optimize_agent_reasoner,
            save_optimized_module,
        )
        compiled = optimize_agent_reasoner()
        save_optimized_module(compiled, output_path)
        console.print(f"[green]Optimized module saved to {output_path}[/green]")
    except Exception as e:
        console.print(f"[red]Optimization failed: {e}[/red]")
        raise typer.Exit(code=1) from None


if __name__ == "__main__":
    app()
