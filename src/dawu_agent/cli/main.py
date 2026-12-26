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
                        from rich.prompt import Confirm

                        arg_preview = str(event.tool_input)
                        if len(arg_preview) > 160:
                            arg_preview = arg_preview[:160] + "…"
                        approved = Confirm.ask(
                            f"[yellow]🔐 请求执行工具[/yellow] [bold]{event.tool_name}[/bold] "
                            f"[dim]({arg_preview})[/dim]\n"
                            f"[dim]原因: {event.reason}[/dim] 允许执行？",
                            default=False,
                        )
                        agent.respond_permission(approved, tool_use_id=event.tool_use_id)
                        console.print(
                            "[green]✓ 已允许[/green]" if approved else "[red]✗ 已拒绝[/red]"
                        )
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
