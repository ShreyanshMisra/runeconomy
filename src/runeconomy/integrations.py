"""Optional async framework entry points for instrumented agent-process workloads."""

from collections.abc import Awaitable, Callable
import json
from pathlib import Path
from typing import Any

from .agent import Attempt


async def _attempt(
    invoke: Callable[[Any], Awaitable[Any]],
    make_input: Callable[[dict], Any],
    read_output: Callable[[Any], str],
    flush_trace: Callable[[Path], None],
) -> None:
    with Attempt.from_environment() as attempt:
        task = json.loads(attempt.task_path.read_text(encoding="utf-8"))
        try:
            result = await invoke(make_input(task))
            attempt.output_path.write_text(read_output(result), encoding="utf-8")
        except BaseException as failure:
            try:
                flush_trace(attempt.trace_path)
            except Exception as export_error:
                failure.add_note(f"Partial trace export failed ({type(export_error).__name__})")
            raise
        flush_trace(attempt.trace_path)
        if not attempt.trace_path.is_file():
            raise ValueError("framework trace exporter did not write the attempt trace")
        attempt.completed()


async def run_langgraph(graph, *, make_input, read_output, flush_trace, **options):
    """Invoke a compiled graph. Pass its usual config, including tracing callbacks."""
    async def invoke(payload):
        return await graph.ainvoke(payload, **options)

    await _attempt(invoke, make_input, read_output, flush_trace)


async def run_openai_agents(agent, *, make_input, flush_trace, read_output=lambda result: result.final_output, **options):
    """Invoke the OpenAI Agents SDK runner using the application's installed SDK."""
    from agents import Runner

    async def invoke(payload):
        return await Runner.run(agent, payload, **options)

    await _attempt(invoke, make_input, read_output, flush_trace)


async def run_pydantic_ai(agent, *, make_input, flush_trace, read_output=lambda result: result.output, **options):
    """Run a Pydantic AI agent. Supply read_output to serialize structured results."""
    async def invoke(payload):
        return await agent.run(payload, **options)

    await _attempt(invoke, make_input, read_output, flush_trace)
