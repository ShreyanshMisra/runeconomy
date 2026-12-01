"""Coverage for mixed billing, provider dialects and independent capture producers."""

import asyncio
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import jsonschema
import pytest

from runeconomy.adapters.openai_compat import OpenAICompatAdapter
from runeconomy.cost_model import parse_cost_model
from runeconomy.detectors import detect_cache_evictions
from runeconomy.integrations import run_langgraph, run_openai_agents, run_pydantic_ai
from runeconomy.mcp_server import RunEconomyMCPServer
from runeconomy.provisioners.modal import bounded_window
from runeconomy.proxy import session_traces, trace_to_openinference
from runeconomy.proxy.stream import analyze_response
from runeconomy.run_progress import report_progress
from tests.test_proxy import _upstream, _capture, _connection

ROOT = Path(__file__).resolve().parents[1]
PRICE = {"kind": "per_token", "schema_version": "0.1", "usd_per_1m_input_tokens": 2,
         "usd_per_1m_cached_input_tokens": 1, "usd_per_1m_output_tokens": 3}


def test_mixed_prices_and_missing_cache():
    prices = parse_cost_model({"schema_version": "0.1", "baseline": PRICE, "candidate": {
        "kind": "request_rates", "schema_version": "0.1", "selector": "step_role", "rates": {"plan": PRICE}}})
    usage = {"model": "model", "step_role": "plan", "input_tokens": 10, "cached_tokens": 4, "output_tokens": 2}
    for variant in ("baseline", "candidate"):
        attempt = {"variant": variant, "metrics": {"request_usage": [usage, usage]}}
        assert prices(attempt)["cost_usd"] == pytest.approx(44e-6)
        attempt["metrics"]["request_usage"][1] = {**usage, "cached_tokens": None}
        assert prices(attempt)["cost_usd"] is None
    assert prices.price_record()["arms"]["baseline"]["sha256"] != prices.price_record()["arms"]["candidate"]["sha256"]


def test_anthropic_messages_stream_and_json():
    usage = {"input_tokens": 7, "cache_read_input_tokens": 11, "cache_creation_input_tokens": 3, "output_tokens": 4}
    block = {"type": "tool_use", "name": "lookup", "input": {}}
    message = {"model": "test", "usage": usage, "content": [block], "stop_reason": "tool_use"}
    events = [{"type": "message_start", "message": {**message, "usage": {**usage, "output_tokens": 0}}},
              {"type": "content_block_start", "index": 0, "content_block": block},
              {"type": "content_block_delta", "index": 0, "delta": {"partial_json": '{"x":2}'}},
              {"type": "content_block_stop", "index": 0},
              {"type": "message_delta", "usage": {"output_tokens": 4}, "delta": {"stop_reason": "tool_use"}},
              {"type": "message_stop"}]
    for mime, chunks in [("application/json", [(1, json.dumps(message).encode())]),
                         ("text/event-stream", [(i, f"data: {json.dumps(e)}\n\n".encode()) for i, e in enumerate(events)])]:
        telemetry = analyze_response("anthropic_messages", status=200, content_type=mime, content_encoding=None, chunks=chunks)
        assert (telemetry.prompt_tokens, telemetry.cached_tokens, telemetry.cache_creation_input_tokens,
                telemetry.completion_tokens, telemetry.invoked_tools) == (21, 11, 3, 4, ["lookup"])
        if mime == "text/event-stream":
            assert telemetry.assembled["content"][0]["input"] == {"x": 2}


def test_hosted_responses_stream():
    from io import BytesIO
    events = [{"type": "response.output_text.delta", "delta": "OK"},
              {"type": "response.completed", "response": {"id": "r", "model": "m", "usage": {
                  "input_tokens": 10, "output_tokens": 7, "output_tokens_details": {"reasoning_tokens": 5}}}}]
    wire = b"".join(f"data: {json.dumps(e)}\n\n".encode() for e in events)
    adapter = OpenAICompatAdapter("http://localhost/v1", api_dialect="responses")
    with patch("runeconomy.safe_http._transport", return_value=BytesIO(wire)) as post:
        capture = adapter.capture({"input": "hello", "model": "m", "max_output_tokens": 15})
    request = post.call_args.args[0]
    assert request.full_url.endswith("/v1/responses")
    assert "stream_options" not in json.loads(request.data)
    assert (capture.output_text, capture.output_tokens, capture.reasoning_tokens) == ("OK", 7, 5)


@pytest.mark.skipif(not shutil.which("node"), reason="JavaScript conformance producer needs Node")
def test_node_capture_matches_python_proxy(tmp_path):
    js, py = (tmp_path / name for name in ("js.jsonl", "py.jsonl"))
    js.write_bytes(subprocess.check_output(["node", ROOT / "examples/proxy_wire/emit.mjs"]))
    with _upstream() as (_, upstream), _capture(upstream, py, "--token-resolution", "off") as base, _connection(base) as conn:
        conn.request("POST", "/v1/chat/completions", json.dumps({"model": "test-model", "messages": [{"role": "user", "content": "OK?"}]}),
                     {"x-runeconomy-workflow-id": "demo"})
        assert conn.getresponse().read()
    schema = json.loads((ROOT / "src/runeconomy/data/proxy-session-0.1.schema.json").read_text())
    observations = []
    for path in (js, py):
        for line in path.read_text().splitlines():
            jsonschema.validate(json.loads(line), schema)
        trace, = session_traces(path)
        req, = trace["requests"]
        span, = trace_to_openinference(trace)["resourceSpans"][0]["scopeSpans"][0]["spans"]
        attrs = {a["key"]: a["value"] for a in span["attributes"]}
        observations.append((trace["dependency_evidence"], req["model"], req["prompt_token_ids"],
                             [attrs[key] for key in ("llm.token_count.prompt", "llm.token_count.completion", "runeconomy.cached_input_tokens")]))
    assert observations[0] == observations[1]


@pytest.mark.parametrize("framework", ["langgraph", "agents", "pydantic"])
def test_framework_attempt(framework, tmp_path, monkeypatch):
    task = tmp_path / "task.json"
    task.write_text('{"question":"hello"}')
    for name, value in {"TASK_PATH": task, "ATTEMPT_DIR": tmp_path, "OUTPUT_PATH": tmp_path / "output",
                        "STATUS_PATH": tmp_path / "status.json", "TRACE_PATH": tmp_path / "trace",
                        "REPETITION": 0, "SEED": 1, "TASK_ID": "test", "VARIANT": "baseline"}.items():
        monkeypatch.setenv("RUNECONOMY_" + name, str(value))
    options = {"make_input": lambda task: task["question"], "flush_trace": lambda path: path.write_text('{"resourceSpans":[]}')}
    if framework == "langgraph":
        result = run_langgraph(SimpleNamespace(ainvoke=AsyncMock(return_value="OK")), **options, read_output=str)
    elif framework == "agents":
        monkeypatch.setitem(sys.modules, "agents", SimpleNamespace(Runner=SimpleNamespace(run=AsyncMock(return_value=SimpleNamespace(final_output="OK")))))
        result = run_openai_agents(object(), **options)
    else:
        result = run_pydantic_ai(SimpleNamespace(run=AsyncMock(return_value=SimpleNamespace(output="OK"))), **options)
    asyncio.run(result)
    assert (tmp_path / "output").read_text() == "OK"
    assert json.loads((tmp_path / "status.json").read_text())["status"] == "completed"


def test_indirect_and_direct_eviction_evidence():
    def block(index, hit_rate, eviction):
        return {"block": index, "stage": 0, "variants": ["baseline"], "telemetry": {"server_metrics": {"targets": {
            "test": {"status": "measured", "prefix_cache_hit_rate_in_block": hit_rate, "sampled_kv_evictions_per_second": eviction}}}}}
    findings = detect_cache_evictions({"load_blocks": [block(0, 0.9, None), block(1, 0.4, 2)]})
    assert {item["rule_id"]: item["evidence_level"] for item in findings} == {
        "serving.prefix_hit_rate_drop": "heuristic", "serving.kv_eviction_rate": "observed"}


def test_window_refuses_excess_before_contact():
    with patch("runeconomy.provisioners.modal.resolve_server") as contact, pytest.raises(ValueError, match="ceiling"):
        bounded_window("example", ["true"], ceiling_usd=1, hourly_upper_usd=8, duration_seconds=3600)
    contact.assert_not_called()


def test_mcp_prompts_and_pair_progress(tmp_path):
    server = RunEconomyMCPServer()
    response = server.handle({"jsonrpc": "2.0", "id": 1, "method": "prompts/list"})
    assert len(response["result"]["prompts"]) == 2
    workspace = tmp_path / "manifest.json"
    workspace.write_text('{"mode":"agent_process"}')
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    callback = Mock()
    with report_progress(workspace, tmp_path, 1, callback):
        rows = [{"variant": arm, "task_id": "task", "repetition": 0, "task_success": True} for arm in ("baseline", "candidate")]
        (artifacts / "attempts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert callback.call_args.args[:2] == (1, 1)
