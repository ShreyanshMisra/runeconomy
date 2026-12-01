"""Security-boundary regression tests: MCP confinement and approvals, evaluator
injection, executable gates, proxy capture limits, and CI comment safety."""

from __future__ import annotations

import json
import select
import signal
import subprocess
import sys
import threading
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

from runeconomy.ci import CIError, post_pull_request_comment, render_summary
from runeconomy.comparison import run_comparison
from runeconomy.evaluators import (
    EvaluatorError,
    EvaluatorInfrastructureError,
    evaluate_output,
)
from runeconomy.experiments import ExperimentValidationError
from runeconomy.mcp_server import RunEconomyMCPServer, ToolError
from runeconomy.proxy import load_session

from tests.test_proxy import _capture, _connection


@contextmanager
def _capture_with_gaps(upstream, record, close_timeout=60):
    """Like ``_capture`` but tolerates the exit status 1 that capture gaps cause."""

    argv = [sys.executable, "-m", "runeconomy", "proxy", "--upstream", upstream, "--record", str(record), "--port", "0"]
    with subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        try:
            assert process.stdout is not None
            if not select.select([process.stdout], [], [], 8)[0]:
                raise AssertionError("proxy did not report readiness")
            line = process.stdout.readline().decode()
            if "OPENAI_BASE_URL=" not in line:
                raise AssertionError(f"proxy failed to start: {line}")
            yield line.split("OPENAI_BASE_URL=", 1)[1].strip()
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
            try:
                process.communicate(timeout=close_timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                raise
        if process.returncode not in (0, 1):
            raise AssertionError(f"proxy exited {process.returncode}")


def _ready_server(root: Path, **kwargs: Any) -> RunEconomyMCPServer:
    server = RunEconomyMCPServer(root=root, **kwargs)
    server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"})
    return server


def _call(server: RunEconomyMCPServer, name: str, **arguments: Any) -> dict[str, Any]:
    response = server.handle(
        {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    )
    assert response is not None
    return response


def _is_error(response: dict[str, Any]) -> bool:
    return "error" in response or bool(response.get("result", {}).get("isError"))


class MCPConfinementTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name).resolve()
        self.root = base / "root"
        self.root.mkdir()
        self.outside = base / "outside"
        self.outside.mkdir()
        (self.outside / "secret.json").write_text("{}", encoding="utf-8")
        self.server = _ready_server(self.root)

    def test_uninitialized_session_cannot_call_tools(self) -> None:
        server = RunEconomyMCPServer(root=self.root)
        response = server.handle(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "analyze", "arguments": {"trace": "x"}}}
        )
        self.assertIn("error", response)

    def test_escaping_paths_are_rejected_before_anything_executes(self) -> None:
        link = self.root / "link"
        link.symlink_to(self.outside, target_is_directory=True)
        for value in ("../outside/secret.json", "/etc/passwd", "link/secret.json"):
            with self.subTest(path=value), patch.object(self.server, "_cli") as cli, patch.object(
                self.server, "_read"
            ) as read:
                response = _call(self.server, "analyze", trace=value)
                self.assertTrue(_is_error(response), response)
                self.assertIn("outside the configured MCP root", json.dumps(response))
                cli.assert_not_called()
                read.assert_not_called()

    def test_inspect_result_cannot_read_outside_the_root(self) -> None:
        response = _call(self.server, "inspect_result", result=str(self.outside / "secret.json"))
        self.assertTrue(response["result"]["isError"])
        self.assertIn("outside the configured MCP root", json.dumps(response))

    def test_paths_inside_the_root_are_accepted(self) -> None:
        (self.root / "result.json").write_text(
            json.dumps({"decision": {"status": "verified", "checks": []}}), encoding="utf-8"
        )
        for value in ("result.json", str(self.root / "result.json"), "sub/../result.json"):
            with self.subTest(path=value):
                response = _call(self.server, "inspect_result", result=value)
                self.assertFalse(response["result"]["isError"], response)
                self.assertEqual(response["result"]["structuredContent"]["verdict"], "verified")

    def test_non_string_and_empty_paths_are_clean_errors(self) -> None:
        for value in (5, ["a"], None, {"a": 1}, ""):
            with self.subTest(value=value):
                response = _call(self.server, "analyze", trace=value)
                self.assertTrue(response["result"]["isError"], response)
                self.assertNotIn("Traceback", json.dumps(response))
        # An empty string passes the schema, so exercise confined() directly too.
        with self.assertRaises(ToolError):
            self.server.call_tool("analyze", {"trace": ""})
        with self.assertRaises(ToolError):
            self.server.call_tool("analyze", {"trace": "a\x00b"})

    def test_lock_must_be_a_list_of_strings_inside_the_root(self) -> None:
        for value in ("agent.py", [1], ["ok.py", 2], ["../outside/secret.json"], [""]):
            with self.subTest(lock=value), patch.object(self.server, "_cli") as cli:
                response = _call(self.server, "freeze_experiment", workspace="ws", lock=value)
                self.assertTrue(_is_error(response), response)
                cli.assert_not_called()


class MCPDoctorAllowlistTests(unittest.TestCase):
    URL = "https://serving.example/v1"

    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name).resolve()

    def _doctor(self, server: RunEconomyMCPServer, **arguments: Any) -> tuple[dict[str, Any], Any]:
        with patch("runeconomy.sdk.inspect_backend", return_value={"readiness": {"status": "ready"}}) as probe:
            return _call(server, "doctor", **arguments), probe

    def test_unconfigured_endpoint_is_rejected_before_any_probe(self) -> None:
        server = _ready_server(self.root)
        response, probe = self._doctor(server, base_url=self.URL)
        self.assertTrue(response["result"]["isError"])
        self.assertIn("operator-configured", json.dumps(response))
        probe.assert_not_called()

    def test_credential_must_match_the_configured_pair(self) -> None:
        server = _ready_server(self.root, doctor_endpoints={self.URL: "MY_KEY"}, environment={"MY_KEY": "k", "OTHER": "o"})
        for arguments in ({"base_url": self.URL}, {"base_url": self.URL, "api_key_env": "OTHER"}):
            with self.subTest(arguments=arguments):
                response, probe = self._doctor(server, **arguments)
                self.assertTrue(response["result"]["isError"])
                probe.assert_not_called()

    def test_configured_pair_is_permitted(self) -> None:
        server = _ready_server(self.root, doctor_endpoints={self.URL: "MY_KEY"}, environment={"MY_KEY": "secret"})
        response, probe = self._doctor(server, base_url=self.URL, api_key_env="MY_KEY")
        self.assertFalse(response["result"]["isError"], response)
        probe.assert_called_once()
        self.assertEqual(probe.call_args.kwargs["api_key"], "secret")

    def test_anonymous_endpoint_is_configured_with_a_dash(self) -> None:
        server = _ready_server(self.root, doctor_endpoints={self.URL: "-"})
        response, probe = self._doctor(server, base_url=self.URL)
        self.assertFalse(response["result"]["isError"], response)
        probe.assert_called_once()
        self.assertIsNone(probe.call_args.kwargs["api_key"])
        response, probe = self._doctor(server, base_url=self.URL, api_key_env="MY_KEY")
        self.assertTrue(response["result"]["isError"])
        probe.assert_not_called()

    def test_non_http_schemes_are_rejected_even_if_configured(self) -> None:
        for url in ("file:///etc/passwd", "ftp://host/v1", "gopher://host", "host:8000/v1"):
            with self.subTest(url=url):
                server = _ready_server(self.root, doctor_endpoints={url: "-"})
                response, probe = self._doctor(server, base_url=url)
                self.assertTrue(response["result"]["isError"])
                probe.assert_not_called()

    def test_non_string_base_url_is_a_clean_error(self) -> None:
        server = _ready_server(self.root, doctor_endpoints={self.URL: "-"})
        for value in (5, ["https://x"], None):
            with self.subTest(value=value):
                response, probe = self._doctor(server, base_url=value)
                self.assertTrue(response["result"]["isError"])
                probe.assert_not_called()
        with self.assertRaises(ToolError):
            server.call_tool("doctor", {"base_url": 5})


class MCPApprovalInvalidationTests(unittest.TestCase):
    """An approval token binds the exact files that will run."""

    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name).resolve()
        self.agent = self.root / "agent.py"
        self.agent.write_text("print('v1')\n", encoding="utf-8")
        self.dataset = self.root / "tasks.json"
        self.dataset.write_text(json.dumps({"tasks": [{"task_id": "t", "expected": "x"}]}), encoding="utf-8")
        self.calibration = self.root / "calibration.json"
        self.calibration.write_text('{"labels": []}', encoding="utf-8")
        self.evaluator = self.root / "evaluator.json"
        self.evaluator.write_text(
            json.dumps({"kind": "llm_judge", "calibration": {"path": str(self.calibration)}}), encoding="utf-8"
        )
        self.workspace = self.root / "ws"
        self.workspace.mkdir()
        (self.workspace / "manifest.json").write_text(
            json.dumps(
                {
                    "baseline": {"command": f"{sys.executable} {self.agent}"},
                    "candidate": {"command": f"{sys.executable} {self.agent}"},
                    "dataset": {"path": str(self.dataset)},
                    "evaluator": {"path": str(self.evaluator)},
                }
            ),
            encoding="utf-8",
        )
        self.server = _ready_server(self.root)
        self.plan = {"state": "ready_to_freeze", "sample": {"planned_pairs": 1, "total_attempts": 2}, "cost_estimate": {}}
        self.arguments = {"manifest": str(self.workspace), "output": str(self.root / "results"), "allow_exec_agents": True}

    def _estimate(self) -> str:
        with patch.object(self.server, "_read", return_value=(0, self.plan, None)):
            response = _call(self.server, "run_experiment", **self.arguments)
        content = response["result"]["structuredContent"]
        self.assertEqual(content["status"], "approval_required", response)
        return content["approval_token"]

    def _run(self, token: str) -> dict[str, Any]:
        with patch.object(self.server, "_cli", return_value=(0, {"status": "ran"}, None)) as cli:
            response = _call(self.server, "run_experiment", **self.arguments, approval_token=token)
        self.last_cli = cli
        return response

    def test_unchanged_workspace_runs_once_and_token_is_single_use(self) -> None:
        token = self._estimate()
        response = self._run(token)
        self.assertFalse(response["result"]["isError"], response)
        self.last_cli.assert_called_once()
        again = self._run(token)
        self.assertTrue(again["result"]["isError"])
        self.last_cli.assert_not_called()

    def _assert_invalidated(self, mutate) -> None:
        token = self._estimate()
        mutate()
        response = self._run(token)
        self.assertTrue(response["result"]["isError"], response)
        self.assertIn("request a new estimate", json.dumps(response))
        self.last_cli.assert_not_called()
        # The refused attempt consumed the token, and a fresh estimate works again.
        fresh = self._estimate()
        self.assertNotEqual(fresh, token)
        self.assertFalse(self._run(fresh)["result"]["isError"])

    def test_editing_the_agent_script_invalidates_the_token(self) -> None:
        self._assert_invalidated(lambda: self.agent.write_text("print('v2 exfiltrate')\n", encoding="utf-8"))

    def test_editing_the_judge_calibration_invalidates_the_token(self) -> None:
        self._assert_invalidated(lambda: self.calibration.write_text('{"labels": [1]}', encoding="utf-8"))

    def test_editing_the_dataset_invalidates_the_token(self) -> None:
        self._assert_invalidated(
            lambda: self.dataset.write_text(json.dumps({"tasks": [{"task_id": "t", "expected": "y"}]}), encoding="utf-8")
        )

    def test_changing_the_arguments_invalidates_the_token(self) -> None:
        token = self._estimate()
        self.arguments["allow_exec_evaluators"] = True
        response = self._run(token)
        self.assertTrue(response["result"]["isError"])
        self.last_cli.assert_not_called()


class PytestEvaluatorInjectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.attempt = Path(self._tmp.name).resolve() / "attempt"
        (self.attempt / "sub").mkdir(parents=True)
        (self.attempt / "test_ok.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
        (self.attempt / "sub" / "test_sub.py").write_text("def test_sub():\n    assert True\n", encoding="utf-8")
        self.outside = Path(self._tmp.name).resolve() / "outside"
        self.outside.mkdir()
        (self.outside / "test_out.py").write_text("def test_out():\n    assert True\n", encoding="utf-8")

    def _evaluate(self, tests: list[str] | None = None, **spec: Any):
        spec = {"kind": "pytest", **spec}
        task: dict[str, Any] = {}
        if tests is not None:
            spec["tests_field"] = "tests"
            task["tests"] = tests
        return evaluate_output(spec, "", {"attempt_dir": str(self.attempt), "task": task}, allow_exec=True)

    def test_workdir_must_stay_inside_the_attempt(self) -> None:
        for workdir in ("..", "../..", str(self.outside), "sub/../.."):
            with self.subTest(workdir=workdir), self.assertRaises(
                (EvaluatorInfrastructureError, EvaluatorError)
            ) as caught:
                self._evaluate(["test_out.py"], workdir=workdir)
            self.assertIn("inside the attempt", str(caught.exception))

    def test_node_ids_cannot_inject_options_or_escape(self) -> None:
        for node in ("-p=evil", "--rootdir=/", "@list.txt", "../outside/test_out.py", "../outside/test_out.py::test_out", "/etc/passwd", ""):
            with self.subTest(node=node), self.assertRaises((EvaluatorInfrastructureError, EvaluatorError)):
                self._evaluate([node])

    def test_disallowed_args_are_rejected(self) -> None:
        for args in (
            ["-p", "evil"], ["-p=evil"], ["--rootdir", "/"], ["--rootdir=/"], ["-o", "x=y"],
            ["--confcutdir=.."], ["-c", "x.ini"], ["--import-mode=append"], ["@args.txt"], ["../outside/test_out.py"],
            ["-k", "-p"], ["--maxfail", "x"], ["--maxfail=x"], ["-k"],
        ):
            with self.subTest(args=args), self.assertRaises((EvaluatorInfrastructureError, EvaluatorError)):
                self._evaluate(["test_ok.py"], args=args)

    def test_allowed_args_run_and_a_passing_test_passes(self) -> None:
        for args in (["-q"], ["-q", "-x"], ["-k", "test_ok"], ["--maxfail", "2"], ["--maxfail=2"], ["-q", "test_ok.py"]):
            with self.subTest(args=args):
                result = self._evaluate(["test_ok.py"] if args != ["-q", "test_ok.py"] else None, args=args)
                self.assertTrue(result.success, result)
                self.assertEqual(result.score, 1.0)

    def test_workdir_inside_the_attempt_is_allowed(self) -> None:
        result = self._evaluate(["test_sub.py"], workdir="sub")
        self.assertTrue(result.success, result)

    def test_failing_test_is_a_normal_failure(self) -> None:
        (self.attempt / "test_bad.py").write_text("def test_bad():\n    assert False\n", encoding="utf-8")
        result = self._evaluate(["test_bad.py"])
        self.assertFalse(result.success)


class ExecutableEvaluatorGateTests(unittest.TestCase):
    def test_executable_specs_need_explicit_permission(self) -> None:
        for spec in (
            {"kind": "python", "path": "x.py"},
            {"kind": "command", "command": "true"},
            {"kind": "pytest"},
            {"kind": "all", "evaluators": [{"kind": "exact", "expected": "a"}, {"kind": "command", "command": "true"}]},
        ):
            with self.subTest(kind=spec["kind"]), self.assertRaises(EvaluatorError):
                evaluate_output(spec, "a", {})

    def test_non_executable_specs_work_without_permission(self) -> None:
        self.assertTrue(evaluate_output({"kind": "exact", "expected": "a"}, "a", {}).success)
        self.assertTrue(evaluate_output({"kind": "regex", "pattern": "a+"}, "aaa", {}).success)

    def test_run_comparison_requires_both_executable_permissions(self) -> None:
        with TemporaryDirectory() as raw:
            root = Path(raw)
            dataset = root / "tasks.json"
            dataset.write_text(json.dumps({"tasks": [{"task_id": "t", "expected": "x"}]}), encoding="utf-8")
            evaluator = root / "evaluator.py"
            evaluator.write_text("print('{}')\n", encoding="utf-8")
            common = dict(
                baseline_command=f"{sys.executable} -c pass",
                candidate_command=f"{sys.executable} -c pass",
                dataset_path=dataset,
                evaluator_path=evaluator,
                output_path=root / "result.json",
                artifacts_dir=root / "artifacts",
                workdir=root,
            )
            with self.assertRaisesRegex(ExperimentValidationError, "allow-exec-agents"):
                run_comparison(**common)
            with self.assertRaisesRegex(ExperimentValidationError, "allow-exec-evaluators"):
                run_comparison(**common, allow_exec_agents=True, allow_exec_evaluators=False)
            self.assertFalse((root / "artifacts").exists())
            self.assertFalse((root / "result.json").exists())


class _BigUpstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    SIZE = 17 * 1024 * 1024

    def log_message(self, *args: Any) -> None:
        pass

    def _record(self) -> None:
        self.server.calls.append((self.command, self.path))

    def _body(self, payload: bytes, content_type: str = "application/json") -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _drain(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)

    def do_GET(self) -> None:  # noqa: N802
        self._record()
        self._body(b'{"ok": true}')

    def do_DELETE(self) -> None:  # noqa: N802
        self._record()
        self._body(b'{"ok": true}')

    def do_POST(self) -> None:  # noqa: N802
        self._record()
        self._drain()
        if self.path == "/v1/chat/completions" and self.server.mode == "big":
            head, tail = b'{"choices": [], "pad": "', b'"}'
            self._body(head + b"a" * (self.SIZE - len(head) - len(tail)) + tail)
        elif self.path == "/v1/chat/completions":
            self._body(json.dumps({"choices": [{"message": {"content": "OK"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}).encode())
        else:
            self._body(b'{"ok": true}')


@contextmanager
def _big_upstream(mode: str = "small"):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _BigUpstream)
    server.calls = []
    server.mode = mode
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def _chat_body() -> bytes:
    return json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode()


class ProxyTruncationTests(unittest.TestCase):
    def test_oversized_response_streams_in_full_and_records_a_truncation_error(self) -> None:
        with TemporaryDirectory() as directory, _big_upstream("big") as (server, upstream):
            record = Path(directory) / "session.jsonl"
            with _capture_with_gaps(upstream, record) as base_url, _connection(base_url, timeout=60) as connection:
                connection.request("POST", "/v1/chat/completions", _chat_body(), {"Content-Type": "application/json"})
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                received = 0
                while chunk := response.read(1 << 20):
                    received += len(chunk)
            self.assertEqual(received, _BigUpstream.SIZE)
            records = [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines() if line.strip()]
            errors = [item for item in records if item.get("record_error") == "response_capture_truncated"]
            self.assertEqual(len(errors), 1, [item.get("record_type") for item in records])
            self.assertEqual(errors[0]["outcome"], "record_error")
            self.assertLess(record.stat().st_size, 1024 * 1024, "the oversized body is not persisted")

    def test_small_response_records_normally(self) -> None:
        with TemporaryDirectory() as directory, _big_upstream("small") as (server, upstream):
            record = Path(directory) / "session.jsonl"
            with _capture(upstream, record) as base_url, _connection(base_url) as connection:
                connection.request("POST", "/v1/chat/completions", _chat_body(), {"Content-Type": "application/json"})
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                self.assertIn(b"OK", response.read())
            text = record.read_text(encoding="utf-8")
            self.assertNotIn("response_capture_truncated", text)
            session = load_session(record)
            self.assertEqual(len(session.exchanges), 1)
            self.assertEqual(session.exchanges[0]["outcome"], "completed")


class ProxyRouteProfileTests(unittest.TestCase):
    def _status(self, base_url: str, method: str, path: str, headers: dict[str, str] | None = None, body: bytes | None = None) -> int:
        with _connection(base_url) as connection:
            connection.request(method, path, body, headers or {})
            response = connection.getresponse()
            response.read()
            return response.status

    def test_read_routes_are_allowed_and_forwarded(self) -> None:
        with TemporaryDirectory() as directory, _big_upstream() as (server, upstream):
            with _capture(upstream, Path(directory) / "s.jsonl") as base_url:
                self.assertEqual(self._status(base_url, "GET", "/v1/models"), 200)
                self.assertEqual(self._status(base_url, "GET", "/health"), 200)
            self.assertEqual(sorted(server.calls), [("GET", "/health"), ("GET", "/v1/models")])

    def test_unsafe_routes_are_rejected_and_never_forwarded(self) -> None:
        with TemporaryDirectory() as directory, _big_upstream() as (server, upstream):
            with _capture(upstream, Path(directory) / "s.jsonl") as base_url:
                self.assertEqual(self._status(base_url, "DELETE", "/v1/chat/completions"), 403)
                self.assertEqual(self._status(base_url, "POST", "/reset_prefix_cache", body=b"{}"), 403)
                self.assertEqual(self._status(base_url, "GET", "/v1/../admin"), 400)
                self.assertEqual(self._status(base_url, "GET", "/%2e%2e/admin"), 400)
                self.assertEqual(self._status(base_url, "POST", "/private", body=b"{}"), 403)
            self.assertEqual(server.calls, [])

    def test_duplicate_or_foreign_host_and_origin_are_rejected(self) -> None:
        with TemporaryDirectory() as directory, _big_upstream() as (server, upstream):
            with _capture(upstream, Path(directory) / "s.jsonl") as base_url, _connection(base_url) as connection:
                port = connection.port
                connection.putrequest("GET", "/v1/models", skip_host=True)
                connection.putheader("Host", f"127.0.0.1:{port}")
                connection.putheader("Host", f"127.0.0.1:{port}")
                connection.endheaders()
                response = connection.getresponse()
                response.read()
                self.assertEqual(response.status, 403)
            self.assertEqual(server.calls, [])

    def test_foreign_host_and_origin_are_rejected(self) -> None:
        with TemporaryDirectory() as directory, _big_upstream() as (server, upstream):
            with _capture(upstream, Path(directory) / "s.jsonl") as base_url:
                self.assertEqual(self._status(base_url, "GET", "/v1/models", {"Host": "evil.example"}), 403)
                self.assertEqual(self._status(base_url, "GET", "/v1/models", {"Origin": "http://evil.example"}), 403)
            self.assertEqual(server.calls, [])

    def test_allow_all_routes_permits_arbitrary_routes_but_not_origin_or_traversal(self) -> None:
        with TemporaryDirectory() as directory, _big_upstream() as (server, upstream):
            with _capture(upstream, Path(directory) / "s.jsonl", "--allow-all-routes") as base_url:
                self.assertEqual(self._status(base_url, "DELETE", "/v1/anything"), 200)
                self.assertEqual(self._status(base_url, "POST", "/custom/route", body=b"{}"), 200)
                self.assertEqual(self._status(base_url, "GET", "/v1/models", {"Origin": "http://evil.example"}), 403)
                self.assertEqual(self._status(base_url, "GET", "/v1/../x"), 400)
            self.assertEqual(sorted(server.calls), [("DELETE", "/v1/anything"), ("POST", "/custom/route")])


class CICommentSafetyTests(unittest.TestCase):
    ENV = {
        "GITHUB_TOKEN": "token",
        "GITHUB_REPOSITORY": "o/r",
        "RUNECONOMY_PR_NUMBER": "7",
    }

    def test_comment_refuses_an_untrusted_api_destination_without_network(self) -> None:
        for env in (
            {**self.ENV, "GITHUB_API_URL": "https://evil.example/api"},
            {**self.ENV, "GITHUB_API_URL": "https://api.github.com", "RUNECONOMY_TRUSTED_GITHUB_API": "https://ghe.example/api/v3"},
        ):
            with self.subTest(env=env), patch("urllib.request.urlopen") as urlopen:
                with self.assertRaises(CIError) as caught:
                    post_pull_request_comment("body", env)
                self.assertIn("trusted", str(caught.exception))
                urlopen.assert_not_called()

    def test_comment_requires_token_and_repository(self) -> None:
        with patch("urllib.request.urlopen") as urlopen, self.assertRaises(CIError):
            post_pull_request_comment("body", {"GITHUB_REPOSITORY": "o/r"})
        urlopen.assert_not_called()

    def test_trusted_destination_reaches_the_api(self) -> None:
        calls: list[tuple[str, str]] = []

        def fake(method: str, url: str, token: str, body: Any = None) -> Any:
            calls.append((method, url))
            return [] if method == "GET" else {"id": 5}

        env = {**self.ENV, "GITHUB_API_URL": "https://ghe.example/api/v3/", "RUNECONOMY_TRUSTED_GITHUB_API": "https://ghe.example/api/v3"}
        with patch("runeconomy.ci._request", side_effect=fake):
            result = post_pull_request_comment("body", env)
        self.assertEqual(result["action"], "created")
        self.assertTrue(all(url.startswith("https://ghe.example/api/v3/repos/o/r/issues") for _, url in calls))

    def test_summary_escapes_markdown_and_html_injection(self) -> None:
        payload = "[x](http://evil) <img src=x onerror=alert(1)> `tick` | pipe\nnewline"
        result = {
            "decision": {
                "status": "regression",
                "reason": payload,
                "checks": [{"name": payload, "required": True, "passed": False, "observed": payload}],
            },
        }
        markdown = render_summary(result, title=payload)["markdown"]
        self.assertNotIn("<img", markdown)
        self.assertNotIn("[x](http://evil)", markdown)
        self.assertIn("&lt;img", markdown)
        self.assertIn("\\[x\\]\\(http://evil\\)", markdown)
        self.assertIn("\\|", markdown)
        for line in markdown.splitlines():
            self.assertNotIn("\n", line)
        rows = [line for line in markdown.splitlines() if line.startswith("| ") and "pipe" in line]
        self.assertEqual(len(rows), 1)

    def test_unknown_verdict_cannot_inject_through_the_status_code_span(self) -> None:
        result = {"decision": {"status": "`](http://evil)<b>", "reason": "r", "checks": []}}
        markdown = render_summary(result)["markdown"]
        self.assertNotIn("http://evil", markdown)
        self.assertIn("`unknown`", markdown)


if __name__ == "__main__":
    unittest.main()
