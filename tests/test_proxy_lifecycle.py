"""Lifecycle state machines of the capture proxy, its recorder and exchanges."""

from __future__ import annotations

import http.client
import json
import threading
import time
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

from runeconomy.proxy import load_session
from runeconomy.proxy.contract import (
    OUTCOME_CLIENT_DISCONNECTED,
    OUTCOME_COMPLETED,
    OUTCOME_UPSTREAM_HTTP_ERROR,
    OUTCOME_UPSTREAM_INTERRUPTED,
    RECORD_SESSION_CLOSE,
)
from runeconomy.proxy.recorder import (
    Observation,
    RecorderError,
    RecorderState,
    SessionRecorder,
)
from runeconomy.proxy.server import CaptureProxy, ProxyState
from runeconomy.proxy.upstream import UpstreamTarget


BODY = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode()


class _Upstream(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        self._send(404, {"error": "missing"})

    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path != "/v1/chat/completions":
            self._send(404, {"error": "missing"})
            return
        self.server.entered.set()
        self.server.release.wait(5)
        self._send(self.server.status, {"choices": [{"message": {"content": "OK"}}]})


@contextmanager
def _upstream(status=200, hold=False):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    server.status = status
    server.entered = threading.Event()
    server.release = threading.Event()
    if not hold:
        server.release.set()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, UpstreamTarget.parse(f"http://127.0.0.1:{server.server_port}/v1")
    finally:
        server.release.set()
        server.shutdown()
        server.server_close()
        thread.join()


def _recorder(root, target, name="session.jsonl"):
    return SessionRecorder(Path(root) / name, upstream=target, token_resolution="off")


def _post(proxy, path="/v1/chat/completions"):
    host, port = proxy.address
    connection = http.client.HTTPConnection(host, port, timeout=5)
    try:
        connection.request("POST", path, BODY, {"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def _observation(sequence=1, status=None):
    observation = Observation(
        exchange_id=f"x-{sequence}",
        sequence=sequence,
        method="POST",
        path="/v1/chat/completions",
        route="chat_completions",
        received_unix_ns=time.time_ns(),
        headers_received_ns=time.perf_counter_ns(),
        received_ns=time.perf_counter_ns(),
        request_headers=[],
        request_body=BODY,
    )
    observation.status = status
    return observation


class ExchangeOutcomeTest(unittest.TestCase):
    def test_first_terminal_outcome_wins(self):
        observation = _observation(status=200)
        self.assertTrue(observation.finish(OUTCOME_UPSTREAM_INTERRUPTED, "broken"))
        self.assertFalse(observation.finish(OUTCOME_CLIENT_DISCONNECTED, "gone"))
        self.assertFalse(observation.finish(OUTCOME_COMPLETED))
        self.assertEqual(observation.settle(), OUTCOME_UPSTREAM_INTERRUPTED)
        self.assertEqual(observation.error, "broken")

    def test_settle_derives_outcome_from_status(self):
        self.assertEqual(_observation(status=200).settle(), OUTCOME_COMPLETED)
        self.assertEqual(_observation(status=None).settle(), OUTCOME_COMPLETED)
        failed = _observation(status=503)
        self.assertEqual(failed.settle(), OUTCOME_UPSTREAM_HTTP_ERROR)
        self.assertIsNone(failed.error)
        self.assertFalse(failed.finish(OUTCOME_COMPLETED))
        self.assertEqual(failed.outcome, OUTCOME_UPSTREAM_HTTP_ERROR)

    def test_http_error_can_still_end_as_client_disconnect(self):
        observation = _observation(status=500)
        observation.finish(OUTCOME_CLIENT_DISCONNECTED, "client closed the connection mid-response")
        self.assertEqual(observation.settle(), OUTCOME_CLIENT_DISCONNECTED)


class RecorderLifecycleTest(unittest.TestCase):
    def test_transitions_and_idempotent_close(self):
        with TemporaryDirectory() as root:
            recorder = _recorder(root, UpstreamTarget.parse("http://127.0.0.1:9/v1"))
            self.assertEqual(recorder.state, RecorderState.NEW)
            self.assertFalse(recorder.started)
            with self.assertRaisesRegex(RecorderError, "not started"):
                recorder.close()
            recorder.start()
            self.assertEqual(recorder.state, RecorderState.RUNNING)
            self.assertTrue(recorder.started)
            with self.assertRaisesRegex(RecorderError, "already started"):
                recorder.start()
            first = recorder.close(resolution_timeout=1)
            self.assertEqual(recorder.state, RecorderState.CLOSED)
            self.assertTrue(recorder.started)
            self.assertEqual(recorder.close(), first)
            with self.assertRaisesRegex(RecorderError, "already started"):
                recorder.start()
            lines = (Path(root) / "session.jsonl").read_text().splitlines()
            self.assertEqual(
                [json.loads(line)["record_type"] for line in lines].count(RECORD_SESSION_CLOSE), 1
            )

    def test_failed_start_returns_to_new(self):
        with TemporaryDirectory() as root:
            (Path(root) / "session.jsonl").write_text("")
            recorder = _recorder(root, UpstreamTarget.parse("http://127.0.0.1:9/v1"))
            with self.assertRaisesRegex(RecorderError, "already exists"):
                recorder.start()
            self.assertEqual(recorder.state, RecorderState.NEW)

    def test_submit_after_close_is_counted_and_dropped(self):
        with TemporaryDirectory() as root:
            recorder = _recorder(root, UpstreamTarget.parse("http://127.0.0.1:9/v1")).start()
            self.assertTrue(recorder.submit(_observation(1, status=200)))
            recorder.close(resolution_timeout=1)
            self.assertFalse(recorder.submit(_observation(2, status=200)))
            self.assertEqual(recorder.counters["observations_after_close"], 1)
            self.assertEqual(recorder.counters["exchanges_observed"], 2)
            session = load_session(Path(root) / "session.jsonl")
            self.assertEqual([item["exchange_id"] for item in session.exchanges], ["x-1"])

    def test_concurrent_close_waits_for_the_first(self):
        with TemporaryDirectory() as root:
            recorder = _recorder(root, UpstreamTarget.parse("http://127.0.0.1:9/v1")).start()
            results = []
            threads = [
                threading.Thread(target=lambda: results.append(recorder.close(resolution_timeout=1)))
                for _ in range(4)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(10)
            self.assertEqual(len(results), 4)
            self.assertEqual(recorder.state, RecorderState.CLOSED)


class ProxyLifecycleTest(unittest.TestCase):
    def test_stop_before_start_and_stop_twice(self):
        with TemporaryDirectory() as root, _upstream() as (_, target):
            recorder = _recorder(root, target)
            proxy = CaptureProxy(target, recorder)
            self.assertEqual(proxy.stop(), {})
            self.assertEqual(proxy.state, ProxyState.CLOSED)
            self.assertEqual(proxy.stop(), {})
            with self.assertRaisesRegex(RuntimeError, "cannot start from closed"):
                proxy.start()
            self.assertEqual(recorder.state, RecorderState.NEW)

    def test_double_start_and_double_stop(self):
        with TemporaryDirectory() as root, _upstream() as (_, target):
            proxy = CaptureProxy(target, _recorder(root, target)).start()
            with self.assertRaisesRegex(RuntimeError, "cannot start from serving"):
                proxy.start()
            self.assertEqual(_post(proxy)[0], 200)
            first = proxy.stop()
            self.assertEqual(proxy.state, ProxyState.CLOSED)
            self.assertIs(proxy.stop(), proxy.close_summary)
            self.assertEqual(first["exchanges_recorded"], 1)
            self.assertTrue(first["in_flight_drained"])

    def test_start_with_closed_recorder_is_refused(self):
        with TemporaryDirectory() as root, _upstream() as (_, target):
            recorder = _recorder(root, target).start()
            recorder.close(resolution_timeout=1)
            proxy = CaptureProxy(target, recorder)
            with self.assertRaisesRegex(RecorderError, "closed recorder"):
                proxy.start()
            self.assertEqual(proxy.state, ProxyState.CLOSED)

    def test_request_during_draining_gets_503_and_in_flight_is_recorded(self):
        with TemporaryDirectory() as root, _upstream(hold=True) as (upstream, target):
            proxy = CaptureProxy(target, _recorder(root, target)).start()
            first = {}
            client = threading.Thread(target=lambda: first.update(result=_post(proxy)))
            client.start()
            self.assertTrue(upstream.entered.wait(5))
            stopped = {}
            stopper = threading.Thread(target=lambda: stopped.update(summary=proxy.stop()))
            stopper.start()
            deadline = time.monotonic() + 5
            while proxy.state != ProxyState.DRAINING and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(proxy.state, ProxyState.DRAINING)
            status, body = _post(proxy)
            self.assertEqual(status, 503)
            self.assertIn(b"runeconomy_proxy_stopping", body)
            upstream.release.set()
            client.join(5)
            stopper.join(10)
            self.assertEqual(first["result"][0], 200)
            summary = stopped["summary"]
            self.assertTrue(summary["in_flight_drained"])
            self.assertEqual(summary["exchanges_recorded"], 1)
            self.assertEqual(summary["observations_after_close"], 0)
            session = load_session(Path(root) / "session.jsonl")
            self.assertEqual([item["outcome"] for item in session.exchanges], [OUTCOME_COMPLETED])

    def test_upstream_http_error_outcome_is_recorded(self):
        with TemporaryDirectory() as root, _upstream(status=500) as (_, target):
            proxy = CaptureProxy(target, _recorder(root, target)).start()
            self.assertEqual(_post(proxy)[0], 500)
            proxy.stop()
            session = load_session(Path(root) / "session.jsonl")
            self.assertEqual(
                [(item["outcome"], item["error"]) for item in session.exchanges],
                [(OUTCOME_UPSTREAM_HTTP_ERROR, None)],
            )


if __name__ == "__main__":
    unittest.main()
