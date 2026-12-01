"""Exercise a built Rust gateway on loopback and print aggregate qualification results."""

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
from pathlib import Path
import secrets
import signal
import statistics
import subprocess
import tempfile
import threading
import time
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


@contextmanager
def peer(label):
    release = threading.Event()
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            seen.append((dict(self.headers), body))
            status = 503 if body == b"fail" else 200
            self.send_response(status)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("X-Test-Arm", label)
            self.end_headers()
            self.wfile.write(b"first")
            self.wfile.flush()
            if body == b"stream":
                release.wait(5)
            self.wfile.write(b"last")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port, seen, release
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join()


def request(port, body=b"probe", token="", workflow="batch", first_chunk=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=8)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body,
            {
                "Authorization": f"Bearer {token}",
                "Cookie": "private",
                "X-RunEconomy-Workflow-Id": workflow,
                "Content-Type": "application/json",
            },
        )
        response = conn.getresponse()
        if first_chunk:
            assert response.read(5) == b"first"
            first_chunk.set()
            assert response.read() == b"last"
        else:
            response.read()
        return response.status, response.getheader("X-Test-Arm")
    finally:
        conn.close()


def timings(port, token, requests, concurrency):
    def once(i):
        start = time.perf_counter()
        status, _ = request(port, token=token, workflow=f"load-{i}")
        if status != 200:
            raise RuntimeError(f"load probe returned {status}")
        return (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        times = sorted(pool.map(once, range(requests)))
    return {
        "requests": requests,
        "workers": concurrency,
        "requests_per_second": round(requests / (time.perf_counter() - start), 2),
        "median_ms": round(statistics.median(times), 3),
        "p95_ms": round(times[(95 * len(times) - 1) // 100], 3),
    }


def qualify(binary, root):
    with ExitStack() as stack:
        peers = {
            name: stack.enter_context(peer(name))
            for name in ("a-base", "a-test", "b-base", "b-test")
        }
        config = {"listen": "127.0.0.1:0", "tenants": []}
        tokens = {t: secrets.token_urlsafe(32) for t in ("a", "b")}
        for tenant in tokens:
            config["tenants"].append(
                {
                    "name": tenant,
                    "token_env": tenant,
                    "policy_file": str(root / tenant),
                    "baseline": f"http://127.0.0.1:{peers[tenant + '-base'][0]}",
                    "candidate": f"http://127.0.0.1:{peers[tenant + '-test'][0]}",
                }
            )
        config_file = root / "config"
        config_file.write_text(json.dumps(config))
        with subprocess.Popen(
            [binary, config_file],
            env={**os.environ, **tokens},
            stdout=subprocess.PIPE,
            text=True,
        ) as proc:
            try:
                port = int(proc.stdout.readline().strip().split(":")[-1])
                assert request(port, token="unknown")[0] == 401
                assert request(port, token=tokens["b"]) == (200, "b-base")
                assert request(
                    port, b"stream", tokens["a"], first_chunk=peers["a-base"][2]
                ) == (200, "a-base")
                headers, body = peers["a-base"][1][-1]
                headers = {k.lower(): v for k, v in headers.items()}
                assert (
                    "authorization" not in headers
                    and "cookie" not in headers
                    and body == b"stream"
                )
                policy = {
                    "tenant": "a",
                    "epoch": "test",
                    "candidate_basis_points": 10000,
                    "expires_unix": int(time.time()) + 600,
                }
                (root / "a").write_text(json.dumps(policy))
                assert request(port, token=tokens["a"]) == (200, "a-test")
                assert request(port, token=tokens["a"], workflow="") == (200, "a-base")
                for _ in range(3):
                    assert request(port, b"fail", tokens["a"]) == (503, "a-test")
                assert request(port, token=tokens["a"]) == (200, "a-base")
                (root / "b").write_text(json.dumps(policy))
                assert request(port, token=tokens["b"]) == (200, "b-base")
                (root / "a").write_text(
                    json.dumps({**policy, "epoch": "expired", "expires_unix": 1})
                )
                assert request(port, token=tokens["a"]) == (200, "a-base")
                (root / "a").write_text("{")
                assert request(port, token=tokens["a"]) == (200, "a-base")
                return {
                    "gateway_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
                    "checks": [
                        "authentication",
                        "tenant routing",
                        "credential stripping",
                        "partial stream delivery",
                        "candidate selection",
                        "uncorrelated baseline",
                        "three-failure circuit",
                        "expiry",
                        "wrong-tenant policy",
                        "malformed policy fallback",
                    ],
                    "direct": timings(peers["a-base"][0], "", 128, 4),
                    "via_ingress": timings(port, tokens["a"], 128, 4),
                }
            finally:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        print(json.dumps(qualify(args.binary.resolve(), Path(scratch)), indent=2))
