"""Own the lifecycle of two local llama.cpp model servers for one paired study."""

import argparse
import hashlib
import json
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def server(binary, weights, log, speculation="none"):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [
        binary,
        "-m",
        weights,
        "--alias",
        "pilot-model",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--threads",
        "4",
        "--parallel",
        "1",
        "--ctx-size",
        "4096",
        "--seed",
        "42",
        "--jinja",
        "--no-webui",
        "--spec-type",
        speculation,
    ]
    with (
        log.open("xb") as handle,
        subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT) as proc,
    ):
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError("model server exited; inspect " + log.name)
                try:
                    with urllib.request.urlopen(url + "/health", timeout=1) as response:
                        if json.load(response).get("status") == "ok":
                            break
                except (OSError, ValueError):
                    pass
                time.sleep(0.25)
            else:
                raise TimeoutError("model server startup timed out")
            yield url
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


def run_closed_loop(command, timeout):
    """Keep the agent and its ingress in a process group owned by the study."""
    with subprocess.Popen(command, start_new_session=True) as process:
        try:
            code = process.wait(timeout=timeout)
            if code:
                raise subprocess.CalledProcessError(code, command)
        finally:
            # A signal or timeout can interrupt the agent before its own finally block.
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "baseline", "candidate", "gateway", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument(
        "--pairs", type=int, default=8, choices=range(1, 101), metavar="1..100"
    )
    parser.add_argument(
        "--candidate-speculation", choices=("none", "ngram-simple"), default="none"
    )
    parser.add_argument("--candidate-planner-baseline", action="store_true")
    parser.add_argument(
        "--host-usd-per-hour", type=float, help="assumed price of the whole shared host"
    )
    args = parser.parse_args()
    if args.host_usd_per_hour is not None and not 0 <= args.host_usd_per_hour < float(
        "inf"
    ):
        parser.error("host rate must be finite and nonnegative")
    os.umask(0o077)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    metadata = {
        "engine_sha256": digest(args.server),
        "gateway_sha256": digest(args.gateway),
        "baseline_weights_sha256": digest(args.baseline),
        "candidate_weights_sha256": digest(args.candidate),
    }
    metadata.update(
        candidate_speculation=args.candidate_speculation,
        candidate_planner_baseline=args.candidate_planner_baseline,
    )
    started = time.monotonic()
    with ExitStack() as stack:
        urls = [
            stack.enter_context(
                server(
                    args.server,
                    path,
                    args.output / (arm + ".log"),
                    args.candidate_speculation if arm == "candidate" else "none",
                )
            )
            for arm, path in (
                ("baseline", args.baseline),
                ("candidate", args.candidate),
            )
        ]
        run_closed_loop(
            [
                sys.executable,
                Path(__file__).with_name("run.py"),
                "--gateway",
                args.gateway,
                "--output",
                args.output / "comparison",
                "--model",
                "pilot-model",
                "--pairs",
                str(args.pairs),
                "--upstreams",
                *urls,
                *(
                    ["--candidate-planner-baseline"]
                    if args.candidate_planner_baseline
                    else []
                ),
            ],
            timeout=1800,
        )
    elapsed = time.monotonic() - started
    metadata.update(
        shared_host_seconds=elapsed,
        assumed_host_usd_per_hour=args.host_usd_per_hour,
        estimated_combined_reservation_usd=None
        if args.host_usd_per_hour is None
        else elapsed * args.host_usd_per_hour / 3600,
    )
    (args.output / "deployment.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    # SIGTERM from a job supervisor follows the same cleanup path as Ctrl-C.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
