"""Replay finished staging sessions off path against the explicit synthetic task catalog."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import signal
import sys
import time

from runeconomy.private_files import atomic_write
from runeconomy.proxy import load_session


@contextmanager
def claim(path):
    with path.open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def process(source, args, identity):
    # Unfinished or malformed captures have no terminal record and never trigger replay.
    with source.open("rb") as file:
        file.seek(0, 2)
        file.seek(max(0, file.tell() - 16384))
        lines = file.read().splitlines()
    if not lines:
        return
    try:
        close = json.loads(lines[-1])
    except (ValueError, UnicodeDecodeError):
        return
    if (
        not isinstance(close, dict)
        or close.get("record_type") != "runeconomy.proxy.session_close"
    ):
        return
    session = load_session(source)
    key = hashlib.sha256((identity + session.sha256).encode()).hexdigest()
    job = args.state / key
    job.mkdir(mode=0o700, exist_ok=True)
    with claim(job / "lock") as acquired:
        if not acquired or (job / "status.json").exists():
            return
        attempts = sorted(job.glob("attempt-*"))
        # A process killed just after a successful run can recover the completed report.
        if attempts and (attempts[-1] / "output/summary.json").is_file():
            status = {"state": "complete", "attempt": attempts[-1].name}
        elif len(attempts) >= 3:
            status = {"state": "failed", "attempts": 3}
        else:
            attempt = job / f"attempt-{len(attempts) + 1}"
            attempt.mkdir(mode=0o700)
            snapshot = attempt / "input.jsonl"
            content = source.read_bytes()
            if "sha256:" + hashlib.sha256(content).hexdigest() != session.sha256:
                raise ValueError("closed session changed before replay")
            atomic_write(snapshot, content)
            with (attempt / "worker.log").open("xb") as log:
                command = [
                    sys.executable,
                    Path(__file__).with_name("run.py"),
                    "--gateway",
                    args.gateway,
                    "--output",
                    attempt / "output",
                    "--capture-session",
                    snapshot,
                    "--pairs",
                    str(args.pairs),
                    "--sample-bps",
                    str(args.sample_bps),
                    "--model",
                    args.model,
                ]
                if args.upstreams:
                    command.extend(["--upstreams", *args.upstreams])
                with subprocess.Popen(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                ) as result:
                    try:
                        result.wait(timeout=1800)
                    finally:
                        try:
                            os.killpg(result.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
            if result.returncode == 3:
                status = {"state": "empty_cohort"}
            elif result.returncode:
                if len(attempts) < 2:
                    return
                status = {"state": "failed", "attempts": 3}
            else:
                status = {"state": "complete", "attempt": attempt.name}
        atomic_write(job / "status.json", json.dumps(status).encode())
        print(key, status["state"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inbox", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--gateway", type=Path, required=True)
    parser.add_argument("--upstreams", nargs=2)
    parser.add_argument("--model", default="fixture")
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--sample-bps", type=int, default=500)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    if not args.inbox.is_dir() or not (
        1 <= args.pairs <= 100 and 1 <= args.sample_bps <= 10000
    ):
        parser.error("supply an existing inbox, 1..100 pairs and 1..10000 basis points")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    os.umask(0o077)
    args.state.mkdir(parents=True, mode=0o700, exist_ok=True)
    identity = json.dumps(
        [
            args.model,
            args.upstreams,
            args.pairs,
            args.sample_bps,
            hashlib.sha256(args.gateway.read_bytes()).hexdigest(),
            hashlib.sha256(Path(__file__).with_name("run.py").read_bytes()).hexdigest(),
        ]
    )
    while True:
        for source in sorted(args.inbox.glob("*.jsonl")):
            if not source.is_symlink() and source.is_file():
                try:
                    process(source, args, identity)
                except (ValueError, OSError) as exc:
                    print(f"Skipped capture ({type(exc).__name__})", file=sys.stderr)
        if not args.watch:
            break
        time.sleep(5)
