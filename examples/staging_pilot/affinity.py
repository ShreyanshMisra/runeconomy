"""Compare round-robin and declared prefix affinity on two fresh, single-slot llama.cpp replicas."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import secrets
import signal
import statistics
import subprocess
import time
import urllib.request

from runeconomy.proxy import start_capture
from serve_pair import digest, server


def benchmark(mode, args, root):
    token = secrets.token_urlsafe(32)
    with ExitStack() as stack:
        sidecars = []
        for i in range(2):
            backend = stack.enter_context(
                server(args.server, args.weights, root / f"{mode}-{i}.log")
            )
            proxy = start_capture(
                backend,
                str(root / f"{mode}-{i}.jsonl"),
                token_resolution="off",
                payload_capture="digest_only",
            )
            stack.callback(proxy.stop)
            sidecars.append(proxy.base_url.removesuffix("/v1"))
        config = {
            "listen": "127.0.0.1:0",
            "tenants": [
                {
                    "name": "affinity",
                    "token_env": "PILOT_TOKEN",
                    "baseline": sidecars[0],
                    "baseline_replicas": sidecars[1:],
                    "routing": mode,
                    "candidate": "http://127.0.0.1:9",
                    "policy_file": str(root / "absent.json"),
                }
            ],
        }
        config_path = root / f"{mode}.json"
        config_path.write_text(json.dumps(config))
        # Pick two prefix IDs mapped to different slots; this exercises locality under balanced load.
        ids = {}
        for i in range(100):
            key = f"group-{i}"
            slot = (
                int.from_bytes(
                    hashlib.sha256(b"affinity\0" + key.encode()).digest()[:4], "big"
                )
                % 2
            )
            ids.setdefault(slot, key)
            if len(ids) == 2:
                break
        latencies, hits, evaluated = [], [], []
        with subprocess.Popen(
            [args.gateway, config_path],
            env={**os.environ, "PILOT_TOKEN": token},
            stdout=subprocess.PIPE,
            text=True,
        ) as process:
            try:
                address = process.stdout.readline().strip().split()[1]
                for turn in range(16):
                    group = (turn // 2) % 2
                    prefix = (
                        "Invoices are purple. " if group else "Lemons are yellow. "
                    ) * 100
                    body = {
                        "model": "pilot-model",
                        "messages": [
                            {
                                "role": "user",
                                "content": prefix + f"Reply OK. Ticket {turn}.",
                            }
                        ],
                        "temperature": 0,
                        "max_tokens": 1,
                        "cache_prompt": True,
                        "timings_per_token": True,
                    }
                    request = urllib.request.Request(
                        f"http://{address}/v1/chat/completions",
                        data=json.dumps(body).encode(),
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": f"Bearer {token}",
                            "x-runeconomy-workflow-id": f"ticket-{turn}",
                            "x-runeconomy-prefix-id": ids[group],
                        },
                    )
                    started = time.perf_counter()
                    with urllib.request.urlopen(request, timeout=60) as response:
                        item = json.load(response)
                    latencies.append((time.perf_counter() - started) * 1000)
                    reported = (
                        item.get("usage", {})
                        .get("prompt_tokens_details", {})
                        .get("cached_tokens")
                    )
                    hits.append(reported)
                    evaluated.append(item.get("timings", {}).get("prompt_n"))
            finally:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    process.kill()
    return {
        "requests": len(latencies),
        "median_request_ms": round(statistics.median(latencies), 3),
        "cached_tokens": sum(hits) if None not in hits else None,
        "evaluated_prompt_tokens": sum(evaluated) if None not in evaluated else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("server", "gateway", "weights", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    result = {
        "workload": "Two repeating synthetic prefixes, two single-slot replicas, sequential traffic",
        "weights_sha256": digest(args.weights),
        "engine_sha256": digest(args.server),
        "gateway_sha256": digest(args.gateway),
    }
    for mode in ("round_robin", "affinity"):
        result[mode] = benchmark(mode, args, root)
    (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
