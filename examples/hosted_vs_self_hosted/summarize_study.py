"""Export public aggregate Study 3 results from the private run directory."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def summarize(root: Path) -> dict:
    result_file = root / "heldout/results/result.json"
    result = json.loads(result_file.read_text())
    variants = result["summary"]["variants"]
    timestamps = []
    for attempt in result["attempts"]:
        artifacts = attempt["artifacts"]
        path = result_file.parent / "artifacts" / artifacts["directory"] / artifacts["trace"]
        trace = json.loads(path.read_text())
        for resource in trace["resourceSpans"]:
            for scope in resource["scopeSpans"]:
                for span in scope["spans"]:
                    timestamps.extend(int(span[key]) for key in ("startTimeUnixNano", "endTimeUnixNano"))
    window = [datetime.fromtimestamp(ns / 1e9, timezone.utc).isoformat(timespec="seconds")
              for ns in (min(timestamps), max(timestamps))]
    return {
        "result_type": "runeconomy.hosted_migration_study", "study": 3,
        "title": "Study 3 · Hosted vs self-hosted order lookups",
        "provider_window_utc": window, "preregistration": result["preregistration"],
        "private_result_sha256": "sha256:" + hashlib.sha256(result_file.read_bytes()).hexdigest(),
        "decision": {"status": result["decision"]["status"], "decisive_gate": result["decision"]["decisive_gate"]["name"]},
        "pricing": result["design"]["cost_model"], "economics": result["economics"],
        "task_success_inference": result["summary"]["effects"]["task_success"],
        "paired_latency_ms": result["summary"]["effects"]["workflow_latency_ms"],
        "arms": {name: {
            **{key: variant[key] for key in ("attempt_count", "evaluated_count", "status_counts", "task_success_count")},
            "successful_latency_ms": variant["successful_task_metrics"]["workflow_latency_ms"],
        } for name, variant in variants.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_run_directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.private_run_directory), indent=2, sort_keys=True))
