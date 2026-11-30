"""Prepare disjoint synthetic order-support tasks without making inference requests."""

from __future__ import annotations

import argparse
import hashlib
from datetime import date, timedelta
import json
from pathlib import Path
import random
import shlex
import shutil

from runeconomy.freeze import freeze_workspace
from runeconomy.workspaces import create_agent_workspace

EXAMPLE = Path(__file__).resolve().parent
FIELDS = {
    "carrier": ["Northline", "Parcelway", "Coastal Freight", "Air Parcel"],
    "warehouse": ["Reno", "Columbus", "Austin", "Allentown", "Albany"],
    "status": ["delivered", "in transit", "processing", "returned", "backordered"],
    "eta": [],
}


def prepare(root: Path, prices: dict, seed: int = 20261130) -> None:
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("study output directory must be empty")
    ids = random.Random(seed).sample(range(2000, 9999), 92)
    for split, numbers in (("calibration", ids[:12]), ("heldout", ids[12:])):
        folder = root / split
        folder.mkdir()
        rng = random.Random(f"{seed}/{split}")
        tasks, orders, answers = [], {}, {}
        for i, number in enumerate(numbers):
            order = f"A-{number}"
            record = {field: rng.choice(values) for field, values in FIELDS.items() if values}
            record["eta"] = str(date(2026, 12, 1) + timedelta(days=rng.randrange(75)))
            orders[order] = record
            field = list(FIELDS)[i % len(FIELDS)]
            task = f"lookup-{number}"
            tasks.append({"task_id": task, "question": f"Please check order {order}. What is its {field}? Requested field: {field}"})
            answers[task] = record[field]
        for file, data in (("orders.json", {"orders": orders}), ("tasks.json", {"tasks": tasks}), ("answers.json", answers)):
            (folder / file).write_text(json.dumps(data, indent=2) + "\n")
        shutil.copyfile(EXAMPLE / "agent.py", folder / "agent.py")
        shutil.copyfile(EXAMPLE / "study_evaluator.py", folder / "evaluator.py")
        agent = shlex.join(["python", str(folder / "agent.py"), "--max-tokens", "512"])
        create_agent_workspace(output=folder / "experiment", baseline_command=agent + " --arm hosted",
            candidate_command=agent + " --arm self-hosted", dataset_path=folder / "tasks.json",
            evaluator_path=folder / "evaluator.py", identity_policy={"schema_version":"0.1","minimum_grade":"provider_declared"},
            optimization_target="engine_change_latency", latency_semantics="noninferiority",
            max_latency_regression_ms=250, seed=seed, cost_model=prices, timeout_seconds=75,
            metric_gates=[{"metric":"usd_per_1k_successful_workflows","statistic":"ratio","semantics":"superiority","margin":0}])


def freeze_heldout(root: Path) -> dict:
    folder = root / "heldout"
    workspace = folder / "experiment"
    if (workspace / "preregistration.json").exists():
        return freeze_workspace(workspace)
    calibration = root / "calibration/results/result.json"
    result = json.loads(calibration.read_text())
    if not all(row["successful_workflows"] > 0 for row in result["economics"].values()):
        raise ValueError("both arms must demonstrate functioning inference and scoring during calibration")
    manifest_path = workspace / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["design"] = {"planning": {
        "schema_version": "0.1", "hypothesis": "Self-hosted serving reduces cost per successful order lookup within the quality and latency gates.",
        "intervention": "Switch the two inference calls from the hosted service to self-hosted vLLM.",
        "intervention_variables": ["backend_identity"], "identity_change": True,
        "predicted_direction": "decrease", "claim": {"level": "workflow", "primary_metric": "workflow_latency_ms"},
        "calibration": {"artifact_sha256": "sha256:" + hashlib.sha256(calibration.read_bytes()).hexdigest()},
        "heldout": {"artifact_sha256": manifest["dataset"]["sha256"], "operator_declared_unseen": True},
        "evaluator_frozen": True, "gates_frozen": True,
        "stopping_rule": {"kind": "fixed_sample", "favorable_result_dependent": False},
        "claim_boundary": "80 synthetic single-order lookups on this provider window, at one active GPU and one sequential request stream.",
        "measurement_scope": {"tool_time": True, "concurrency": False, "routing": False, "production_behavior": False}
    }}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return freeze_workspace(workspace, lock_files=[folder / name for name in ("agent.py", "orders.json", "answers.json")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prices", type=Path)
    parser.add_argument("--freeze-heldout", action="store_true")
    args = parser.parse_args()
    if args.freeze_heldout:
        print(json.dumps(freeze_heldout(args.output), indent=2))
    elif args.prices:
        prepare(args.output, json.loads(args.prices.read_text()))
    else:
        parser.error("provide --prices or --freeze-heldout")
