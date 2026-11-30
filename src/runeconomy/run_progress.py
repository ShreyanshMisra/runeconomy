"""Read completed pair counts from the runner's append-only journals."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
import json
from pathlib import Path
import threading
import time


@contextmanager
def report_progress(manifest_path: Path, output: Path, total: int | None, notify):
    manifest = json.loads((manifest_path / "manifest.json" if manifest_path.is_dir() else manifest_path).read_text())
    agent = manifest.get("mode") == "agent_process"
    result = output if output.suffix.lower() == ".json" else output / "result.json"
    artifacts = output.with_name(output.stem + "-artifacts") if output.suffix.lower() == ".json" else output / "artifacts"
    journal = artifacts / "attempts.jsonl" if agent else result.with_name(result.name + ".trials.jsonl")
    # The CLI refuses a pre-existing journal. Its old rows must not count toward this run.
    offset = journal.stat().st_size if journal.exists() else 0
    groups = {}
    if (manifest.get("execution") or {}).get("cases_form_workflow"):
        cases = manifest["cases"]
        explicit = all(case.get("workflow_id") for case in cases)
        groups = {case["case_id"]: case["workflow_id"] if explicit else "workflow" for case in cases}
    sizes = Counter(groups.values())
    arms = defaultdict(lambda: defaultdict(dict))
    completed = set()
    successes = 0
    started = time.monotonic()

    def sample():
        nonlocal offset, successes
        if not journal.exists():
            return
        previous = len(completed)
        with journal.open("rb") as stream:
            stream.seek(offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                offset += len(line)
                row = json.loads(line)
                if row.get("record_type") in ("load_filler", "header"):
                    continue
                trial = row.get("trial") or row.get("record") or row
                variant = trial.get("variant")
                if trial.get("warmup") or trial.get("load", {}).get("role") == "warmup" or variant not in ("baseline", "candidate"):
                    continue
                case = trial.get("case_id")
                unit = trial.get("task_id") or trial.get("unit") or groups.get(case, case)
                key = (trial.get("load", {}).get("stage"), unit, trial["repetition"])
                steps = trial.get("unit_trials")
                arm = arms[key][variant]
                if steps is None:
                    arm[case] = trial.get("task_success") is True
                else:
                    arm.update({step["case_id"]: step.get("task_success") is True for step in steps if not step.get("warmup")})
                needed = sizes.get(unit, 1)
                if key not in completed and all(len(arms[key][v]) >= needed for v in ("baseline", "candidate")):
                    completed.add(key)
                    successes += all(all(side.values()) for side in arms[key].values())
        count = len(completed)
        if count > previous:
            eta = max(0, round((time.monotonic() - started) * (total - count) / count)) if total and total >= count else None
            message = f"{count} completed pairs, {successes}/{count} passed the evaluator on both arms"
            if eta is not None:
                message += f", estimated {eta}s remaining"
            notify(count, total if total and count <= total else None, message)

    stop = threading.Event()

    def monitor():
        while not stop.wait(1):
            sample()

    notify(0, total, "Starting paired comparison")
    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        sample()
