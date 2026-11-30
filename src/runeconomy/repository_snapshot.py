"""Build a repository-search corpus from Git and preflight the bytes used for trials."""

from __future__ import annotations

import ast
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path


def _digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _manifest_digest(files: dict[str, str]) -> str:
    return _digest(json.dumps(files, sort_keys=True, separators=(",", ":")).encode())


def build_snapshot(repository: Path, commit: str, snapshot: Path) -> str:
    archive = subprocess.check_output(
        ["git", "archive", commit, "src/runeconomy", "scripts", "deploy", "examples"],
        cwd=repository,
    )
    snapshot.mkdir()
    files = {}
    with tarfile.open(fileobj=io.BytesIO(archive)) as tree:
        for entry in tree:
            path = Path(entry.name)
            if (
                not entry.isfile()
                or path.suffix != ".py"
                or path.name == "build_proof_2_workload.py"
            ):
                continue
            target = snapshot / path
            target.parent.mkdir(parents=True, exist_ok=True)
            data = tree.extractfile(entry).read()
            target.write_bytes(data)
            files[path.as_posix()] = _digest(data)
    (snapshot / "SNAPSHOT.json").write_text(
        json.dumps(files, indent=2, sort_keys=True) + "\n"
    )
    return _manifest_digest(files)


def verify_snapshot(snapshot: Path, tasks: list[dict]) -> str:
    files = json.loads((snapshot / "SNAPSHOT.json").read_text())
    digest = _manifest_digest(files)
    sources = {}
    for name, expected in files.items():
        path = (snapshot / name).resolve()
        if not path.is_relative_to(snapshot.resolve()):
            raise ValueError(f"snapshot path escapes repository: {name}")
        data = path.read_bytes()
        if _digest(data) != expected:
            raise ValueError(f"snapshot file digest mismatch: {name}")
        sources[name] = data.decode().splitlines()

    for task in tasks:
        if task.get("snapshot_sha256", digest) != digest:
            raise ValueError(
                f"{task['task_id']}: task and repository snapshot digests differ"
            )
        marker = {
            "call_expression": "exact call expression ",
            "string_literal": "exact string literal ",
        }[task["family"]]
        question = task["question"]
        query = ast.literal_eval(question.split(marker, 1)[1].removesuffix("?"))
        paths = task["candidate_paths"]
        if (
            not isinstance(query, str)
            or not query
            or any(name not in sources for name in paths)
        ):
            raise ValueError(f"{task['task_id']}: missing query or candidate source")
        matches = sum(query in line for name in paths for line in sources[name])
        if matches != 1:
            raise ValueError(
                f"{task['task_id']}: expected one repository match, found {matches}"
            )
    return digest


def verify_bundle(bundle: Path, selected: list[str] | None = None) -> None:
    plan = json.loads((bundle / "plan.json").read_text())
    tasks = []
    for name, experiment in plan["experiments"].items():
        if selected is not None and name not in selected:
            continue
        workspace = bundle / experiment["workspace"]
        manifest_path = workspace / "manifest.json" if workspace.is_dir() else workspace
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("mode") != "agent_process":
            continue  # Static replay does not read a repository dataset.
        if experiment.get("frozen"):
            from .freeze import verify_freeze

            state = verify_freeze(workspace)
            if (
                state["status"] != "intact"
                or state["record_sha256"] != experiment["record_sha256"]
            ):
                raise ValueError(f"{name}: frozen workspace digest mismatch")
        dataset = manifest["dataset"]
        data = (manifest_path.parent / dataset["path"]).read_bytes()
        if _digest(data) != dataset["sha256"]:
            raise ValueError(f"{name}: dataset digest mismatch")
        tasks.extend(json.loads(data)["tasks"])
    if tasks:
        verify_snapshot(bundle / "repo", tasks)
