"""Embeddable read-only operations shared by the CLI and MCP server."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .adapters import create_adapter
from .analysis import analyze_trace
from .audit import audit_session, endpoint_digest
from .cost_model import parse_cost_model
from .proxy import import_proxy_session
from .backends import discover_vllm_capabilities
from .detectors import diagnose_result
from .experiments import ExperimentManifest, ExperimentValidationError
from .freeze import verify_freeze
from .models import Trace, TraceValidationError
from .planning import plan_experiment, worked_examples
from .workspaces import resolve_static_manifest, validate_experiment_artifact

__all__ = ["audit_session", "parse_cost_model", "import_proxy_session", "inspect_backend", "analyze_path", "validate_path", "plan_experiment", "worked_examples"]

def _load_trace(path: Path) -> Trace:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except OSError as exc:
        raise TraceValidationError(f"cannot read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise TraceValidationError(
            f"{path}:{exc.lineno}:{exc.colno}: invalid JSON: {exc.msg}"
        ) from exc
    return Trace.from_dict(payload)

def _load_json_object(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except OSError as exc:
        raise ExperimentValidationError(f"cannot read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ExperimentValidationError(
            f"{path}:{exc.lineno}:{exc.colno}: invalid JSON: {exc.msg}"
        ) from exc
    if not isinstance(payload, dict):
        raise ExperimentValidationError(f"{path} must contain a JSON object")
    return payload

def _require_trusted_evaluators(
    manifest: ExperimentManifest, allow_exec_evaluators: bool
) -> None:
    if manifest.uses_executable_evaluators() and not allow_exec_evaluators:
        raise ExperimentValidationError(
            "manifest contains python or command evaluators that execute local code; "
            "review the manifest and pass --allow-exec-evaluators to continue"
        )

def _freeze_state(path: Path) -> dict[str, Any]:
    try:
        state = verify_freeze(path)
    except ExperimentValidationError:
        return {"status": "drifted", "record_sha256": None}
    return {"status": state["status"], "record_sha256": state["record_sha256"]}


def analyze_path(path: Path) -> dict:
    raw = _load_json_object(path) if path.suffix == ".json" else None
    if isinstance(raw, Mapping) and isinstance(raw.get("decision"), Mapping):
        return diagnose_result(raw)
    trace = Trace.from_dict(raw) if raw is not None else _load_trace(path)
    return analyze_trace(trace, dependency_evidence=(raw or {}).get("dependency_evidence"))


def validate_path(path: Path, *, doctor_report: Path | None = None, allow_exec_evaluators: bool = False) -> dict:
    doctor = _load_json_object(doctor_report) if doctor_report else None
    report = validate_experiment_artifact(path, doctor_report=doctor)
    if report["runnable"] and report["mode"] == "static_request":
        _require_trusted_evaluators(resolve_static_manifest(path), allow_exec_evaluators)
    return {**report, "freeze": _freeze_state(path)}


def inspect_backend(kind: str, url: str, *, vllm_probe=discover_vllm_capabilities, **options: Any) -> dict:
    if kind == "vllm":
        report = vllm_probe(url, **options).to_dict()
    else:
        report = create_adapter(kind, url, **options).discover()
    return {**report, "endpoint_sha256": endpoint_digest(url)}
