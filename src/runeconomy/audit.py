"""Turn local proxy captures into diagnostics and reviewed replay workspaces."""

from __future__ import annotations

import hashlib
import html
import math
import shlex
from pathlib import Path

from .experiment_init import (
    AUTOMATABLE_TEMPLATES,
    initialize_experiment,
    select_finding,
)
from .experiments import ExperimentValidationError
from .models import TraceValidationError
from .proxy.upstream import UpstreamConfigurationError, UpstreamTarget
from .proxy.session import (
    CANDIDATE_STRATEGY_MOVE_VOLATILE,
    import_proxy_session,
    load_session,
)
from .workspaces import create_workspace_from_evidence


def _findings(bundle: dict) -> list[dict]:
    return bundle.get("analysis", bundle).get("findings", [])


def _rank(finding: dict) -> tuple:
    return (
        finding.get("estimated_reducible_tokens") or 0,
        finding.get("estimated_reducible_ms") or 0,
        len(finding.get("affected_request_ids", [])),
    )


def audit_session(
    path: Path,
    *,
    input_rate: float | None = None,
    cached_rate: float | None = None,
    output_rate: float | None = None,
) -> dict:
    for rate in (input_rate, cached_rate, output_rate):
        if rate is not None and (not math.isfinite(rate) or rate < 0):
            raise ExperimentValidationError(
                "token prices must be finite nonnegative USD per million"
            )
    try:
        bundle = import_proxy_session(path)
    except TraceValidationError as exc:
        if "no workflow contains a completed inference exchange" not in str(exc):
            raise
        session = load_session(path)
        bundle = {
            "runs": [],
            "proxy_session": {
                "workflow_count": 0,
                "exchange_count": len(session.exchanges),
                "clean_close": bool(session.close and session.close.get("clean")),
                "limitations": [
                    *session.diagnostics,
                    "No completed inference calls were available.",
                ],
                "counters": (session.close or {}).get("counters"),
            },
        }
    summary = bundle["proxy_session"]
    requests = [
        request
        for run in bundle.get("runs", [bundle])
        for request in run["trace"]["requests"]
    ]
    usage = {}
    for key in ("input_tokens", "cached_input_tokens", "output_tokens"):
        known = [
            request["metrics"][key]
            for request in requests
            if request["metrics"].get(key) is not None
        ]
        usage[key] = {
            "observed": sum(known) if known else None,
            "reporting_calls": len(known),
        }

    rows = []
    for item in sorted(_findings(bundle), key=_rank, reverse=True):
        row = {
            key: item.get(key)
            for key in (
                "finding_id",
                "title",
                "rule_id",
                "summary",
                "affected_request_ids",
                "evidence_level",
                "confidence",
                "estimated_reducible_tokens",
                "estimated_reducible_ms",
                "suggested_experiment",
            )
        }
        tokens = row["estimated_reducible_tokens"]
        target = item.get("optimization_target")
        price = None
        if (
            target == "cache_reuse"
            and input_rate is not None
            and cached_rate is not None
        ):
            price = input_rate - cached_rate
        elif item.get("predicted_metric") == "output_tokens":
            price = output_rate
        elif target == "input_tokens":
            price = input_rate
        row["estimated_opportunity_usd"] = (
            None if tokens is None or price is None else tokens * price / 1e6
        )
        row["tool_definition_tokens"] = item.get("supporting_metrics", {}).get(
            "tool_segment_tokens"
        )
        rows.append(row)
    command = None
    if rows:
        command = shlex.join(
            [
                "runeconomy",
                "quick-compare",
                str(path),
                "--finding-id",
                rows[0]["finding_id"],
            ]
        )
    return {
        "workflow_count": summary["workflow_count"],
        "exchange_count": summary["exchange_count"],
        "analyzed_calls": len(requests),
        "clean_close": summary["clean_close"],
        "limitations": summary["limitations"],
        "capture_counters": summary["counters"],
        "usage": usage,
        "findings": rows,
        "next_command": command,
        "prices_per_million_usd": {
            "input": input_rate,
            "cached_input": cached_rate,
            "output": output_rate,
        },
    }


def audit_lines(report: dict) -> list[str]:
    lines = [
        f"{report['analyzed_calls']} analyzed calls across {report['workflow_count']} workflows "
        f"({report['exchange_count']} recorded exchanges)."
    ]
    for row in report["findings"]:
        lines.extend(
            [
                "",
                row["title"],
                row["summary"],
                "Calls: " + ", ".join(row["affected_request_ids"]),
            ]
        )
        lines.append(
            f"Evidence: {row['evidence_level']}. Confidence: {row['confidence']}."
        )
        if row["tool_definition_tokens"] is not None:
            lines.append(
                f"Observed tool-definition footprint: {row['tool_definition_tokens']} tokens."
            )
        if row["estimated_reducible_tokens"] is not None:
            lines.append(
                f"Estimated token opportunity: {row['estimated_reducible_tokens']}."
            )
        if row["estimated_reducible_ms"] is not None:
            lines.append(
                f"Estimated latency opportunity: {row['estimated_reducible_ms']} ms."
            )
        if row["estimated_opportunity_usd"] is not None:
            lines.append(
                f"Estimated opportunity at supplied prices: ${row['estimated_opportunity_usd']:.6f}."
            )
        lines.append(row["suggested_experiment"])
    if not report["findings"]:
        lines.append("No detector finding in the available evidence.")
    for name, usage in report["usage"].items():
        value = usage["observed"] if usage["observed"] is not None else "unknown"
        lines.append(
            f"{name}: {value} observed ({usage['reporting_calls']} reporting calls)."
        )
    lines.extend(report["limitations"])
    for key in (
        "observations_dropped",
        "record_errors",
        "token_resolution_unknown",
        "token_resolution_incomplete_at_close",
        "observations_after_close",
    ):
        count = (report.get("capture_counters") or {}).get(key)
        if count:
            lines.append(f"{key}: {count}")
    if report["next_command"]:
        lines.extend(["", report["next_command"]])
    return lines


def write_audit_html(path: Path, report: dict, capture: Path) -> None:
    if path.exists() and path.samefile(capture):
        raise ExperimentValidationError(
            "choose an HTML output path different from the session"
        )
    lines = audit_lines(report)
    headings = {row["title"] for row in report["findings"]}
    paragraphs = []
    for line in filter(None, lines):
        tag = (
            "h2"
            if line in headings
            else "pre"
            if line == report["next_command"]
            else "p"
        )
        paragraphs.append(f"<{tag}>{html.escape(line)}</{tag}>")
    body = "\n".join(paragraphs)
    document = (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Inference waste audit</title><style>:root{color-scheme:light dark}"
        "body{max-width:60rem;margin:3rem auto;padding:0 1.5rem;font:1rem/1.5 system-ui}"
        "p{overflow-wrap:anywhere}h2{margin:2rem 0 .5rem}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><main><h1>Inference waste audit</h1>"
        + body
        + "</main></html>"
    )
    try:
        path.write_text(document, encoding="utf-8")
    except OSError as exc:
        raise ExperimentValidationError(
            f"cannot write audit report {path}: {exc}"
        ) from exc


def quick_compare(
    path: Path,
    output: Path,
    *,
    finding_id: str | None,
    doctor: dict | None,
    backend: dict,
    evaluator: dict | None,
    sampling: dict | None = None,
    repetitions: int | None = None,
) -> dict:
    evidence = import_proxy_session(path)
    findings = sorted(_findings(evidence), key=_rank, reverse=True)
    if not findings:
        raise ExperimentValidationError(
            "no detector finding is available for comparison"
        )
    finding = (
        select_finding({"findings": findings}, finding_id)
        if finding_id
        else findings[0]
    )
    selected = finding["finding_id"]
    template = finding.get("experiment_template_id")
    command = shlex.join(
        [
            "runeconomy",
            "quick-compare",
            str(path),
            "--finding-id",
            selected,
            "--output",
            str(output),
        ]
    )

    def needs(*items: str) -> dict:
        return {
            "status": "needs_input",
            "finding_id": selected,
            "required_inputs": list(items),
            "workspace": None,
            "next_command": command,
        }

    if template not in AUTOMATABLE_TEMPLATES:
        result = needs(
            "This change needs baseline and candidate agent commands, a task dataset and a workflow evaluator."
        )
        result["next_command"] = (
            "runeconomy experiment init --mode agent-process --help"
        )
        return result
    if finding.get("capture_workflow_grouping", {}).get("ambiguous"):
        return needs(
            "Recapture with X-RunEconomy-Workflow-Id for each concurrent workflow."
        )

    initial_reason = finding.get("unsupported_reason") or ""
    if (
        "static replay requires a vLLM upstream" in initial_reason
        or "cannot be replayed statically" in initial_reason
    ):
        result = needs(initial_reason)
        result["next_command"] = (
            "runeconomy experiment init --mode agent-process --help"
        )
        return result
    observed = finding["experiment_parameters"]["backend"]
    supplied = dict(backend)
    doctor_fields = []
    if doctor is not None:
        if not isinstance(doctor.get("model_ids"), list) or not isinstance(
            doctor.get("identity"), dict
        ):
            raise ExperimentValidationError(
                "expected a saved doctor JSON report with model_ids and identity"
            )
        if doctor.get("backend") != observed["kind"]:
            raise ExperimentValidationError(
                "doctor report backend differs from the capture"
            )
        endpoint = doctor.get("endpoint_sha256")
        if endpoint and endpoint != endpoint_digest(observed["base_url"]):
            raise ExperimentValidationError(
                "doctor report endpoint differs from the capture"
            )
        if observed.get("model") not in doctor.get("model_ids", []):
            raise ExperimentValidationError(
                "doctor report does not identify the captured model"
            )
        capability = doctor.get(observed.get("api_dialect"), {})
        if (
            not isinstance(capability, dict)
            or capability.get("status") == "unsupported"
        ):
            raise ExperimentValidationError(
                "doctor reports that the captured replay dialect is unsupported"
            )
        detected = {"backend_version": doctor.get("backend_version")}
        identity = doctor.get("identity", {})
        for source, target in (
            ("model_revision", "model_revision"),
            ("chat_template_identity", "chat_template_digest"),
        ):
            entry = identity.get(source, {})
            if isinstance(entry, dict) and entry.get("status") == "supported":
                detected[target] = entry.get("value")
        for key, value in detected.items():
            if value is None:
                continue
            if any(
                key in fields and fields[key] != value
                for fields in (observed, supplied)
            ):
                raise ExperimentValidationError(f"doctor conflicts with backend.{key}")
            if not endpoint and key not in observed:
                raise ExperimentValidationError(
                    "rerun doctor against the captured endpoint to bind its identity observations"
                )
            supplied[key] = value
            doctor_fields.append(f"backend.{key}")

    context = {
        "backend": supplied,
        "experiment_template_id": template,
        "execution": {
            "repetitions": repetitions if repetitions is not None else 1,
            "cache_treatment": "warm",
            "require_evaluation": True,
        },
        "acceptance": {"primary_metric": "total_latency_ms"},
    }
    if evaluator is not None:
        context["evaluator"] = evaluator
    if sampling is not None:
        context["sampling"] = sampling
    if template == "prompt.move_dynamic_metadata":
        context["candidate_strategy"] = CANDIDATE_STRATEGY_MOVE_VOLATILE
    run = next(
        run
        for run in evidence.get("runs", [evidence])
        if any(item["finding_id"] == selected for item in _findings(run))
    )
    prepared = import_proxy_session(
        path, workflow_id=run["trace"]["trace_id"], context=context
    )
    if prepared["source"]["sha256"] != evidence["source"]["sha256"]:
        raise ExperimentValidationError(
            "session changed during preparation; retry with a closed capture"
        )
    finding = next(
        item for item in _findings(prepared) if item["finding_id"] == selected
    )
    params = finding["experiment_parameters"]
    inputs = []
    blocker = finding.get("unsupported_reason") or ""
    if evaluator is None:
        inputs.append(
            "Supply --expect REGEX for the expected response, or --evaluator FILE for your evaluator definition."
        )
    for key in (
        "model_revision",
        "tokenizer_revision",
        "chat_template_digest",
        "hardware",
        "backend_version",
        "block_size",
        "engine_config",
    ):
        if not params["backend"].get(key):
            inputs.append(f"Supply backend.{key} using --backend-field {key}=VALUE.")
    if not params.get("sampling"):
        inputs.append("Supply the intended generation settings using --sampling JSON.")
    if blocker:
        inputs.append(blocker)
    if inputs:
        return needs(*inputs)
    provenance = params["replay_provenance"]
    provenance["doctor"] = doctor_fields
    provenance["defaults"] = [
        "execution.cache_treatment",
        "execution.require_evaluation",
        "acceptance.primary_metric",
        "acceptance.task_success_method",
        "acceptance.min_completed_rate",
        "acceptance.max_task_success_regression",
    ]
    provenance["operator_supplied"] = [
        key
        for key in provenance["operator_supplied"]
        if key not in doctor_fields and key not in {"execution", "acceptance"}
    ]
    provenance["defaults" if repetitions is None else "operator_supplied"].append(
        "execution.repetitions"
    )
    draft = initialize_experiment(finding)
    if draft.get("generation_status") == "unresolved":
        return needs(
            *(
                f"{field['path']}: {field['reason']}"
                for field in draft["unresolved_fields"]
            )
        )
    create_workspace_from_evidence(
        prepared, evidence_path=path, finding_id=selected, output=output
    )
    return {
        "status": "prepared",
        "workspace": str(output),
        "finding_id": selected,
        "required_inputs": [],
        "next_command": shlex.join(["runeconomy", "experiment", "plan", str(output)]),
    }


def endpoint_digest(url: str) -> str:
    try:
        canonical = UpstreamTarget.parse(url).root_url
    except UpstreamConfigurationError:
        # Other doctor adapters may accept endpoints the capture proxy cannot use.
        canonical = url
    return hashlib.sha256(canonical.encode()).hexdigest()
