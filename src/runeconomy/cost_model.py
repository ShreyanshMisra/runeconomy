"""Versioned cost models that turn attempt records into economics.

A cost model is declared in the manifest (``cost_model``, schema 0.4) and is
therefore covered by the manifest fingerprint and by ``experiment freeze``.
It is the ``attempt_economics`` callable the runners already accept: each
population attempt receives ``record["economics"]`` before any decision is
made, and the ``usd_per_1k_successful_workflows`` and
``successful_workflows_per_gpu_hour`` metric gates read it.

Two kinds are supported.

``gpu_hourly``
    Reserved accelerator time priced per GPU-hour. An attempt is charged its
    wall time multiplied by ``gpus_per_variant``. Under concurrent load the
    reserved time is shared, so the charge is divided by the attempt's
    time-weighted mean in-flight count (``record.load.mean_in_flight``); the
    charges of one block then sum to roughly the block's reserved GPU time.
    This is a fair-share attribution, not a measurement of kernel time.

``per_token``
    Provider list prices per million input, cached-input and output tokens.
    An attempt with unknown token counts has unknown cost: it is never
    priced as zero.

The model's canonical SHA-256 is recorded with every economics attachment, so
a result names exactly which prices produced its cost gates.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Iterable

from .metric_gates import Observation


COST_MODEL_SCHEMA_VERSION = "0.1"
COST_MODEL_KINDS = ("gpu_hourly", "per_token", "request_rates")
_GPU_FIELDS = {"schema_version", "kind", "usd_per_gpu_hour", "gpus_per_variant", "source"}
_TOKEN_FIELDS = {
    "schema_version",
    "kind",
    "usd_per_1m_input_tokens",
    "usd_per_1m_cached_input_tokens",
    "usd_per_1m_output_tokens",
    "source",
}


class CostModelError(ValueError):
    """A cost-model declaration that cannot be applied."""


def _number(value: Any, field: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise CostModelError(f"cost_model.{field} must be a finite number")
    if value < 0 or (positive and value == 0):
        raise CostModelError(
            f"cost_model.{field} must be {'positive' if positive else 'non-negative'}"
        )
    return float(value)


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and value >= 0 else None


def _integer(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


@dataclass(frozen=True)
class CostModel:
    kind: str
    payload: Mapping[str, Any]

    @property
    def sha256(self) -> str:
        canonical = json.dumps(dict(self.payload), sort_keys=True, separators=(",", ":"))
        return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return dict(self.payload)

    def __call__(self, record: Mapping[str, Any]) -> dict[str, Any]:
        return self.economics(record)

    def economics(self, record: Mapping[str, Any]) -> dict[str, Any]:
        if self.kind == "gpu_hourly":
            return self._gpu_hourly(record)
        if self.kind == "request_rates":
            metrics = record.get("metrics") or {}
            requests = metrics.get("request_usage") if "metrics" in record else [record]
            costs = []
            for request in requests or []:
                field = self.payload["selector"]
                key = request.get(field) or (request.get("response_model") if field == "model" else None)
                rate = self.payload["rates"].get(key)
                if rate is None:
                    costs.append(None)
                else:
                    costs.append(CostModel("per_token", rate)._per_token(request)["cost_usd"])
            return {"cost_usd": sum(costs) if costs and None not in costs else None,
                    "gpu_time_ms": None, "cost_model_sha256": self.sha256, "attribution": "request_rates"}
        return self._per_token(record)

    def price_record(self) -> dict[str, Any]:
        return {"model": self.to_dict(), "sha256": self.sha256}

    def _gpu_hourly(self, record: Mapping[str, Any]) -> dict[str, Any]:
        duration = attempt_wall_time_ms(record)
        share = 1.0
        load = record.get("load")
        if isinstance(load, Mapping):
            mean = _finite(load.get("mean_in_flight"))
            if mean is None or mean <= 0:
                duration = None
            else:
                share = max(1.0, mean) * load.get("unit_step_count", 1)
        gpus = float(self.payload["gpus_per_variant"])
        gpu_time = None if duration is None else duration * gpus / share
        cost = (
            None
            if gpu_time is None
            else gpu_time / 3_600_000.0 * float(self.payload["usd_per_gpu_hour"])
        )
        return {
            "cost_usd": cost,
            "gpu_time_ms": gpu_time,
            "cost_model_sha256": self.sha256,
            "attribution": (
                "fair_share_reserved_gpu_time" if isinstance(load, Mapping) else "reserved_gpu_time"
            ),
            "wall_time_ms": duration,
            "concurrency_share": share,
        }

    def _per_token(self, record: Mapping[str, Any]) -> dict[str, Any]:
        tokens = attempt_tokens(record)
        requests = (record.get("metrics") or {}).get("request_usage")
        if requests is not None:
            rows = [attempt_tokens(request) for request in requests]
            for field in tokens:
                counts = [row[field] for row in rows]
                tokens[field] = sum(counts) if counts and None not in counts else None
        input_tokens, cached, output = tokens["input_tokens"], tokens["cached_tokens"], tokens["output_tokens"]
        cost: float | None = None
        regular = float(self.payload["usd_per_1m_input_tokens"])
        cached_price = self.payload.get("usd_per_1m_cached_input_tokens")
        discounted = cached_price is not None and cached_price != regular
        if (input_tokens is not None and output is not None
                and (cached is None or cached <= input_tokens)
                and (not discounted or cached is not None or input_tokens == 0)):
            cache_adjustment = (cached or 0) * (float(cached_price) - regular) if discounted else 0.0
            cost = (input_tokens * regular + cache_adjustment
                    + output * float(self.payload["usd_per_1m_output_tokens"])) / 1_000_000
        return {
            "cost_usd": cost,
            "gpu_time_ms": None,
            "cost_model_sha256": self.sha256,
            "attribution": "provider_list_price",
            **tokens,
        }


def attempt_wall_time_ms(record: Mapping[str, Any]) -> float | None:
    """Wall time of one attempt (agent process or static request/workflow)."""

    load = record.get("load")
    if isinstance(load, Mapping):
        started, ended = _finite(load.get("started_ms")), _finite(load.get("ended_ms"))
        if started is not None and ended is not None and ended >= started:
            return ended - started
    metrics = record.get("metrics")
    sources = [metrics] if isinstance(metrics, Mapping) else []
    sources.append(record)
    for source in sources:
        for key in ("workflow_latency_ms", "process_wall_time_ms", "total_latency_ms", "latency_ms"):
            value = _finite(source.get(key))
            if value is not None:
                return value
    return None


def attempt_tokens(record: Mapping[str, Any]) -> dict[str, int | None]:
    """Input, cached-input and output token counts, or None when unknown."""

    metrics = record.get("metrics")
    sources = [metrics] if isinstance(metrics, Mapping) else []
    sources.append(record)
    usage = record.get("usage")
    if isinstance(usage, Mapping):
        sources.append(usage)

    def first(*keys: str) -> int | None:
        for source in sources:
            for key in keys:
                value = _integer(source.get(key))
                if value is not None:
                    return value
        return None

    return {
        "input_tokens": first("input_tokens", "prompt_tokens", "total_input_tokens"),
        "cached_tokens": first("cached_tokens", "cached_input_tokens", "total_cached_tokens", "actual_cached_tokens"),
        "output_tokens": first("output_tokens", "completion_tokens", "total_output_tokens"),
    }


@dataclass(frozen=True)
class ArmCostModel:
    baseline: CostModel
    candidate: CostModel

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": "0.1", "baseline": self.baseline.to_dict(), "candidate": self.candidate.to_dict()}

    @property
    def sha256(self) -> str:
        return "sha256:" + hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def price_record(self) -> dict[str, Any]:
        return {"model": self.to_dict(), "sha256": self.sha256,
                "arms": {"baseline": self.baseline.price_record(), "candidate": self.candidate.price_record()}}

    def __call__(self, record: Mapping[str, Any]) -> dict[str, Any]:
        variant = record.get("variant")
        if variant not in ("baseline", "candidate"):
            raise CostModelError("per-arm pricing requires a baseline or candidate attempt")
        model = self.baseline if variant == "baseline" else self.candidate
        return {**model(record), "price_source": model.payload.get("source"), "variant": variant}


def summarize_costs(observations: Iterable[Observation]) -> dict[str, Any]:
    """Use the same workflow units and population as the cost gate, including failures."""
    groups: dict[str, list[Observation]] = {"baseline": [], "candidate": []}
    for attempt in observations:
        groups[attempt.variant].append(attempt)
    summary = {}
    for arm, attempts in groups.items():
        known = [attempt.cost_usd for attempt in attempts if attempt.cost_usd is not None]
        successes = sum(attempt.success is True for attempt in attempts)
        total = sum(known) if attempts and len(known) == len(attempts) else None
        summary[arm] = {"attempts": len(attempts), "successful_workflows": successes,
                        "priced_workflows": len(known), "total_usd": total,
                        "usd_per_1k_successful_workflows": 1000 * total / successes if total is not None and successes else None}
    return summary


def parse_cost_model(value: Any) -> CostModel | ArmCostModel | None:
    """Validate a manifest ``cost_model`` declaration."""

    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise CostModelError("cost_model must be an object")
    if value.get("schema_version") != COST_MODEL_SCHEMA_VERSION:
        raise CostModelError(
            f"cost_model.schema_version must be {COST_MODEL_SCHEMA_VERSION!r}"
        )
    if "baseline" in value or "candidate" in value:
        if set(value) != {"schema_version", "baseline", "candidate"}:
            raise CostModelError("per-arm cost_model requires exactly baseline and candidate price models")
        models = [parse_cost_model(value[arm]) for arm in ("baseline", "candidate")]
        if not all(isinstance(model, CostModel) for model in models):
            raise CostModelError("each arm must declare a single price model")
        return ArmCostModel(*models)
    kind = value.get("kind")
    if kind not in COST_MODEL_KINDS:
        raise CostModelError("cost_model.kind must be gpu_hourly, per_token or request_rates")
    if "source" in value and (not isinstance(value["source"], str) or not value["source"].strip()):
        raise CostModelError("cost_model.source must be a non-empty string when supplied")
    if kind == "request_rates":
        if set(value) - {"kind", "schema_version", "rates", "selector", "source"} or value.get("selector") not in ("step_role", "model"):
            raise CostModelError("request_rates requires a model or step_role selector and a price table")
        rates = value.get("rates")
        if not isinstance(rates, Mapping) or not rates:
            raise CostModelError("request_rates.rates must contain at least one named price")
        for key, declaration in rates.items():
            if not isinstance(key, str) or not key or not isinstance(declaration, Mapping) or declaration.get("kind") != "per_token":
                raise CostModelError("each named request rate must be a per_token declaration")
            parse_cost_model(declaration)
        return CostModel(kind, dict(value))
    if kind == "gpu_hourly":
        unknown = set(value) - _GPU_FIELDS
        if unknown:
            raise CostModelError("cost_model has unsupported fields: " + ", ".join(sorted(unknown)))
        _number(value.get("usd_per_gpu_hour"), "usd_per_gpu_hour", positive=True)
        gpus = value.get("gpus_per_variant", 1)
        if isinstance(gpus, bool) or not isinstance(gpus, int) or gpus <= 0:
            raise CostModelError("cost_model.gpus_per_variant must be a positive integer")
        payload = {**dict(value), "gpus_per_variant": gpus}
    else:
        unknown = set(value) - _TOKEN_FIELDS
        if unknown:
            raise CostModelError("cost_model has unsupported fields: " + ", ".join(sorted(unknown)))
        _number(value.get("usd_per_1m_input_tokens"), "usd_per_1m_input_tokens")
        _number(value.get("usd_per_1m_output_tokens"), "usd_per_1m_output_tokens")
        if value.get("usd_per_1m_cached_input_tokens") is not None:
            _number(value["usd_per_1m_cached_input_tokens"], "usd_per_1m_cached_input_tokens")
        payload = dict(value)
    return CostModel(kind=str(kind), payload=payload)
