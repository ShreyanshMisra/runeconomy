"""Run a closed-loop staging comparison with two independent smolagents executions."""

import argparse
import hashlib
import json
import os
import secrets
import signal
import subprocess
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from smolagents import OpenAIServerModel, ToolCallingAgent, tool

from runeconomy.paired_inference import outcome_counts, paired_score_exact_statistics
from runeconomy.private_files import atomic_write
from runeconomy.proxy import load_session, start_capture
from fixture import fixture_server


class EmptyCohort(ValueError):
    """No approved tasks were selected for this session."""


def receipt(order):
    return "receipt-" + hashlib.sha256(("pilot-" + order).encode()).hexdigest()[:8]


@contextmanager
def ingress(binary, root, urls):
    token = secrets.token_urlsafe(32)
    policy = root / "policy.json"
    config = {
        "listen": "127.0.0.1:0",
        "tenants": [
            {
                "name": "reference",
                "token_env": "PILOT_TOKEN",
                "baseline": urls["baseline"],
                "candidate": urls["candidate"],
                "policy_file": str(policy.resolve()),
            }
        ],
    }
    if "planner" in urls:
        config["tenants"][0]["candidate_steps"] = {"plan": urls["planner"]}
    path = root / "ingress.json"
    path.write_text(json.dumps(config))
    with subprocess.Popen(
        [binary, path],
        env={**os.environ, "PILOT_TOKEN": token},
        text=True,
        stdout=subprocess.PIPE,
    ) as process:
        try:
            ready = process.stdout.readline().strip()
            if not ready.startswith("LISTEN 127.0.0.1:"):
                raise RuntimeError("gateway failed to bind its loopback listener")
            yield "http://" + ready.split()[1] + "/v1", token, policy
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()


def trial(base, token, model_id, order, workflow):
    calls = []

    @tool
    def lookup(order: str) -> str:
        """Return a synthetic receipt code.

        Args:
            order: Four-digit order number.
        """
        calls.append(order)
        return (
            receipt(order) if order.isdigit() and len(order) == 4 else "unknown order"
        )

    started = time.monotonic()
    headers = {"x-runeconomy-workflow-id": workflow, "x-runeconomy-task-id": order}
    # The logger and HTTP client belong to this attempt. Tools have no network or write operations.
    prior = []

    def correlate(request):
        span = f"turn-{len(prior) + 1}"
        request.headers["x-runeconomy-span-id"] = span
        request.headers["x-runeconomy-step-role"] = "followup" if prior else "plan"
        request.headers["x-runeconomy-depends-on"] = prior[-1] if prior else "none"
        prior.append(span)

    with httpx.Client(
        timeout=90, trust_env=False, event_hooks={"request": [correlate]}
    ) as client:
        model = OpenAIServerModel(
            model_id=model_id,
            api_base=base,
            api_key=token,
            temperature=0,
            max_tokens=96,
            client_kwargs={
                "http_client": client,
                "default_headers": headers,
                "max_retries": 0,
                "timeout": 90,
            },
        )
        agent = ToolCallingAgent(
            tools=[lookup], model=model, max_steps=3, verbosity_level=-1
        )
        answer = str(
            agent.run(
                f"Order {order}. Use lookup to get its receipt. Return only the receipt code."
            )
        )
    return {
        "task": order,
        "workflow": workflow,
        "tool_calls": len(calls),
        "success": calls == [order] and answer.strip() == receipt(order),
        "elapsed_seconds": round(time.monotonic() - started, 6),
    }


def run(args):
    root = args.output.resolve()
    orders = [str(i) for i in range(1000, 1000 + args.pairs)]
    if args.capture_session:
        captured = load_session(args.capture_session)
        if (
            captured.diagnostics
            or not captured.close
            or not captured.close.get("clean")
        ):
            raise ValueError("replay requires a complete closed session")
        counters = captured.close["counters"]
        if any(
            counters.get(key)
            for key in (
                "record_errors",
                "observations_after_close",
                "observations_dropped",
            )
        ):
            raise ValueError("replay requires a capture without dropped observations")
        selected = set()
        for exchange in captured.exchanges:
            correlation = exchange.get("correlation", {})
            workflow, order = correlation.get("workflow_id"), correlation.get("task_id")
            if not workflow or order not in orders:
                continue
            digest = hashlib.sha256(("pilot-cohort-v1/" + workflow).encode()).digest()
            if int.from_bytes(digest[:4], "big") % 10000 < args.sample_bps:
                selected.add(order)
        orders = sorted(selected)
        if not orders:
            raise EmptyCohort(
                "no correlated tasks from the approved fixture catalog matched the sample"
            )
    root.mkdir(parents=True, mode=0o700, exist_ok=False)
    arms = ("baseline", "candidate")
    trials = {arm: [] for arm in arms}
    with ExitStack() as stack:
        sources = (
            dict(zip(arms, args.upstreams))
            if args.upstreams
            else {
                arm: stack.enter_context(fixture_server(arm == "candidate"))
                for arm in arms
            }
        )
        if args.candidate_planner_baseline:
            sources["planner"] = sources["baseline"]
        urls = {}
        for arm in sources:
            proxy = start_capture(
                sources[arm],
                str(root / f"{arm}.jsonl"),
                token_resolution="off",
                payload_capture="digest_only",
            )
            stack.callback(proxy.stop)
            urls[arm] = proxy.base_url.removesuffix("/v1")
        base, token, policy = stack.enter_context(ingress(args.gateway, root, urls))
        for i, order in enumerate(orders):
            for arm in arms if i % 2 == 0 else reversed(arms):
                atomic_write(
                    policy,
                    json.dumps(
                        {
                            "tenant": "reference",
                            "candidate_basis_points": 10000
                            if arm == "candidate"
                            else 0,
                            "epoch": "synthetic-study",
                            "expires_unix": int(time.time()) + 600,
                        }
                    ).encode(),
                )
                trials[arm].append(
                    trial(base, token, args.model, order, f"{arm}-{order}")
                )
        atomic_write(policy, b'{"candidate_basis_points":0}')
    summaries = {}
    for arm in arms:
        paths = [arm]
        if arm == "candidate" and args.candidate_planner_baseline:
            paths.append("planner")
        exchanges = []
        for name in paths:
            session = load_session(root / f"{name}.jsonl")
            counters = session.close["counters"]
            if any(
                counters[key]
                for key in (
                    "record_errors",
                    "observations_dropped",
                    "observations_after_close",
                )
            ):
                raise RuntimeError("capture has gaps; inspect private evidence")
            exchanges.extend(session.exchanges)
        expected = {r["workflow"] for r in trials[arm]}
        if expected != {x["correlation"]["workflow_id"] for x in exchanges}:
            raise RuntimeError("capture workflow IDs differ from routed attempts")
        success = sum(r["success"] for r in trials[arm])
        usage = [x["telemetry"]["usage"] for x in exchanges]

        def total(key):
            values = [u.get(key) for u in usage]
            return sum(values) if all(isinstance(v, int) for v in values) else None

        summaries[arm] = {
            "attempts": len(trials[arm]),
            "successes": success,
            "model_requests": len(exchanges),
            "lookup_calls": sum(r["tool_calls"] for r in trials[arm]),
            "prompt_tokens": total("prompt_tokens"),
            "completion_tokens": total("completion_tokens"),
            "agent_wall_seconds": round(
                sum(r["elapsed_seconds"] for r in trials[arm]), 3
            ),
        }
    pairs = zip(
        [r["success"] for r in trials["baseline"]],
        [r["success"] for r in trials["candidate"]],
    )
    report = {
        "mode": "local_model" if args.upstreams else "scripted_fixture",
        "model": args.model,
        "candidate_uses_baseline_for_planning": args.candidate_planner_baseline,
        "agent": "smolagents.ToolCallingAgent 1.26.0",
        "arms": summaries,
        "paired_quality": paired_score_exact_statistics(
            outcome_counts(pairs), margin=0.05
        ),
        "scope": "Exploratory synthetic order lookup. No automatic promotion or savings claim.",
    }
    atomic_write(root / "attempts.json", json.dumps(trials, indent=2).encode())
    atomic_write(root / "summary.json", json.dumps(report, indent=2).encode())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--upstreams",
        nargs=2,
        metavar=("BASELINE", "CANDIDATE"),
        help="loopback server roots",
    )
    parser.add_argument("--model", default="fixture")
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument(
        "--candidate-planner-baseline",
        action="store_true",
        help="use the baseline model for the first candidate turn",
    )
    parser.add_argument(
        "--capture-session",
        type=Path,
        help="sample explicitly correlated tasks from a closed session",
    )
    parser.add_argument(
        "--sample-bps",
        type=int,
        default=500,
        help="fraction of captured workflows in basis points",
    )
    args = parser.parse_args()
    if not 1 <= args.sample_bps <= 10000:
        parser.error("--sample-bps must be between 1 and 10000")
    if not 1 <= args.pairs <= 100:
        parser.error("--pairs must be between 1 and 100")
    if args.upstreams and any(
        urlsplit(url).hostname not in {"127.0.0.1", "::1"} for url in args.upstreams
    ):
        parser.error("this reference runner accepts only loopback upstreams")
    try:
        run(args)
    except EmptyCohort as exc:
        parser.exit(3, str(exc) + "\n")
