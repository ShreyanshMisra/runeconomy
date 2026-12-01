"""Verification cards: one public, aggregate-only summary per decision record.

A card restates what a frozen decision record already says: the intervention,
the environment, the verdict, the decisive gate and the headline effects. It
never adds a number the record does not contain. Descriptive studies get cards
marked ``descriptive`` and never carry a verdict.
"""

from __future__ import annotations

import hashlib
import html
import re
import shutil
import subprocess
import textwrap
import json
from pathlib import Path
from typing import Any, Mapping

CARD_SCHEMA_VERSION = "0.1"
PROOF_RESULT_TYPES = frozenset({"runeconomy.phase7_proof_decision"})
STUDY_RESULT_TYPES = frozenset({"runeconomy.phase7_study", "runeconomy.hosted_migration_study"})
# Plain-language intervention labels for study rows, as described on each study page.
STUDY_INTERVENTIONS = {"study-3": "Hosted DeepSeek to self-hosted Qwen on one Modal A10G (model and serving stack changed together)"}


def _sha256(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _gate(record: Mapping[str, Any], name: str) -> Mapping[str, Any] | None:
    for gate in record.get("gates", []):
        if isinstance(gate, Mapping) and gate.get("name") == name:
            return gate
    return None


def _environment(record: Mapping[str, Any]) -> dict[str, Any]:
    env = record.get("environment") or {}
    servers = env.get("servers") or {}
    gpu = env.get("gpu")
    inventory = env.get("gpu_inventory") or []
    gpu_name = inventory[0].get("name") if inventory and isinstance(inventory[0], Mapping) else gpu
    return {
        "engine": "vllm" if env.get("vllm_version") else None,
        "engine_version": env.get("vllm_version"),
        "gpu": gpu_name,
        "served_models": sorted(
            str(server.get("served_model")) for server in servers.values() if isinstance(server, Mapping) and server.get("served_model")
        ),
        "quantization": {
            name: server.get("quantization") for name, server in sorted(servers.items()) if isinstance(server, Mapping)
        },
    }


def _latency(arm: Mapping[str, Any]) -> dict[str, Any]:
    latency = arm.get("successful_workflow_latency_ms") or {}
    return {key: latency.get(key) for key in ("mean", "p50", "p95")}


def proof_card(record: Mapping[str, Any], record_path: str, record_sha256: str) -> dict[str, Any]:
    decision = record["decision"]
    arms = record["arms"]
    paired = record.get("paired") or {}
    execution_load = (record.get("execution") or {}).get("load")
    load = (execution_load or {}).get("load") or {}
    cost_gate = _gate(record, "usd_per_1k_successful_workflows_superiority")
    p95_gate = _gate(record, "p95_workflow_latency_ms_superiority")
    latency = paired.get("successful_pair_latency_difference_ms") or {}
    return {
        "schema_version": CARD_SCHEMA_VERSION,
        "id": f"proof-{record['proof']}",
        "kind": "proof",
        "title": f"Proof {record['proof']}",
        "intervention": record.get("intervention"),
        "hypothesis": record.get("hypothesis"),
        "preregistered": True,
        "verdict": decision["status"],
        "decisive_gate": decision.get("decisive_gate"),
        "reason": decision.get("decisive_explanation") or decision.get("reason"),
        "environment": _environment(record),
        "workload": {
            "pairs": paired.get("pairs"),
            "concurrency": load.get("concurrency") if execution_load else 1,
            "arrival_pattern": execution_load.get("arrival_pattern") if execution_load else "sequential",
        },
        "task_success": {name: arms[name].get("task_success_rate") for name in ("baseline", "candidate")},
        "successful_workflow_latency_ms": {name: _latency(arms[name]) for name in ("baseline", "candidate")},
        "paired_latency_difference_ms": {"mean": latency.get("mean"), "pairs": latency.get("n")},
        "p95_gate": None if p95_gate is None else {"passed": p95_gate.get("passed"), "required": p95_gate.get("required")},
        "usd_per_1k_successful_workflows": None
        if cost_gate is None
        else {
            "baseline": cost_gate["observed"].get("baseline"),
            "candidate": cost_gate["observed"].get("candidate"),
            "passed": cost_gate.get("passed"),
        },
        "claim_boundary": list(record.get("claim_boundary") or []),
        "record": {"path": record_path, "sha256": record_sha256},
    }


def study_card(record: Mapping[str, Any], record_path: str, record_sha256: str) -> dict[str, Any]:
    card: dict[str, Any] = {
        "schema_version": CARD_SCHEMA_VERSION,
        "id": f"study-{record['study']}",
        "kind": "study",
        "title": record.get("title"),
        "preregistered": False,
        "verdict": "descriptive",
        "evidence_grade": record.get("evidence_grade"),
        "record": {"path": record_path, "sha256": record_sha256},
    }
    if record.get("result_type") == "runeconomy.hosted_migration_study":
        arms = record.get("arms") or {}
        return {**card, "preregistered": True, "verdict": record["decision"]["status"],
                "decisive_gate": record["decision"]["decisive_gate"], "economics": record["economics"],
                "pricing": record["pricing"], "provider_window_utc": record["provider_window_utc"],
                "successful_workflows": {
                    name: {"successes": arm.get("task_success_count"), "attempts": arm.get("attempt_count")}
                    for name, arm in arms.items()
                },
                "mean_successful_latency_ms": {
                    name: (arm.get("successful_latency_ms") or {}).get("mean") for name, arm in arms.items()
                }}
    if "levels" in record:
        card["levels"] = [
            {
                "concurrency": level.get("concurrency"),
                "baseline_p95_ms": (level["arms"]["baseline"].get("successful_workflow_latency_ms") or {}).get("p95"),
                "candidate_p95_ms": (level["arms"]["candidate"].get("successful_workflow_latency_ms") or {}).get("p95"),
                "paired_mean_difference_ms": (level.get("paired_successful_latency_difference_ms") or {}).get("mean"),
                "relative": (level.get("paired_successful_latency_difference_ms") or {}).get("relative_to_baseline"),
            }
            for level in record["levels"]
        ]
    if "arms" in record:
        card["design"] = record.get("design")
        card["arms"] = {
            name: {
                "mean_cached_tokens": arm.get("mean_cached_tokens"),
                "mean_input_tokens": arm.get("mean_input_tokens"),
                "server_ttft_p50_ms": (arm.get("server_ttft_ms") or {}).get("p50"),
                "task_success_rate": arm.get("task_success_rate"),
            }
            for name, arm in record["arms"].items()
        }
    return card


def build_cards(paths: list[Path], root: Path) -> list[dict[str, Any]]:
    cards = []
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        relative = path.resolve().relative_to(root.resolve()).as_posix()
        digest = _sha256(path)
        result_type = record.get("result_type")
        if result_type in PROOF_RESULT_TYPES:
            cards.append(proof_card(record, relative, digest))
        elif result_type in STUDY_RESULT_TYPES:
            cards.append(study_card(record, relative, digest))
        else:
            raise ValueError(f"{relative}: unsupported result_type {result_type!r}")
    order = {"proof": 0, "study": 1}
    return sorted(cards, key=lambda card: (order[card["kind"]], card["id"]))


def _fmt(value: Any, suffix: str = "", digits: int = 0) -> str:
    if value is None:
        return "unknown"
    if isinstance(value, float):
        return f"{value:,.{digits}f}{suffix}"
    return f"{value}{suffix}"


def _prose(text: str) -> str:
    """Render record text in the site's prose style without changing its meaning."""

    return str(text).replace("; ", ", ")


def render_card_svg(card: Mapping[str, Any]) -> str:
    """Render an aggregate-only card using the same values as the scoreboard."""
    rows = [(76, 30, "RunEconomy     /     " + card["title"]),
            (172, 66, card["verdict"].title())]
    title = card.get("intervention") or card.get("title") or ""
    for index, line in enumerate(textwrap.wrap(title, width=56)[:3]):
        rows.append((247 + index * 45, 34, line))
    if card.get("aggregate_rows"):
        for index, line in enumerate(card["aggregate_rows"][:2]):
            rows.append((443 + 54 * index, 29, line))
    elif card.get("task_success"):
        success = card["task_success"]
        rows.append((443, 29, f"Task success      {success['baseline']:.1%}  →  {success['candidate']:.1%}"))
        latency = card["successful_workflow_latency_ms"]
        rows.append((497, 29, f"Successful workflow p95      {latency['baseline']['p95']:,.0f}  →  {latency['candidate']['p95']:,.0f} ms"))
    elif card.get("economics"):
        arms = card["economics"]
        for index, arm in enumerate(("baseline", "candidate")):
            value = arms[arm]["usd_per_1k_successful_workflows"]
            label = "unknown" if value is None else f"${value:.3f}"
            rows.append((443 + 54 * index, 29, f"{arm.title()} per 1,000 successes      {label}"))
    rows.append((602, 23, card.get("footer", "runeconomy.com/scoreboard/")))
    metadata = html.escape(json.dumps(card.get("pricing") or {}, sort_keys=True))
    body = "".join(f'<text x="64" y="{y}" font-size="{size}">{html.escape(text)}</text>' for y, size, text in rows)
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="660" viewBox="0 0 1200 660" role="img">'
            f'<title>{html.escape(card["title"])}</title><metadata>{metadata}</metadata><rect width="1200" height="660" fill="#132225"/>'
            '<path d="M64 105h1072M64 555h1072" stroke="#55716e"/>'
            f'<g fill="#eef5ed" font-family="Helvetica, sans-serif">{body}</g></svg>')


def write_result_card(path: Path, result: Mapping[str, Any]) -> None:
    """Export a local decision using aggregate fields safe to share."""
    from .experiments import ExperimentValidationError
    suffix = path.suffix.lower()
    if suffix not in (".svg", ".png"):
        raise ExperimentValidationError("decision cards require an .svg or .png output")
    decision = result["decision"]
    gate = decision.get("decisive_gate") or {}
    economics = result.get("economics") or {}
    lines = []
    for arm, amount in economics.items():
        unit_cost = amount.get("usd_per_1k_successful_workflows")
        cost = "unknown" if unit_cost is None else f"${unit_cost:.3f} per 1,000 successes"
        lines.append(f"{arm.title()}    {amount['successful_workflows']}/{amount['attempts']} successful    ·    {cost}")
    price_record = (result.get("design") or {}).get("cost_model") or (result.get("provenance") or {}).get("cost_model") or {}
    price_digests = {arm: price.get("sha256") for arm, price in (price_record.get("arms") or {"shared": price_record}).items()
                     if price.get("sha256")}
    svg = render_card_svg({"title": "Experiment decision", "verdict": decision["status"],
                           "intervention": str(gate.get("name") or "Recorded acceptance checks").replace("_", " "),
                           "footer": "RunEconomy · experiment report", "aggregate_rows": lines, "pricing": price_digests})
    data = svg.encode("utf-8")
    if suffix == ".png":
        converter = shutil.which("rsvg-convert")
        if converter is None:
            raise ExperimentValidationError("PNG export requires librsvg's rsvg-convert executable")
        data = subprocess.run([converter], input=data, stdout=subprocess.PIPE, check=True).stdout
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _percent(value: float) -> str:
    """A rate in the 0..1 range, shown to one decimal unless it is whole."""

    text = f"{value * 100:.1f}"
    return (text[:-2] if text.endswith(".0") else text) + "%"


def _cost_change(baseline: float, candidate: float) -> str:
    change = (candidate - baseline) / baseline * 100
    return f"${baseline:.3f} → ${candidate:.3f} ({'+' if change > 0 else '−'}{abs(change):.0f}%)"


def _display_reason(card: Mapping[str, Any]) -> str:
    """Round a recorded rate interval for display. The record keeps full precision."""

    reason = _prose(card["reason"])
    match = re.search(r"observed \[(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?)\], threshold (\d+(?:\.\d+)?)", reason)
    if match and "task_success" in str(card.get("decisive_gate")):
        low, high, floor = (float(value) for value in match.groups())
        reason = reason.replace(
            match.group(0),
            f"exact 95% interval {low * 100:.1f}% to {high * 100:.1f}%, below the {_percent(floor)} floor",
        )
    return reason


def render_markdown(cards: list[Mapping[str, Any]], repository: str) -> str:
    lines = [
        "# Verified decision cards",
        "",
        "Each card restates one frozen RunEconomy decision record. Proof cards",
        "were preregistered and executed once. Each study identifies its design.",
        "Every number links back to its record and digest. Displayed values are",
        "rounded. The linked JSON records keep full precision.",
        "Latency is measured on successful workflows only, so a regression card",
        "can show lower latency for the attempts that still succeeded.",
        "",
        "| Card | Intervention | Verdict | Task success (base → cand.) | Successful-workflow latency | $ per 1k successful workflows |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for card in cards:
        if card["kind"] != "proof":
            continue
        success = card["task_success"]
        latency = card["successful_workflow_latency_ms"]
        cost = card.get("usd_per_1k_successful_workflows")
        cost_text = "not gated (blocked)" if cost is None else _cost_change(cost["baseline"], cost["candidate"])
        lines.append(
            f"| [{card['title']}]({repository}/blob/main/{card['record']['path']}) | {card['intervention']} | "
            f"**{card['verdict']}** | {_percent(success['baseline'])} → {_percent(success['candidate'])} | "
            f"p95 {_fmt(latency['baseline']['p95'])} → {_fmt(latency['candidate']['p95'])} ms | {cost_text} |"
        )
    for card in cards:
        if not card.get("economics") or not card.get("successful_workflows"):
            continue
        counts = card["successful_workflows"]
        means = card["mean_successful_latency_ms"]
        unit = {arm: card["economics"][arm]["usd_per_1k_successful_workflows"] for arm in ("baseline", "candidate")}
        lines.append(
            f"| [{card['title'].split(' · ')[0]}](https://runeconomy.com/{card['id']}/) | "
            f"{STUDY_INTERVENTIONS.get(card['id'], card['title'].split(' · ')[-1])} | "
            f"**{card['verdict']}** | "
            f"{_percent(counts['baseline']['successes'] / counts['baseline']['attempts'])} → "
            f"{_percent(counts['candidate']['successes'] / counts['candidate']['attempts'])} | "
            f"mean {means['baseline'] / 1000:.2f} → {means['candidate'] / 1000:.2f} s | "
            f"{_cost_change(unit['baseline'], unit['candidate'])} |"
        )
    shown = [card for card in cards if card["kind"] == "proof" or card.get("economics")]
    lines += ["", '<div class="card-gallery">', ""]
    lines += [
        f"![{card['title'].split(' · ')[0]} decision card, verdict {card['verdict']}](../site/assets/cards/{card['id']}.png)"
        for card in shown
    ]
    lines += ["", "</div>"]
    for card in cards:
        if card["kind"] != "proof":
            continue
        env = card["environment"]
        lines += [
            "",
            f"## {card['title']}: {card['verdict']}",
            "",
            f"- **Intervention:** {card['intervention']}",
            f"- **Environment:** {env['engine']} {env['engine_version']} on {env['gpu']}"
            f"\n- **Workload:** {_fmt(card['workload']['pairs'])} pairs, {card['workload']['arrival_pattern']} at concurrency {_fmt(card['workload']['concurrency'])}",
            f"- **Decisive gate:** `{card['decisive_gate']}`. {_display_reason(card)}",
            f"- Share the card as [SVG](https://runeconomy.com/assets/cards/{card['id']}.svg) or [PNG](https://runeconomy.com/assets/cards/{card['id']}.png).",
            f"- **Record:** [`{card['record']['path']}`]({repository}/blob/main/{card['record']['path']}) `{card['record']['sha256']}`",
            "",
            "Claim boundary:",
            "",
            *[f"- {_prose(item)}" for item in card["claim_boundary"]],
        ]
    for card in cards:
        if card.get("economics"):
            arms = card["economics"]
            baseline, candidate = (arms[key]["usd_per_1k_successful_workflows"] for key in ("baseline", "candidate"))
            lines += ["", f"## {card['title']}", "",
                      f"**{card['verdict'].title()}.** Hosted cost ${baseline:.3f} per 1,000 successes and self-hosted cost ${candidate:.3f}.",
                      "", f"[Study design and results](https://runeconomy.com/{card['id']}/) · [Record]({repository}/blob/main/{card['record']['path']}) · [SVG](https://runeconomy.com/assets/cards/{card['id']}.svg) · [PNG](https://runeconomy.com/assets/cards/{card['id']}.png)"]
    studies = [card for card in cards if card["verdict"] == "descriptive"]
    if studies:
        lines += ["", "## Descriptive studies", ""]
        for card in studies:
            lines.append(
                f"- [{card['title']}]({repository}/blob/main/{card['record']['path']}): {_prose(card['evidence_grade'])}."
            )
    return "\n".join(lines) + "\n"
