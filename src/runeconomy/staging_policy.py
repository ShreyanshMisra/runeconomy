"""Operator-owned, expiring canary policies for the loopback staging gateway."""

import argparse
from collections.abc import Mapping
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import secrets
import time

from .freeze import verify_freeze
from .private_files import atomic_write


def frozen_decision(result: Path, workspace: Path, expected: str):
    data = result.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected:
        raise ValueError("reviewed result digest differs from the file")
    payload = json.loads(data)
    record = payload.get("preregistration") or {}
    frozen = verify_freeze(workspace)
    if (
        frozen.get("status") != "intact"
        or record.get("status") != "intact"
        or record.get("record_sha256") != frozen["record_sha256"]
        or frozen.get("design_completeness") != "complete"
    ):
        raise ValueError(
            "this result must reference the intact, complete frozen workspace"
        )
    return digest, frozen["record_sha256"], payload["decision"]


def read_decision(result: Path, workspace: Path, expected: str) -> tuple[str, str]:
    digest, freeze, decision = frozen_decision(result, workspace, expected)
    required = [
        c
        for c in decision.get("checks", [])
        if isinstance(c, Mapping) and c.get("required", True)
    ]
    if (
        decision.get("status") != "verified"
        or not required
        or any(c.get("passed") is not True for c in required)
    ):
        raise ValueError(
            "promotion requires a verified decision with all required gates passed"
        )
    return digest, freeze


def change(
    directory: Path,
    tenant: str,
    bps: int,
    seconds: int,
    reason: str,
    evidence=None,
    expected_epoch=None,
) -> dict:
    if not tenant or not reason.strip():
        raise ValueError("supply a tenant and operator reason")
    if bps and (not evidence or not 1 <= bps <= 500 or not 1 <= seconds <= 3600):
        raise ValueError(
            "a canary requires verified evidence, at most 5% traffic and a lifetime up to one hour"
        )
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    policy_path = directory / "policy.json"
    records = directory / "history"
    records.mkdir(mode=0o700, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = json.loads(policy_path.read_text()) if policy_path.exists() else {}
        if old and old.get("tenant") != tenant:
            raise ValueError("this policy directory belongs to another tenant")
        if expected_epoch is not None and old.get("epoch") != expected_epoch:
            raise ValueError("stale observation for another rollout epoch")
        epoch = secrets.token_hex(16)
        policy = {
            "tenant": tenant,
            "epoch": epoch,
            "candidate_basis_points": bps,
            "expires_unix": int(time.time()) + seconds if bps else 0,
        }
        record = {
            "policy": policy,
            "previous_epoch": old.get("epoch"),
            "reason": reason,
            "issued_utc": datetime.now(timezone.utc).isoformat(),
            "evidence": evidence,
        }
        atomic_write(records / (epoch + ".json"), json.dumps(record, indent=2).encode())
        atomic_write(policy_path, json.dumps(policy).encode())
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--tenant", required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    canary = sub.add_parser("canary")
    canary.add_argument("--workspace", required=True, type=Path)
    canary.add_argument("--result", required=True, type=Path)
    canary.add_argument("--reviewed-sha256", required=True)
    canary.add_argument("--basis-points", type=int, required=True)
    canary.add_argument("--seconds", type=int, required=True)
    canary.add_argument("--reason", required=True)
    sub.add_parser("rollback").add_argument("--reason", required=True)
    observe = sub.add_parser(
        "observe",
        help="return a specific canary to baseline on a frozen regression or invalid run",
    )
    observe.add_argument("--epoch", required=True)
    observe.add_argument("--workspace", required=True, type=Path)
    observe.add_argument("--result", required=True, type=Path)
    observe.add_argument("--reviewed-sha256", required=True)
    sub.add_parser("status")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        if args.action == "status":
            data = json.loads((args.directory / "policy.json").read_text())
            if data["tenant"] != args.tenant:
                raise ValueError("policy tenant mismatch")
            record = json.loads(
                (args.directory / "history" / (data["epoch"] + ".json")).read_text()
            )
            record["effective_basis_points"] = (
                data["candidate_basis_points"]
                if data["expires_unix"] > time.time()
                else 0
            )
        elif args.action == "observe":
            digest, freeze, decision = frozen_decision(
                args.result, args.workspace, args.reviewed_sha256
            )
            verdict = decision["status"]
            if verdict not in {"verified", "inconclusive", "regression", "invalid"}:
                raise ValueError("unknown verdict")
            if verdict in {"regression", "invalid"}:
                record = change(
                    args.directory,
                    args.tenant,
                    0,
                    0,
                    "quality observation: " + verdict,
                    {"result_sha256": digest, "freeze_sha256": freeze},
                    expected_epoch=args.epoch,
                )
            else:
                record = {"action": "no exposure change", "verdict": verdict}
        elif args.action == "canary":
            if not 1 <= args.basis_points <= 500:
                raise ValueError("choose 1 to 500 basis points")
            result, freeze = read_decision(
                args.result, args.workspace, args.reviewed_sha256
            )
            record = change(
                args.directory,
                args.tenant,
                args.basis_points,
                args.seconds,
                args.reason,
                {"result_sha256": result, "freeze_sha256": freeze},
            )
        else:
            record = change(args.directory, args.tenant, 0, 0, args.reason)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Policy operation failed: {error}\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
