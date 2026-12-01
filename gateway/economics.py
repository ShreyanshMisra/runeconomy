"""Price a reference run under an explicit dedicated-replica reservation scenario."""

import argparse
import json
import math
from pathlib import Path


def project(summary, deployment, rates, extra):
    window = deployment["shared_host_seconds"]
    if not math.isfinite(window) or window < 0:
        raise ValueError("invalid measured reservation window")
    output = {}
    for arm in ("baseline", "candidate"):
        if any(
            not math.isfinite(number) or number < 0
            for number in (rates[arm], extra[arm])
        ):
            raise ValueError(
                "rates and additional costs must be finite and nonnegative"
            )
        successes = summary["arms"][arm]["successes"]
        total = rates[arm] * window / 3600 + extra[arm]
        output[arm] = {
            "assumed_replica_usd_per_hour": rates[arm],
            "additional_usd": extra[arm],
            "reserved_seconds": window,
            "scenario_total_usd": total,
            "successful_workflows": successes,
            "scenario_usd_per_success": total / successes if successes else None,
        }
    return {
        "basis": "Two dedicated replicas, each reserved for the whole measured pair window. Scenario only.",
        "arms": output,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    for arm in ("baseline", "candidate"):
        parser.add_argument(f"--{arm}-hourly", type=float, required=True)
        parser.add_argument(
            f"--{arm}-extra",
            type=float,
            default=0,
            help="attributed storage, network or other charges",
        )
    args = parser.parse_args()
    summary = json.loads((args.run_directory / "comparison/summary.json").read_text())
    deployment = json.loads((args.run_directory / "deployment.json").read_text())
    arms = ("baseline", "candidate")
    print(
        json.dumps(
            project(
                summary,
                deployment,
                {a: getattr(args, a + "_hourly") for a in arms},
                {a: getattr(args, a + "_extra") for a in arms},
            ),
            indent=2,
        )
    )
