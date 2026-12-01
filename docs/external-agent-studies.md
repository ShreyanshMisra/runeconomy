# External agent study protocols

These are proposed designs. Agent revisions, dataset splits, serving configurations, prices, and acceptance margins must be recorded before held-out execution.

| Study | Workloads and intervention | Primary observations |
| --- | --- | --- |
| Serving precision and coding-agent completion | Run a pinned SWE-agent release on repository repair tasks. Compare BF16 and FP8 on the same model revision, engine, hardware, sampling settings and concurrency. Restore the repository snapshot before each attempt. Score each patch against the task's tests. | Task success, latency on shared successes, cost across all attempts per successful repair, and the first differing tool call where observable. |
| Step-level model substitution | Run a tool-use agent and a retrieval agent from independently maintained projects. Select one extraction or synthesis step per agent during calibration. Substitute a cheaper model only at that step. Freeze the tool fixtures, corpus, expected answers, and evaluator. | Per-agent task success, retries, invalid tool arguments, unsupported answers, end-to-end latency and cost per success. Report each workload separately. |

For each study, run a request-level benchmark on the same configurations and report its throughput and latency alongside the complete agent runs. Collect fresh trajectories on both arms so that a changed tool decision can affect the rest of the workflow. Record missing correlation or missing usage as an evidence gap.

Use disjoint calibration and held-out tasks. Estimate sample size from calibration, set a spend ceiling, and freeze the task split, agent and evaluator revisions, serving identities, acceptance margins and load schedule. Sum spending across all attempts, including failures and timeouts, and divide by the number of successful workflows. Publish the decision artifact, reproduction command, public task identifiers, and limitations for each workload regardless of verdict.
