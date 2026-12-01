---
name: runeconomy
description: Capture OpenAI-compatible agent traffic with runeconomy proxy, import workflow traces, and test a serving or agent change against task-quality and performance gates. Use for RunEconomy onboarding, vLLM or SGLang compatibility, hosted API comparisons, and controlled experiments.
---

# RunEconomy

RunEconomy tests whether an inference change improves successful-task
performance. Treat cache reuse, tokens, TTFT, and latency as observations until
the declared task-quality and performance gates support the claim.

## Start safely

1. Inspect the repository and deployment without changing them.
2. Run `runeconomy --version`. Read documentation from the matching release or
   tag. If the package is missing, install the requested or project-pinned
   version. If neither specifies a version, ask which release to install.
3. Never upgrade RunEconomy without asking first. Confirm downgrades as well.
4. Never print or commit credentials, prompts, model output, evaluator answers,
   raw traces, private endpoints, or unsanitized result artifacts.
5. Ask before paid compute, cache reset, development-mode endpoints,
   infrastructure changes, publication, or deployment.

`runeconomy doctor` is read-only. It does not generate text or reset caches:

```bash
runeconomy doctor --backend vllm --base-url "$VLLM_BASE_URL" --api-key-env VLLM_API_KEY --json > doctor.json
```

Use `--backend sglang` for an SGLang root or `--backend openai_compat` for a
provider API base URL. Follow the reported next action for capabilities
required by the selected experiment mode.

For a local plumbing check, use `runeconomy tutorial init` and `runeconomy tutorial serve`. For diagnostics, create a local `runeconomy support-bundle` and inspect the redacted archive before sharing.

## Evidence-first workflow

To capture new client traffic, follow the [proxy recording and import steps](references/evidence-imports.md)
and [capture privacy rules](references/privacy.md). For existing evidence:

```bash
runeconomy import SOURCE --output evidence.json
```

Read the capability assessment. Unknown fields must remain unknown. Then create
an experiment workspace:

```bash
runeconomy experiment init --from-evidence evidence.json --output experiment/
runeconomy experiment validate experiment/ --doctor-report doctor.json --json
```

If import produced an unresolved workspace, complete its source evidence or
replay context, re-import, and initialize a fresh directory. Keep missing
requests, dependencies, token boundaries, identity and evaluators explicit.

For a new real-agent experiment, initialize the agent-process mode directly:

```bash
runeconomy experiment init --mode agent-process \
  --baseline "python agent_v1.py" \
  --candidate "python agent_v2.py" \
  --dataset tasks.json \
  --evaluator evaluator.py \
  --output experiment/
```

Preserve the existing entry point and tracing. In the runner branch use `from runeconomy.agent import Attempt` and open `Attempt.from_environment()` as a context manager. Write the final output and flush real spans to `RUNECONOMY_TRACE_PATH` before calling `attempt.completed()`. The helper owns `RUNECONOMY_STATUS_PATH` and records unhandled application failures. See the [experiment contract](references/experiment-contract.md) for failure classification.

Use `runeconomy audit session.jsonl` for a captured session. Prepare the paired change with `runeconomy quick-compare session.jsonl --doctor-report doctor.json --output experiment/` and provide an evaluator suited to the task.

Change a workspace only through `experiment patch`, never by editing
`manifest.json`. Each patch is validated and recorded in `provenance.jsonl`:

```bash
runeconomy experiment patch experiment/ --set acceptance.min_task_success_rate=0.9 \
  --reason "match the declared quality floor" --json
```

For explicit DAG edges without OpenTelemetry, use `runeconomy.track_workflow`
and `runeconomy.step(..., depends_on=[...])` around the agent's real steps.

Before benchmarking, review the read-only doctor report and run local readiness
checks. For an agent-process integration, use a stubbed backend to test both
the ordinary CLI invocation and the runner branch with its output, trace and
terminal status. Validate the workspace and inspect design blockers and power:

```bash
runeconomy experiment validate experiment/ --json
runeconomy experiment plan experiment/ --json
```

Before held-out execution, freeze the reviewed design and lock the code that
will run. Add a `--lock` for each additional agent or runner file. Changes
after freezing require a new workspace. Obtain explicit approval for paid
compute, non-local GPU runs, held-out execution, backend or CI changes, and
publication or deployment.

```bash
runeconomy experiment freeze experiment/ --lock agent.py --json
```

Commands that return a result support `--json`. Read the object identified
by `output_schema` (`runeconomy schema` lists the contracts). Command errors
use `runeconomy.cli.error.v1` on stderr.

When connected via `runeconomy mcp`, use its typed tools. Call
`run_experiment` without a token and show the operator the planned attempts,
commands, cost estimate and freeze status. After explicit approval, repeat
the same arguments with the returned `approval_token`. The token is single-use,
expires after 15 minutes and belongs to this server process. A restart, changed
arguments or changed bound files (including manifest, dataset or evaluator)
require a fresh estimate and approval. Preserve this boundary even if shell
execution is available.

In MCP, `run_experiment` defaults to `require_frozen: true`. Pass
`require_frozen: false` only for an exploratory run. Agent commands need
`allow_exec_agents: true` and executable evaluators need
`allow_exec_evaluators: true`, each after the operator reviews them. Launch
the server with `runeconomy mcp --root DIR` to confine path arguments, and with
`--doctor-endpoint BASE_URL KEY_ENV` to enable `doctor`. Approval tokens also
bind agent scripts, `llm_judge` calibration files and freeze state.

Agents and executable evaluators run with an allowlisted environment.
Credentials such as `OPENAI_API_KEY` reach them only if named in
`RUNECONOMY_PASSTHROUGH_ENV` (comma-separated).

For an approved held-out run through the standalone CLI (agent-process
workspaces need `--allow-exec-agents`):

```bash
runeconomy experiment run experiment/ --output results/ --require-frozen --allow-exec-agents --json
runeconomy experiment report results/result.json --output report.html --json
```

Review executable agent commands and evaluators before running them. Keep every
failure and timeout in the result. Preserve variant-local state and explicit
`runeconomy.depends_on` relationships. Never infer a workflow dependency merely
from span nesting.

## Interpret the result

- `verified`: declared quality and performance requirements passed.
- `regression`: a declared quality or performance guardrail failed.
- `inconclusive`: evidence was valid but insufficient for the claim.
- `invalid`: evidence, identity, execution, or baseline quality could not
  support the comparison.

Only call a change an improvement when the verdict is `verified`. State which
pairs entered each latency or mechanism estimate. Missing metrics stay unknown,
not zero.

## Load detail only when needed

- [Evidence imports and capability levels](references/evidence-imports.md)
- [Experiment workspace and execution contract](references/experiment-contract.md)
- [Verdicts and claim language](references/verdicts.md)
- [Privacy and infrastructure safety](references/privacy.md)
- [Troubleshooting](references/troubleshooting.md)

## Completion report

Report the evidence source, privacy boundary, capability assessment, frozen
intervention and gates, attempt classifications, verdict and decisive gate,
conditional observations, remaining uncertainty, and next safe action.
