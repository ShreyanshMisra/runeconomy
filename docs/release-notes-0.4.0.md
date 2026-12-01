# RunEconomy 0.4.0 release notes (alpha)

RunEconomy `0.4.0` makes execution consent explicit, gives agents and
evaluators a restricted environment, and hardens the capture proxy, MCP server,
outbound HTTP and freeze. It also adds `runeconomy quick-verify`. Most changes
make an existing command refuse something it used to allow, so read the next
section before upgrading.

## Upgrading from 0.3.x

Existing manifests, workspaces, results and decision artifacts keep their
meaning. These behaviors changed.

- **Agent runs need `--allow-exec-agents`.** `experiment run` on an
  agent-process workspace, MCP `run_experiment` (`allow_exec_agents`) and the
  GitHub Action (`allow-exec-agents`, default false) refuse to start your
  agent commands without it. Review the commands first. `runeconomy compare`
  treats its explicit `--baseline` and `--candidate` as consent.
- **Executable evaluators need `--allow-exec-evaluators` in every mode,**
  including `compare`. Executable kinds are `python`, `command`, `pytest`,
  `promptfoo` with python assertions, `braintrust`, `inspect_ai` and
  `llm_judge`. The check is enforced inside `evaluate_output`.
- **Child processes get an allowlisted environment.** This covers agents,
  executable evaluators and `proxy --attempt`. Credentials such as
  `OPENAI_API_KEY` are not passed unless named in `RUNECONOMY_PASSTHROUGH_ENV`
  (comma-separated). For `runeconomy proxy --attempt -- <agent>` against a
  hosted upstream, set `RUNECONOMY_PASSTHROUGH_ENV=OPENAI_API_KEY`. The passed
  variables are listed in [privacy](privacy.md).
- **MCP:** `runeconomy mcp --root DIR` confines tool path arguments (default:
  the current directory). The `doctor` tool requires
  `--doctor-endpoint BASE_URL KEY_ENV` (repeatable, `-` for anonymous).
  `tools/call` before the initialize handshake is refused. `run_experiment`
  defaults to `require_frozen=true`, so pass `require_frozen: false` for an
  exploratory run. Approval tokens now also bind agent scripts, `llm_judge`
  calibration files and freeze state.
- **Capture proxy:** it accepts only a `Host` of its own loopback address and
  no `Origin` header (403 `runeconomy_proxy_origin` otherwise). Reaching it
  through Docker host names or other bind addresses is refused. Paths with `..`
  or encoded traversal get 400. Only inference routes are forwarded unless you
  pass `--allow-all-routes`. See [the capture guide](proxy.md).
- **Outbound HTTP** (model servers, doctor, vLLM, metrics, LLM judges, GitHub
  API) uses http or https only and refuses link-local and cloud-metadata
  addresses. Loopback and private RFC 1918 addresses still work. A redirect
  that leaves the origin is refused when the request carries credentials.
- **Promptfoo python assertions:** `{{var}}` is no longer substituted into
  assertion code. Read variables through `context["vars"]`. `file://` paths
  resolve relative to the evaluator spec or manifest directory and cannot
  escape it.
- **pytest evaluator:** `workdir` must stay in the attempt directory. Node IDs
  cannot start with `-` or `@`. `args` is limited to `-q`, `-x`, `-v`, `-vv`,
  `-k EXPR`, `--maxfail N` and test paths.
- **Freeze** refuses dataset, evaluator and workspace file references outside
  the workspace and its project root unless you name them with `--lock`.
  Locked external files appear in `external_paths` and as `security_warnings`.
- **`experiment validate --json`:** `freeze.status` can now be `invalid`, with
  an `error_code`, for a corrupt or unsupported preregistration record. It was
  previously reported as `drifted`.

## Quick verification

```bash
runeconomy quick-verify --baseline "python agent_v1.py" \
  --candidate "python agent_v2.py" --dataset tasks.json \
  --evaluator eval.json --output quick/ --allow-exec-evaluators
```

This runs a directional comparison and creates `quick/workspace` and
`quick/results`. It is not a frozen decision. For a claim, use the frozen
workflow.

## Capture proxy

- Responses over 16 MiB (or 65536 chunks) still stream to the client in full
  and are recorded as `record_error: "response_capture_truncated"`. The proxy
  reports a capture gap.
- Full payload capture remains the default and now prints a notice recommending
  `--payload-capture digest_only`.
- Only inference routes, `GET`/`HEAD` `/v1/models`, `/version`, `/metrics`,
  `/health`, and `POST` `/tokenize` and `/detokenize` are forwarded.

## Files and limits

`preregistration.json` and workspace and result artifacts are written
atomically with mode `0600`. Attempt directories use `0700`. Response bodies
are capped at 64 MiB, or 256 MiB for the vLLM client and OpenAI-compatible
streaming.

## GitHub Action

The new `allow-exec-agents` input defaults to false, and the Action verifies
that the installed CLI supports agent execution controls. The pull request
comment escapes Markdown and HTML from result fields and posts only to the
workflow's own `github.api_url`. With `runeconomy-version` empty, the Action
installs RunEconomy from its own source directory. See
[GitHub Action](github-action.md).

## Reports and scoreboard

- HTML reports from `experiment report` and `runeconomy demo` now open with a
  colored verdict banner above the measurements, linked to the gates that
  decided it.
- The scoreboard adds Study 3 to its summary table, rounds displayed intervals
  and costs while the JSON records keep full precision, and shows each
  decision card inline. Study 3 cards now carry success counts and mean
  successful-workflow latency.

## Also in this release

- A staging gateway preview. See [staging pilot](staging-pilot.md).
- [External agent studies](external-agent-studies.md).
- Internally, an explicit workspace lifecycle module gates the CLI, SDK and MCP,
  the proxy and recorder have explicit lifecycle states with write-once
  exchange outcomes, and HTTP code shares `runeconomy.safe_http`.

## Compatibility

Statistical and identity semantics are unchanged from 0.3.0. `paired_exact` remains the default
method, `completion_policy` applies only when a contract
declares it, and hosted providers keep the `provider_declared` identity grade.

## Installation

Python 3.11 or newer is required.

```bash
python -m pip install runeconomy==0.4.0
runeconomy tutorial init ./runeconomy-tutorial
runeconomy tutorial serve
```

The alpha is intended for local, operator-run experiments. Hosted dashboards,
managed collectors and unattended production execution are outside its scope.
[Getting started](getting-started.md) · [Alpha boundaries](alpha-release.md).
