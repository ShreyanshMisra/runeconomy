# Agents

Connect Claude Code, Codex or Cursor to RunEconomy in one command. The agent
gets the same evidence, privacy, approval and verdict contract documented in
this repository.

## Connect your coding agent

**Option A: MCP server.** Typed tools, no JSON editing, and paid runs wait for
your approval through a single-use token.

```bash
claude mcp add runeconomy -- runeconomy mcp
```

Other clients that launch stdio servers use the command `runeconomy` with the
argument `mcp`. See the [MCP guide](mcp.md) for `--root` and doctor endpoints.

**Option B: portable agent skill** for Claude Code, Codex and Cursor:

```bash
npx skills add ShreyanshMisra/runeconomy --skill runeconomy --all
```

Then paste this prompt into your agent:

```text
Use the RunEconomy skill, read-only first. Inspect my agent's entry point, check serving compatibility with runeconomy doctor, and propose the smallest paired experiment that tests latency and cost without hurting task success. Stop and show me the plan and cost before any paid or held-out run.
```

The canonical skill source is the complete
[`skills/runeconomy`](../skills/runeconomy/) directory.

## Installing the skill

The Agent Skills installer places the portable skill for each selected agent.
Review the paths it prints. For Codex and Claude Code, confirm that each
installed `SKILL.md` resolves to the same canonical skill directory and includes
the `references/` files.

If an agent does not rediscover skills during the current session, tell it to
read the newly installed `SKILL.md` completely before continuing. Cursor skill
discovery can vary by version, so use the installer's reported result rather
than assuming a universal path.

If `npx` reports an engine or `node:util` error, the Agent Skills CLI needs a
newer Node.js (22.20 or later). Update Node and run the same command again, or
use the MCP server, which needs only the Python package.

## Detailed bootstrap prompt

Use this longer prompt when you want the agent to integrate RunEconomy into the
repository's agent entry point as well:

```text
Install the official RunEconomy skill for this project by running:
npx skills add ShreyanshMisra/runeconomy --skill runeconomy --all

Review the installed files, read the RunEconomy SKILL.md completely, and follow it for this task. Begin read-only. Inspect the repository and available inference evidence, identify what is missing for a valid experiment, and propose the exact import, initialization, validation, run, and report commands. Do not start paid compute, reset caches, expose private traces, or modify production infrastructure without my explicit approval.

Locate the repository's real agent entry point and existing tracing. Explain the smallest integration before editing. Use `from runeconomy.agent import Attempt` in a runner-only wrapper or guard it with RUNECONOMY_STATUS_PATH in the shared entry point. Preserve normal application execution, exit behavior, and existing tracing. Map only failure classes the repository can establish truthfully, and run a free compatibility trial with a local stub covering both entry-point paths before any benchmark. Initialize the agent-process workspace, run `experiment validate`, then run the read-only `experiment plan` check. Stop before paid compute, backend changes, held-out execution, publication, or deployment, and report exactly what still requires my approval.
```

## Version contract

Use documentation from the release or tag that matches `runeconomy --version`.
The skill asks the agent to confirm the release for an unpinned installation
and to ask before changing an installed version. The site generates its
versioned and latest skill copies from this repository source. Their SHA-256 checksum is shown
on this page after the site build.

## What the skill teaches

- begin read-only and diagnose vLLM safely
- choose the unified evidence importer and respect capability grades
- create and validate an experiment workspace
- integrate a real agent with the minimal supported `Attempt` helper
- assess design readiness with the read-only `experiment plan` command
- choose static request or agent-process mode
- preserve variant-local state and explicit workflow dependencies
- read task-quality gates before mechanism metrics
- distinguish verified, regression, inconclusive, and invalid
- record stable error codes and create a local support bundle when needed
- protect prompts, traces, answers, credentials, and raw artifacts
- stop before paid, destructive, production, or publication actions

The skill requires an agent to inspect a support bundle before sharing it. It
also states that bundle creation never authorizes upload or public disclosure.

## One-paste integration flow

1. Paste the detailed bootstrap prompt above into Codex or Claude Code.
2. The coding agent installs and reads the complete skill and focused references.
3. It begins read-only, finds the real agent entry point and preserves existing tracing.
4. It proposes and adds the runner-only `Attempt.from_environment()` integration and tests normal invocation separately.
5. It initializes an `agent-process` workspace and runs `experiment validate`.
6. It runs `experiment plan` without executing the agent or contacting a backend.
7. It explains whether the design is blocked, needs input, is ready for calibration, or is ready to freeze.
8. It stops before any paid or held-out execution and requests the required approval.

The coding agent cannot infer truthful success labels, failure classes,
dependencies, or held-out status without repository evidence. Unknowns must
remain explicit.

The repository copy is the source of truth. Replace the installed directory
from a tagged release rather than maintaining hand-edited copies.
