# Your inference got faster. Did your agent still finish the job?

**Stop shipping faster, broken agents.** RunEconomy is a local-first CLI and
MCP server. It audits real agent traffic for inference waste, then runs paired,
quality-gated comparisons before you switch quantization, prompts, serving
engines or providers.

<!-- INSTALL -->

<section class="verdict-preview" aria-labelledby="proof-verdicts">
  <p class="eyebrow">Recorded verdicts on real GPUs</p>
  <h2 id="proof-verdicts">Three decisions settled by task success and cost per successful workflow</h2>
  <div class="verdict-grid verdict-grid-three">
    <article class="verdict-card verdict-card-verified">
      <p class="proof-label">Proof 3 · BF16 to online FP8</p>
      <p class="verdict-value verdict-verified">verified</p>
      <p>16 concurrent agents per variant on an NVIDIA L40S. Mean workflow latency fell 499 ms (27%) and cost per 1,000 successful workflows fell 26%. All 200 tasks succeeded in both arms.</p>
      <p class="verdict-outcome">Supports the speedup for this workload.</p>
      <a href="/proofs/#proof-3">Read Proof 3</a>
    </article>
    <article class="verdict-card verdict-card-regression">
      <p class="proof-label">Proof 4 · Search tool removed</p>
      <p class="verdict-value verdict-regression">regression</p>
      <p>Median latency halved and input tokens fell 56%, so a request benchmark favors the change. Task success fell from 100% to 54%, below the 80% floor.</p>
      <p class="verdict-outcome">Blocks the change.</p>
      <a href="/proofs/#proof-4">Read Proof 4</a>
    </article>
    <article class="verdict-card verdict-card-regression">
      <p class="proof-label">Study 3 · Hosted to self-hosted</p>
      <p class="verdict-value verdict-regression">regression</p>
      <p>Self-hosted Qwen on one Modal A10G was 1.75 s faster on shared successes. It failed 5 of 80 tasks and cost about three times as much per 1,000 successful workflows ($0.748 against $0.251).</p>
      <p class="verdict-outcome">Keep the hosted configuration for this workload.</p>
      <a href="/study-3/">Read Study 3</a>
    </article>
  </div>
  <p class="report-link"><a href="/demo/">Open the real reports</a> · <a href="/scoreboard/">See every decision card</a></p>
</section>

Each experiment returns one of four verdicts: `verified`, `regression`,
`inconclusive` or `invalid`. A speedup counts only when the declared identity,
completion, task-quality and performance gates all hold. Cost is measured per
successful workflow, with failed and timed-out attempts included.

## Why we publish our own invalid results

A verifier that only ever reports wins is not checking anything. In two frozen
runs the candidate measured faster, and RunEconomy still refused to verify it.

<div class="verdict-grid">
  <article class="verdict-card verdict-card-invalid">
    <p class="proof-label">Proof 1 · Prompt layout</p>
    <p class="verdict-value verdict-invalid">invalid</p>
    <p>The candidate measured 62 ms faster on 36 both-successful pairs, but the baseline success lower bound was 79.61% against an 80% floor. Paired non-inferiority also failed.</p>
    <a href="/proof/">Read Proof 1</a>
  </article>
  <article class="verdict-card verdict-card-invalid">
    <p class="proof-label">Proof 2 near-miss · FP8</p>
    <p class="verdict-value verdict-invalid">invalid</p>
    <p>Every quality and latency gate passed and FP8 measured 391 ms faster. One shared application failure broke the zero-tolerance completion gate we froze in advance.</p>
    <a href="/articles/proof-2-fp8-near-miss/">Read Proof 2</a>
  </article>
</div>

## The two decisions

1. **Change self-hosted serving.** Compare BF16 with FP8, AWQ or NVFP4, upgrade
   an engine, or enable speculative decoding.
2. **Move from a hosted API to self-hosted open weights.** Compare the complete
   agent workflow, including the evaluator, rather than request latency alone.

## Integration paths

**Local proxy audit.** Point your OpenAI-compatible client at the loopback URL
printed by `runeconomy proxy --audit`, run one workflow and press Ctrl-C. The
audit names prefix-cache breaks, repeated tool output, unused tool definitions
and serialized steps. [Capture guide](/proxy/).

**Static replay.** Compare baseline and candidate requests using captured
traffic or imported traces. The read-only `doctor` probe and static replay
support vLLM, SGLang and OpenAI-compatible endpoints. Hosted model identity
is provider-declared.

**Agent-process experiments.** Run both complete agent commands against the
same tasks when a tool change, retry or model migration can alter later calls.

**Coding agents and CI.** `runeconomy mcp` gives Claude Code or Codex typed
tools that stop for your approval before any paid run, and the GitHub Action
posts the verdict on pull requests. [Connect a coding agent](/agents/).

## Where RunEconomy fits

These categories answer adjacent questions. They are not designed for the same
frozen, paired decision RunEconomy makes.

| Category | Examples | Designed to answer | Not designed for |
| --- | --- | --- | --- |
| Throughput benchmarkers | `vllm bench serve`, GuideLLM, AIPerf | How the serving system performs at the request and load level | Whether a serving change preserves success for a specific multi-step agent workflow |
| Eval platforms | Braintrust, Promptfoo, Inspect AI | Whether model or application outputs pass evaluators | A paired serving experiment with frozen backend identity, completion and performance gates |
| Observability tools | Langfuse, Phoenix, LangSmith, Prefixwise | What happened in production traces and where time or tokens went | A preregistered baseline-versus-candidate verdict |

RunEconomy imports or complements evidence from these layers. It does not
replace load testing, evaluators or observability.

<aside class="scope-box" aria-labelledby="scope-heading">
  <p class="eyebrow" id="scope-heading">Current scope</p>
  <p>Local-first and operator-run. Prompts, traces and results stay on your machine, and RunEconomy sends no telemetry. There is no hosted dashboard or managed collector. The published proofs use synthetic multi-step workloads on pinned models and GPUs. <a href="/alpha/">Read the full scope and limitations</a>.</p>
</aside>
