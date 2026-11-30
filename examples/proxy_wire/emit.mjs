// Emit a synthetic v0.1 capture for conformance tests. Usage: node emit.mjs
import {createHash} from "node:crypto";
const session_id = "wire-example";
const write = (type, data) => console.log(JSON.stringify({record_type: "runeconomy.proxy." + type, session_id, ...data}));
const body = value => {
  const bytes = Buffer.from(JSON.stringify(value));
  return {headers: {}, body_bytes: bytes.length, body_sha256: "sha256:" + createHash("sha256").update(bytes).digest("hex"), body: value};
};
const model = "test-model";
const usage = {prompt_tokens: 6, completion_tokens: 2, cached_tokens: 4};
write("session", {session_version: "0.1", started_unix_ns: 0,
  clock: {timeline: "monotonic", wall_anchor_unix_ns: 0},
  upstream: {origin: "http://localhost", base_path: "", openai_base_url: "http://localhost/v1"},
  scope: {kind: "session"}, capture: {token_resolution: "off", payload_capture: "full", redaction_policy: "synthetic"}});
write("exchange", {sequence: 1, exchange_id: "example-1", route: "chat_completions", outcome: "completed",
  timing: {request_received_ms: 1, completed_ms: 3},
  correlation: {workflow_id: "demo", traceparent: null, span_id: null, task_id: null, attempt_id: null,
    depends_on: {asserted: false, span_ids: []}, header_errors: []},
  request: {...body({model, messages: [{role: "user", content: "OK?"}]}), body_format: "json", model},
  response: {...body({model, choices: [{message: {content: "OK"}}],
    usage: {prompt_tokens: 6, completion_tokens: 2, prompt_tokens_details: {cached_tokens: 4}}}), status: 200},
  telemetry: {response_model: model, stream: false, usage, total_latency_ms: 2, client_ttft_ms: null,
    invoked_tools: [], stream_termination: "non_stream", itl_ms: null, tpot_ms: null}});
write("session_close", {session_version: "0.1", clean: true, counters: {exchanges_observed: 1, exchanges_recorded: 1,
  observations_dropped: 0, token_resolution_exact: 0, token_resolution_unknown: 0}});
