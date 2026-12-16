import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import ts from "typescript";

const complianceSource = await readFile(new URL("../src/lib/traceCompliance.ts", import.meta.url), "utf8");
const compiled = ts.transpileModule(complianceSource, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText;
const mod = await import(
  `data:text/javascript;base64,${Buffer.from(compiled).toString("base64")}`
);

const {
  buildSanitizedTraceMetadataView,
  computeTraceFilterCounts,
  evaluateTraceCompliance,
  extractModeTelemetry,
  filterTraces,
  summarizeTraceComplianceMetrics,
} = mod;

function makeTrace(id, overrides = {}) {
  return {
    trace_id: id,
    name: "rag_stream_pipeline",
    user_id: "u1",
    start_time: new Date().toISOString(),
    total_duration_ms: 140,
    spans: [],
    token_usage: { prompt_tokens: 10, completion_tokens: 20, total_tokens: 30, estimated_cost_usd: 0 },
    mode_telemetry: {
      selected_mode: "strict_document",
      effective_mode: "strict_document",
      policy_id: "strict_docs",
      mode_label: "STRICT_DOCUMENT",
      retrieval_executed: true,
      dense_search_executed: true,
      bm25_executed: true,
      reranking_executed: true,
      document_context_injected: true,
      evidence_gate_executed: true,
      evidence_sufficiency: "sufficient",
      generation_route: "strict_rag",
      fallback_executed: false,
      fallback_type: "none",
      citations_enabled: true,
      citations_count: 2,
      response_format: "text",
      response_mode: "DOCUMENT_GROUNDED",
      total_latency_ms: 140,
      has_workspace_documents: true,
      strategy: "hybrid_rerank",
      ...overrides,
    },
  };
}

test("evaluates compliant Strict Docs, General AI, and Hybrid traces as passed", () => {
  const tStrict = makeTrace("strict-ok");
  assert.equal(evaluateTraceCompliance(tStrict).status, "passed");

  const tGeneral = makeTrace("gen-ok", {
    selected_mode: "general_ai",
    effective_mode: "general_ai",
    policy_id: "general_ai",
    mode_label: "GENERAL_AI",
    retrieval_executed: false,
    dense_search_executed: false,
    bm25_executed: false,
    reranking_executed: false,
    document_context_injected: false,
    evidence_gate_executed: false,
    evidence_sufficiency: "not_applicable",
    generation_route: "general_ai_direct",
    fallback_executed: false,
    citations_enabled: false,
    citations_count: 0,
    response_mode: "GENERAL_KNOWLEDGE",
  });
  assert.equal(evaluateTraceCompliance(tGeneral).status, "passed");

  const tHybrid = makeTrace("hyb-ok", {
    selected_mode: "hybrid_knowledge",
    effective_mode: "hybrid_knowledge",
    policy_id: "hybrid",
    mode_label: "HYBRID",
    evidence_sufficiency: "insufficient",
    generation_route: "hybrid_general_fallback",
    fallback_executed: true,
    fallback_type: "general_ai_fallback",
    citations_enabled: false,
    citations_count: 0,
    response_mode: "GENERAL_KNOWLEDGE",
  });
  assert.equal(evaluateTraceCompliance(tHybrid).status, "passed");
});

test("detects critical violations and warnings accurately and redacts secrets in inspector", () => {
  const tStrictLeak = makeTrace("strict-bad", { fallback_executed: true, general_ai_leak_detected: true });
  const cStrictBad = evaluateTraceCompliance(tStrictLeak);
  assert.equal(cStrictBad.status, "critical");
  assert.ok(cStrictBad.critical_count >= 2);

  const tGenLeak = makeTrace("gen-bad", {
    selected_mode: "general_ai",
    effective_mode: "general_ai",
    policy_id: "general_ai",
    mode_label: "GENERAL_AI",
    retrieval_executed: true,
    dense_search_executed: true,
    document_context_injected: true,
    document_warnings_present: true,
    response_mode: "INSUFFICIENT_EVIDENCE",
  });
  assert.equal(evaluateTraceCompliance(tGenLeak).status, "critical");

  const tMissingTele = {
    trace_id: "legacy-1",
    name: "legacy",
    user_id: "u1",
    start_time: new Date().toISOString(),
    total_duration_ms: 80,
    spans: [],
    token_usage: { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0, estimated_cost_usd: 0 },
  };
  assert.equal(evaluateTraceCompliance(tMissingTele).status, "warning");
  assert.equal(extractModeTelemetry(tMissingTele), null);

  const all = [tStrictLeak, tGenLeak, tMissingTele, makeTrace("strict-ok")];
  const counts = computeTraceFilterCounts(all);
  assert.equal(counts.all, 4);
  assert.equal(counts.critical, 2);
  assert.equal(counts.passed, 1);
  assert.equal(counts.warning, 1);
  assert.equal(filterTraces(all, "critical").length, 2);
  assert.equal(filterTraces(all, "general_ai").length, 1);

  const summary = summarizeTraceComplianceMetrics(all);
  assert.equal(summary.complianceRatePct, 50);

  const sensitiveTrace = makeTrace("secret-check");
  sensitiveTrace.metadata = {
    api_key: "gsk_secret_123",
    system_prompt: "PRIVATE PROMPT",
    chunk_text: "RAW CHUNK",
    safe_field: "visible",
  };
  const sanitized = buildSanitizedTraceMetadataView(sensitiveTrace);
  assert.equal(sanitized.extra_metadata.api_key, "[redacted]");
  assert.equal(sanitized.extra_metadata.system_prompt, "[redacted]");
  assert.equal(sanitized.extra_metadata.chunk_text, "[redacted]");
  assert.equal(sanitized.extra_metadata.safe_field, "visible");
});

test("responsive SaaS layout contracts use shared CSS grids and clean mobile cards", async () => {
  const telemetrySrc = await readFile(
    new URL("../src/components/TelemetryView.tsx", import.meta.url),
    "utf8"
  );
  const homeClientSrc = await readFile(
    new URL("../src/app/RagvionHomeClient.tsx", import.meta.url),
    "utf8"
  );

  // Mobile header uses valid h-14 height and symmetrical 40px tracks
  assert.match(homeClientSrc, /h-14 px-3 grid grid-cols-\[40px_minmax\(0,1fr\)_40px\]/);
  assert.doesNotMatch(homeClientSrc, /\bh-13\b/);

  // Filter strip stays single-row horizontally scrollable without multi-line wrap
  assert.match(telemetrySrc, /role="tablist"[\s\S]*overflow-x-auto flex-nowrap/);

  // Shared 31/28/28/13 grid for Mode Policy Verification header and rows
  assert.match(
    telemetrySrc,
    /grid-cols-\[minmax\(0,31fr\)_minmax\(0,28fr\)_minmax\(0,28fr\)_minmax\(0,13fr\)\]/
  );

  // Unified 4-track CSS grid for desktop execution stages inside aligned bordered card (no nested scrollbar)
  assert.match(telemetrySrc, /sm:grid-cols-\[40px_minmax\(0,1fr\)_128px_76px\]/);
  assert.match(telemetrySrc, /Execution Stage \(\{activeTrace\.spans\.length\}\)/);
  assert.doesNotMatch(telemetrySrc, /max-h-\[460px\]\s+overflow-y-auto/);
});

test("historical_citation_lookup passes trace compliance across Strict Docs, Hybrid, and General AI", () => {
  const histStrict = makeTrace("hist-strict", {
    selected_mode: "strict_document",
    effective_mode: "strict_document",
    policy_id: "strict_docs",
    retrieval_executed: false,
    dense_search_executed: false,
    bm25_executed: false,
    reranking_executed: false,
    document_context_injected: false,
    evidence_gate_executed: false,
    generation_route: "historical_citation_lookup",
    citations_enabled: true,
    citations_count: 1,
    response_mode: "DOCUMENT_GROUNDED",
  });
  assert.equal(evaluateTraceCompliance(histStrict).status, "passed");

  const histHybrid = makeTrace("hist-hybrid", {
    selected_mode: "hybrid_knowledge",
    effective_mode: "hybrid_knowledge",
    policy_id: "hybrid",
    retrieval_executed: false,
    dense_search_executed: false,
    bm25_executed: false,
    reranking_executed: false,
    document_context_injected: false,
    evidence_gate_executed: false,
    generation_route: "historical_citation_lookup",
    citations_enabled: true,
    citations_count: 1,
    response_mode: "DOCUMENT_GROUNDED",
  });
  assert.equal(evaluateTraceCompliance(histHybrid).status, "passed");

  const histGeneral = makeTrace("hist-general", {
    selected_mode: "general_ai",
    effective_mode: "general_ai",
    policy_id: "general_ai",
    retrieval_executed: false,
    dense_search_executed: false,
    bm25_executed: false,
    reranking_executed: false,
    document_context_injected: false,
    evidence_gate_executed: false,
    generation_route: "historical_citation_lookup",
    citations_enabled: true,
    citations_count: 1,
    response_mode: "DOCUMENT_GROUNDED",
  });
  assert.equal(evaluateTraceCompliance(histGeneral).status, "passed");
});

test("casual_conversation passes trace compliance under Strict Docs and Hybrid modes", () => {
  const casualStrict = makeTrace("casual-strict", {
    selected_mode: "strict_document",
    effective_mode: "strict_document",
    policy_id: "strict_docs",
    retrieval_executed: false,
    dense_search_executed: false,
    bm25_executed: false,
    reranking_executed: false,
    document_context_injected: false,
    evidence_gate_executed: false,
    evidence_sufficiency: "not_applicable",
    generation_route: "casual_conversation",
    fallback_executed: false,
    citations_enabled: false,
    citations_count: 0,
    response_mode: "GENERAL_KNOWLEDGE",
    response_type: "general_conversation",
    grounding_status: "not_required",
  });
  assert.equal(evaluateTraceCompliance(casualStrict).status, "passed");

  const casualHybrid = makeTrace("casual-hybrid", {
    selected_mode: "hybrid_knowledge",
    effective_mode: "hybrid_knowledge",
    policy_id: "hybrid",
    retrieval_executed: false,
    dense_search_executed: false,
    bm25_executed: false,
    reranking_executed: false,
    document_context_injected: false,
    evidence_gate_executed: false,
    evidence_sufficiency: "not_applicable",
    generation_route: "casual_conversation",
    fallback_executed: false,
    citations_enabled: false,
    citations_count: 0,
    response_mode: "GENERAL_KNOWLEDGE",
    response_type: "general_conversation",
    grounding_status: "not_required",
  });
  assert.equal(evaluateTraceCompliance(casualHybrid).status, "passed");
});
