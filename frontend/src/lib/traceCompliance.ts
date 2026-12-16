import type {
  KnowledgeMode,
  ModePolicyCompliance,
  ModePolicyVerificationRow,
  ModePolicyViolation,
  ModeTelemetry,
  TraceRecord,
} from "./types";

export type TraceFilterOption =
  | "all"
  | "strict_document"
  | "hybrid_knowledge"
  | "general_ai"
  | "passed"
  | "critical"
  | "warning"
  | "insufficient_evidence"
  | "fallback_executed";

const REQUIRED_TELEMETRY_KEYS: Array<keyof ModeTelemetry> = [
  "selected_mode",
  "retrieval_executed",
  "dense_search_executed",
  "bm25_executed",
  "reranking_executed",
  "document_context_injected",
  "evidence_gate_executed",
  "evidence_sufficiency",
  "generation_route",
  "fallback_executed",
  "fallback_type",
  "citations_enabled",
  "response_format",
];

const SENSITIVE_KEY_PATTERN =
  /api[_-]?key|secret|password|authorization|bearer|credential|system[_-]?prompt|chunk[_-]?text|raw[_-]?chunks|page[_-]?content|context[_-]?chunks|chain[_-]?of[_-]?thought/i;

export function normalizeTraceKnowledgeMode(value?: string | null): KnowledgeMode | null {
  if (!value) return null;
  const cleaned = value.trim().toLowerCase().replace(/[\s-]+/g, "_");
  if (cleaned === "strict_docs" || cleaned === "strict_document" || cleaned === "strict") {
    return "strict_document";
  }
  if (cleaned === "hybrid" || cleaned === "hybrid_knowledge") {
    return "hybrid_knowledge";
  }
  if (cleaned === "general_ai" || cleaned === "general" || cleaned === "general_knowledge") {
    return "general_ai";
  }
  return null;
}

export function formatModeDisplayLabel(mode?: string | null): string {
  const normalized = normalizeTraceKnowledgeMode(mode);
  if (normalized === "strict_document") return "Strict Docs";
  if (normalized === "general_ai") return "General AI";
  if (normalized === "hybrid_knowledge") return "Hybrid";
  return "Unknown";
}

export function extractModeTelemetry(trace: TraceRecord | null | undefined): ModeTelemetry | null {
  if (!trace) return null;
  const raw =
    (trace.mode_telemetry as Record<string, unknown> | null | undefined) ||
    (trace.metadata && typeof trace.metadata === "object"
      ? (trace.metadata.mode_telemetry as Record<string, unknown> | undefined)
      : undefined);
  if (!raw || typeof raw !== "object") return null;
  const normalizedMode = normalizeTraceKnowledgeMode(
    String(raw.canonical_mode || raw.effective_mode || raw.selected_mode || "")
  );
  if (!normalizedMode) return null;
  const resolvedPolicyId =
    (raw.policy_id as ModeTelemetry["policy_id"] | undefined) ||
    (normalizedMode === "strict_document"
      ? "strict_docs"
      : normalizedMode === "general_ai"
        ? "general_ai"
        : "hybrid");
  return {
    ...(raw as unknown as ModeTelemetry),
    selected_mode: normalizedMode,
    canonical_mode: normalizedMode,
    effective_mode: normalizedMode,
    policy_id: resolvedPolicyId,
    total_latency_ms: Number(raw.total_latency_ms ?? raw.total_latency ?? 0),
  };
}

function buildMissingTelemetryCompliance(trace: TraceRecord): ModePolicyCompliance {
  const rawMeta = trace.metadata || {};
  const hintedMode =
    normalizeTraceKnowledgeMode(
      typeof rawMeta.knowledge_mode === "string"
        ? rawMeta.knowledge_mode
        : typeof rawMeta.policy_id === "string"
          ? rawMeta.policy_id
          : null
    ) || "unknown";

  return {
    status: "warning",
    selected_mode: hintedMode,
    policy_id:
      hintedMode === "strict_document"
        ? "strict_docs"
        : hintedMode === "general_ai"
          ? "general_ai"
          : hintedMode === "hybrid_knowledge"
            ? "hybrid"
            : "unknown",
    violations: [
      {
        code: "incomplete_mode_telemetry",
        severity: "warning",
        message: "Trace metadata is missing required mode-routing telemetry fields.",
      },
    ],
    critical_count: 0,
    warning_count: 1,
    verification_rows: [
      {
        aspect: "Knowledge Mode",
        key: "selected_mode",
        expected: "strict_docs | hybrid | general_ai",
        actual: String(hintedMode),
        status: "warning",
      },
      {
        aspect: "Telemetry Completeness",
        key: "mode_telemetry",
        expected: "All 14 execution fields present",
        actual: "Missing (legacy or uninstrumented trace)",
        status: "warning",
      },
    ],
  };
}

function boolLabel(val: unknown): string {
  return val ? "true" : "false";
}

export function evaluateTraceCompliance(trace: TraceRecord | null | undefined): ModePolicyCompliance {
  if (!trace) {
    return {
      status: "passed",
      selected_mode: "hybrid_knowledge",
      policy_id: "hybrid",
      violations: [],
      critical_count: 0,
      warning_count: 0,
      verification_rows: [],
    };
  }

  const telemetry = extractModeTelemetry(trace);
  if (!telemetry) {
    return buildMissingTelemetryCompliance(trace);
  }

  const precomputed =
    trace.policy_compliance ||
    (trace.metadata && typeof trace.metadata === "object"
      ? (trace.metadata.policy_compliance as ModePolicyCompliance | undefined)
      : undefined);

  if (
    precomputed &&
    typeof precomputed === "object" &&
    Array.isArray(precomputed.verification_rows) &&
    precomputed.verification_rows.length > 0
  ) {
    return precomputed;
  }

  const violations: ModePolicyViolation[] = [];
  const mode = normalizeTraceKnowledgeMode(String(telemetry.canonical_mode || telemetry.selected_mode)) || "strict_document";
  const blocked = Boolean(telemetry.blocked_by_input_guard);
  const retrievalExec = Boolean(telemetry.retrieval_executed);
  const denseExec = Boolean(telemetry.dense_search_executed);
  const bm25Exec = Boolean(telemetry.bm25_executed);
  const rerankExec = Boolean(telemetry.reranking_executed);
  const docContextInjected = Boolean(telemetry.document_context_injected);
  const evidenceGateExec = Boolean(telemetry.evidence_gate_executed);
  const fallbackExec = Boolean(telemetry.fallback_executed);
  const citationsEnabled = Boolean(telemetry.citations_enabled);
  const citationsCount = Number(telemetry.citations_count || 0);
  const evSuff = String(telemetry.evidence_sufficiency || "unknown");
  const route = String(telemetry.generation_route || "");
  const respMode = String(telemetry.response_mode || "");
  const docWarnings = Boolean(telemetry.document_warnings_present);
  const leakDetected = Boolean(telemetry.general_ai_leak_detected);
  const hasDocs = telemetry.has_workspace_documents;
  const isHistoricalProvenanceRoute =
    route === "historical_citation_lookup" ||
    route === "historical_citation_missing" ||
    route === "ambiguous_reference_clarification";
  const isCasualConversationRoute = route === "casual_conversation";

  const missingKeys = REQUIRED_TELEMETRY_KEYS.filter(
    (k) => telemetry[k] === undefined || telemetry[k] === null
  );
  if (
    telemetry.total_latency_ms === undefined &&
    telemetry.total_latency === undefined
  ) {
    missingKeys.push("total_latency_ms");
  }
  if (missingKeys.length > 0) {
    violations.push({
      code: "incomplete_trace_metadata",
      severity: "warning",
      message: `Trace telemetry is missing required field(s): ${missingKeys.join(", ")}.`,
    });
  }

  if (mode === "strict_document" && !blocked) {
    if (!retrievalExec && !isHistoricalProvenanceRoute && !isCasualConversationRoute) {
      violations.push({
        code: "strict_docs_retrieval_skipped",
        severity: "critical",
        message: "Strict Docs executed without document retrieval.",
        expected: true,
        actual: retrievalExec,
      });
    }
    if (fallbackExec) {
      violations.push({
        code: "strict_docs_fallback_executed",
        severity: "critical",
        message: "General AI fallback ran while Strict Docs mode was active.",
        expected: false,
        actual: fallbackExec,
      });
    }
    if (leakDetected || route === "general_ai_direct" || route === "hybrid_general_fallback") {
      violations.push({
        code: "strict_docs_general_ai_leak",
        severity: "critical",
        message: "General AI knowledge routed or leaked into Strict Docs mode.",
        expected: "strict_rag / strict_insufficient_evidence",
        actual: route || respMode,
      });
    }
    if (!evidenceGateExec && !isHistoricalProvenanceRoute && !isCasualConversationRoute) {
      violations.push({
        code: "strict_docs_evidence_gate_bypassed",
        severity: "critical",
        message: "Evidence gate did not execute in Strict Docs mode.",
        expected: true,
        actual: evidenceGateExec,
      });
    }
    if (
      evSuff === "sufficient" &&
      respMode === "DOCUMENT_GROUNDED" &&
      docContextInjected &&
      citationsCount === 0
    ) {
      violations.push({
        code: "strict_docs_missing_citations",
        severity: "warning",
        message: "Document-grounded Strict Docs answer reported 0 verified citations.",
        expected: ">= 1",
        actual: 0,
      });
    }
  } else if (mode === "general_ai" && !blocked) {
    if (retrievalExec) {
      violations.push({
        code: "general_ai_retrieval_executed",
        severity: "critical",
        message: "Document retrieval executed in General AI mode.",
        expected: false,
        actual: retrievalExec,
      });
    }
    if (denseExec || bm25Exec || rerankExec) {
      violations.push({
        code: "general_ai_search_stage_executed",
        severity: "critical",
        message: "Dense vector, BM25, or reranking stage executed in General AI mode.",
        expected: false,
        actual: { dense: denseExec, bm25: bm25Exec, rerank: rerankExec },
      });
    }
    if (docContextInjected) {
      violations.push({
        code: "general_ai_document_context_injected",
        severity: "critical",
        message: "Document context passages were injected into General AI mode.",
        expected: false,
        actual: docContextInjected,
      });
    }
    if (docWarnings || respMode === "INSUFFICIENT_EVIDENCE") {
      violations.push({
        code: "general_ai_insufficient_evidence_warning",
        severity: "critical",
        message: "Document insufficiency warning triggered in General AI mode.",
        expected: false,
        actual: respMode || docWarnings,
      });
    }
    if ((citationsEnabled || citationsCount > 0) && !isHistoricalProvenanceRoute) {
      violations.push({
        code: "general_ai_citations_present",
        severity: "warning",
        message: "Document citations were enabled or emitted in General AI mode.",
        expected: false,
        actual: citationsCount,
      });
    }
  } else if (mode === "hybrid_knowledge" && !blocked) {
    if (hasDocs === true && !retrievalExec && !isHistoricalProvenanceRoute && !isCasualConversationRoute) {
      violations.push({
        code: "hybrid_retrieval_skipped_with_docs",
        severity: "critical",
        message: "Hybrid mode silently skipped retrieval while documents were available.",
        expected: true,
        actual: retrievalExec,
      });
    }
    if (evSuff === "insufficient" && respMode === "INSUFFICIENT_EVIDENCE" && !fallbackExec) {
      violations.push({
        code: "hybrid_fallback_blocked_on_insufficient",
        severity: "critical",
        message: "Hybrid mode returned insufficient evidence instead of General AI fallback.",
        expected: true,
        actual: fallbackExec,
      });
    }
  }

  const criticalCount = violations.filter((v) => v.severity === "critical").length;
  const warningCount = violations.filter((v) => v.severity === "warning").length;
  const status: "passed" | "warning" | "critical" =
    criticalCount > 0 ? "critical" : warningCount > 0 ? "warning" : "passed";

  const expectedRetrieval = mode === "general_ai" ? "Disabled" : mode === "strict_document" ? "Enabled" : hasDocs === false ? "Optional (no docs)" : "Enabled";
  const expectedSearchStages = mode === "general_ai" ? "Disabled" : "Enabled by strategy";
  const expectedRerank =
    mode === "general_ai"
      ? "Disabled"
      : telemetry.strategy === "hybrid_rerank"
        ? "Enabled"
        : "Optional by strategy";
  const expectedFallback =
    mode === "strict_document" ? "Disabled" : "Allowed";
  const expectedGate = mode === "general_ai" ? "Skipped" : mode === "strict_document" ? "Required" : hasDocs === false ? "Optional" : "Required";
  const expectedCitations =
    mode === "general_ai" ? "Disabled" : "Enabled for doc claims";

  const verificationRows: ModePolicyVerificationRow[] = [
    {
      aspect: "Knowledge Mode",
      key: "selected_mode",
      expected: telemetry.policy_id || mode,
      actual: `${telemetry.effective_mode || mode} (${telemetry.policy_id || mode})`,
      status: telemetry.selected_mode === (telemetry.effective_mode || mode) ? "passed" : "critical",
    },
    {
      aspect: "Retrieval",
      key: "retrieval_executed",
      expected: expectedRetrieval,
      actual: retrievalExec ? "Executed" : "Skipped",
      status:
        (mode === "strict_document" && !blocked && !isHistoricalProvenanceRoute && !isCasualConversationRoute && !retrievalExec) ||
        (mode === "general_ai" && retrievalExec) ||
        (mode === "hybrid_knowledge" && hasDocs === true && !blocked && !isHistoricalProvenanceRoute && !isCasualConversationRoute && !retrievalExec)
          ? "critical"
          : "passed",
    },
    {
      aspect: "Dense Vector Search",
      key: "dense_search_executed",
      expected: expectedSearchStages,
      actual: denseExec ? "Executed" : "Skipped",
      status: mode === "general_ai" && denseExec ? "critical" : "passed",
    },
    {
      aspect: "BM25 Lexical Search",
      key: "bm25_executed",
      expected: expectedSearchStages,
      actual: bm25Exec ? "Executed" : "Skipped",
      status: mode === "general_ai" && bm25Exec ? "critical" : "passed",
    },
    {
      aspect: "Reranking",
      key: "reranking_executed",
      expected: expectedRerank,
      actual: rerankExec ? "Executed" : "Skipped",
      status: mode === "general_ai" && rerankExec ? "critical" : "passed",
    },
    {
      aspect: "Document Context Injection",
      key: "document_context_injected",
      expected: mode === "general_ai" ? "Disabled" : "Permitted",
      actual: docContextInjected ? "Injected" : "None",
      status: mode === "general_ai" && docContextInjected ? "critical" : "passed",
    },
    {
      aspect: "Evidence Gate",
      key: "evidence_gate_executed",
      expected: expectedGate,
      actual: evidenceGateExec ? `Executed (${evSuff})` : `Skipped (${evSuff})`,
      status:
        mode === "strict_document" &&
        !blocked &&
        !isHistoricalProvenanceRoute &&
        !isCasualConversationRoute &&
        !evidenceGateExec
          ? "critical"
          : "passed",
    },
    {
      aspect: "General AI Fallback",
      key: "fallback_executed",
      expected: expectedFallback,
      actual: fallbackExec ? `Executed (${telemetry.fallback_type})` : "Not triggered",
      status:
        (mode === "strict_document" && fallbackExec) ||
        (mode === "hybrid_knowledge" && evSuff === "insufficient" && respMode === "INSUFFICIENT_EVIDENCE" && !fallbackExec)
          ? "critical"
          : "passed",
    },
    {
      aspect: "Citations Status",
      key: "citations_enabled",
      expected: expectedCitations,
      actual: citationsEnabled ? `Enabled (${citationsCount} verified)` : `Disabled (${citationsCount})`,
      status:
        mode === "general_ai" && (citationsEnabled || citationsCount > 0)
          ? "warning"
          : mode === "strict_document" &&
              evSuff === "sufficient" &&
              respMode === "DOCUMENT_GROUNDED" &&
              docContextInjected &&
              citationsCount === 0
            ? "warning"
            : "passed",
    },
    {
      aspect: "Generation Route & Latency",
      key: "generation_route",
      expected: mode === "general_ai" ? "general_ai_direct" : mode === "strict_document" ? "strict_rag / strict_insufficient" : "hybrid_*",
      actual: `${route || "unknown"} · ${telemetry.response_format || "text"} · ${Number(telemetry.total_latency_ms ?? telemetry.total_latency ?? 0).toFixed(0)} ms`,
      status: mode === "strict_document" && leakDetected ? "critical" : "passed",
    },
  ];

  // Unused helper reference guard kept clean via boolLabel if needed by external consumers
  void boolLabel;

  return {
    status,
    selected_mode: mode,
    policy_id: telemetry.policy_id || mode,
    violations,
    critical_count: criticalCount,
    warning_count: warningCount,
    verification_rows: verificationRows,
  };
}

export function filterTraces(traces: TraceRecord[], filter: TraceFilterOption): TraceRecord[] {
  if (filter === "all") return traces;
  return traces.filter((trace) => {
    const telemetry = extractModeTelemetry(trace);
    const compliance = evaluateTraceCompliance(trace);
    const mode = telemetry?.selected_mode || normalizeTraceKnowledgeMode(compliance.selected_mode);
    switch (filter) {
      case "strict_document":
      case "hybrid_knowledge":
      case "general_ai":
        return mode === filter;
      case "passed":
      case "critical":
      case "warning":
        return compliance.status === filter;
      case "insufficient_evidence":
        return (
          telemetry?.evidence_sufficiency === "insufficient" ||
          telemetry?.response_mode === "INSUFFICIENT_EVIDENCE" ||
          telemetry?.generation_route?.includes("insufficient") === true
        );
      case "fallback_executed":
        return Boolean(telemetry?.fallback_executed);
      default:
        return true;
    }
  });
}

export function computeTraceFilterCounts(traces: TraceRecord[]): Record<TraceFilterOption, number> {
  const counts: Record<TraceFilterOption, number> = {
    all: traces.length,
    strict_document: 0,
    hybrid_knowledge: 0,
    general_ai: 0,
    passed: 0,
    critical: 0,
    warning: 0,
    insufficient_evidence: 0,
    fallback_executed: 0,
  };
  for (const trace of traces) {
    const telemetry = extractModeTelemetry(trace);
    const compliance = evaluateTraceCompliance(trace);
    const mode = telemetry?.selected_mode || normalizeTraceKnowledgeMode(compliance.selected_mode);
    if (mode === "strict_document") counts.strict_document += 1;
    else if (mode === "hybrid_knowledge") counts.hybrid_knowledge += 1;
    else if (mode === "general_ai") counts.general_ai += 1;

    if (compliance.status === "passed") counts.passed += 1;
    else if (compliance.status === "critical") counts.critical += 1;
    else if (compliance.status === "warning") counts.warning += 1;

    if (
      telemetry?.evidence_sufficiency === "insufficient" ||
      telemetry?.response_mode === "INSUFFICIENT_EVIDENCE" ||
      telemetry?.generation_route?.includes("insufficient") === true
    ) {
      counts.insufficient_evidence += 1;
    }
    if (telemetry?.fallback_executed) {
      counts.fallback_executed += 1;
    }
  }
  return counts;
}

export function summarizeTraceComplianceMetrics(traces: TraceRecord[]): {
  total: number;
  passedCount: number;
  warningCount: number;
  criticalCount: number;
  complianceRatePct: number | null;
} {
  if (traces.length === 0) {
    return {
      total: 0,
      passedCount: 0,
      warningCount: 0,
      criticalCount: 0,
      complianceRatePct: null,
    };
  }
  const counts = computeTraceFilterCounts(traces);
  const nonCritical = traces.length - counts.critical;
  return {
    total: traces.length,
    passedCount: counts.passed,
    warningCount: counts.warning,
    criticalCount: counts.critical,
    complianceRatePct: Math.round((nonCritical / traces.length) * 100),
  };
}

export function sanitizeTraceMetadataValue(value: unknown, depth = 0): unknown {
  if (depth > 4) return "[truncated]";
  if (value === null || value === undefined) return value;
  if (Array.isArray(value)) {
    return value.slice(0, 20).map((item) => sanitizeTraceMetadataValue(item, depth + 1));
  }
  if (typeof value === "object") {
    const out: Record<string, unknown> = {};
    for (const [key, v] of Object.entries(value as Record<string, unknown>)) {
      if (SENSITIVE_KEY_PATTERN.test(key)) {
        out[key] = "[redacted]";
      } else {
        out[key] = sanitizeTraceMetadataValue(v, depth + 1);
      }
    }
    return out;
  }
  return value;
}

export function buildSanitizedTraceMetadataView(trace: TraceRecord): Record<string, unknown> {
  const telemetry = extractModeTelemetry(trace);
  const compliance = evaluateTraceCompliance(trace);
  const sanitizedMeta = sanitizeTraceMetadataValue(trace.metadata || {}) as Record<string, unknown>;
  return {
    trace_id: trace.trace_id,
    name: trace.name,
    status: trace.status || "completed",
    tags: trace.tags || [],
    mode_telemetry: telemetry || null,
    policy_compliance: {
      status: compliance.status,
      policy_id: compliance.policy_id,
      critical_count: compliance.critical_count,
      warning_count: compliance.warning_count,
      violations: compliance.violations,
    },
    extra_metadata: Object.fromEntries(
      Object.entries(sanitizedMeta).filter(
        ([k]) => k !== "mode_telemetry" && k !== "policy_compliance"
      )
    ),
  };
}
