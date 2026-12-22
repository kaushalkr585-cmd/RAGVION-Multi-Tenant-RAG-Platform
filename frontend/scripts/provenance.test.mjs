import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import ts from "typescript";

const provenanceSource = await readFile(new URL("../src/lib/provenance.ts", import.meta.url), "utf8");
const compiled = ts.transpileModule(provenanceSource, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText;
const mod = await import(
  `data:text/javascript;base64,${Buffer.from(compiled).toString("base64")}`
);

const {
  FALLBACK_EXPLANATION_TEXT,
  formatInspectorPageLabel,
  getResponseTypeBadgeInfo,
  getSourceBadgeInfo,
  isPostRetrievalGeneralFallback,
  resolveResponseAnswerSource,
  resolveResponseType,
  serializeThreadHistory,
} = mod;

test("resolves all four response provenance badges cleanly", () => {
  assert.equal(getSourceBadgeInfo("DOCUMENT_GROUNDED").label, "Document Grounded");
  assert.equal(getSourceBadgeInfo("GENERAL_KNOWLEDGE").label, "General AI Knowledge");
  assert.equal(getSourceBadgeInfo("HYBRID").label, "Hybrid Answer");
  assert.equal(getSourceBadgeInfo("INSUFFICIENT_EVIDENCE").label, "Insufficient Evidence");
  assert.equal(getSourceBadgeInfo(null), null);
});

test("resolveResponseAnswerSource prefers provenance then guardrail mode then source_types", () => {
  assert.equal(
    resolveResponseAnswerSource({
      provenance: {
        answer_source: "HYBRID",
        knowledge_mode: "hybrid_knowledge",
        retrieved_document_references: [{ filename: "guide.pdf", page_numbers: [2], chunk_count: 1 }],
        evidence_available: true,
        general_knowledge_used: true,
        fallback_reason: "partial_coverage",
      },
    }),
    "HYBRID"
  );

  assert.equal(
    resolveResponseAnswerSource({
      guardrails: {
        input_safe: true,
        unsupported_question: true,
        is_grounded: false,
        response_mode: "INSUFFICIENT_EVIDENCE",
        hallucination_risk: "low",
        grounding_score: 1,
        violations: [],
        warnings: [],
        tenant_user_id: "u1",
      },
    }),
    "INSUFFICIENT_EVIDENCE"
  );

  assert.equal(
    resolveResponseAnswerSource({
      source_types: ["document", "general_knowledge"],
    }),
    "HYBRID"
  );
  assert.equal(resolveResponseAnswerSource({ source_types: ["document"] }), "DOCUMENT_GROUNDED");
  assert.equal(resolveResponseAnswerSource({ source_types: ["general_knowledge"] }), "GENERAL_KNOWLEDGE");
});

test("shows fallback explanation notice only for post-retrieval insufficient-evidence fallback", () => {
  const postRetrievalFallbackMeta = {
    provenance: {
      answer_source: "GENERAL_KNOWLEDGE",
      knowledge_mode: "hybrid_knowledge",
      retrieved_document_references: [{ filename: "policy.pdf", page_numbers: [1], chunk_count: 2 }],
      evidence_available: false,
      general_knowledge_used: true,
      fallback_reason: "insufficient_document_evidence",
    },
  };
  assert.equal(isPostRetrievalGeneralFallback(postRetrievalFallbackMeta), true);
  assert.equal(
    FALLBACK_EXPLANATION_TEXT,
    "Your uploaded documents did not contain sufficient evidence for this answer. The following response uses general AI knowledge."
  );

  const generalAiDirectMeta = {
    provenance: {
      answer_source: "GENERAL_KNOWLEDGE",
      knowledge_mode: "general_ai",
      retrieved_document_references: [],
      evidence_available: false,
      general_knowledge_used: true,
      fallback_reason: "user_selected_general_ai_mode",
    },
  };
  assert.equal(isPostRetrievalGeneralFallback(generalAiDirectMeta), false);

  const greetingMeta = {
    provenance: {
      answer_source: "GENERAL_KNOWLEDGE",
      knowledge_mode: "hybrid_knowledge",
      retrieved_document_references: [],
      evidence_available: false,
      general_knowledge_used: true,
      fallback_reason: "greeting_casual_or_identity",
    },
  };
  assert.equal(isPostRetrievalGeneralFallback(greetingMeta), false);
});

test("serializeThreadHistory preserves structured message citations, sources, and response mode", () => {
  const history = serializeThreadHistory([
    {
      id: "m-user-1",
      role: "user",
      content: "Is it similar to LLMs?",
      createdAt: "2026-12-15T10:00:00Z",
    },
    {
      id: "m-asst-1",
      role: "assistant",
      content: "Yes, language-model generation is essentially the same process that LLMs perform.",
      createdAt: "2026-12-15T10:00:04Z",
      responseMeta: {
        answer: "Yes...",
        conversation_id: "c1",
        sources: [
          {
            chunk_id: "ch-114",
            document_id: "doc-1",
            text: "Generation is the final step...",
            score: 1.06,
            filename: "file.pdf",
            page_number: 114,
            chunk_index: 0,
            retrieval_method: "cross_encoder",
          },
        ],
        citations: [
          {
            citation_index: 1,
            chunk_id: "ch-114",
            document_id: "doc-1",
            filename: "file.pdf",
            page_number: 114,
            quote_snippet: "Generation is the final step...",
            score: 1.06,
            retrieval_method: "cross_encoder",
          },
        ],
        model: "llama",
        knowledge_mode_used: "hybrid_knowledge",
        provenance: {
          answer_source: "DOCUMENT_GROUNDED",
          knowledge_mode: "hybrid_knowledge",
          retrieved_document_references: [
            { document_id: "doc-1", filename: "file.pdf", page_numbers: [114], chunk_count: 1 },
          ],
          evidence_available: true,
          general_knowledge_used: false,
        },
        retrieval_count: 1,
        strategy_used: "hybrid_rerank",
        query_mode_used: "rewrite",
        sub_queries: [],
        execution_trace: [],
        suggested_follow_ups: [],
        execution_time_ms: 4200,
      },
    },
  ]);

  assert.equal(history.length, 2);
  assert.equal(history[1].message_id, "m-asst-1");
  assert.equal(history[1].citations.length, 1);
  assert.equal(history[1].citations[0].filename, "file.pdf");
  assert.equal(history[1].citations[0].page_number, 114);
  assert.equal(history[1].sources.length, 1);
  assert.equal(history[1].response_mode, "DOCUMENT_GROUNDED");
  assert.equal(history[1].knowledge_mode, "hybrid_knowledge");
});

test("formatInspectorPageLabel never fabricates Page 1 when page metadata is absent", () => {
  assert.equal(formatInspectorPageLabel(114), "Page 114");
  assert.equal(formatInspectorPageLabel(null), "Document passage");
  assert.equal(formatInspectorPageLabel(undefined), "Document passage");
  assert.equal(formatInspectorPageLabel(0), "Document passage");
});

test("resolves all 5 response_type badges cleanly without deriving from selected_knowledge_mode", () => {
  assert.equal(getResponseTypeBadgeInfo("general_conversation").label, "General Conversation");
  assert.equal(getResponseTypeBadgeInfo("document_grounded").label, "Document Grounded");
  assert.equal(getResponseTypeBadgeInfo("hybrid_grounded").label, "Hybrid Grounded");
  assert.equal(getResponseTypeBadgeInfo("general_ai").label, "General AI");
  assert.equal(getResponseTypeBadgeInfo("insufficient_evidence").label, "Insufficient Evidence");
  assert.equal(getResponseTypeBadgeInfo(null), null);

  // Casual greeting under Strict Document Mode must render General Conversation, never Document Grounded
  const greetingUnderStrict = {
    knowledge_mode_used: "strict_document",
    selected_knowledge_mode: "document_grounded",
    response_type: "general_conversation",
    grounding_status: "not_required",
    retrieval_performed: false,
    citations: [],
    provenance: {
      answer_source: "GENERAL_KNOWLEDGE",
      knowledge_mode: "strict_document",
      selected_knowledge_mode: "document_grounded",
      response_type: "general_conversation",
      grounding_status: "not_required",
      retrieval_performed: false,
      retrieved_document_references: [],
      evidence_available: false,
      general_knowledge_used: false,
      fallback_reason: "casual_conversation",
    },
  };
  const resolvedGreeting = resolveResponseType(greetingUnderStrict);
  assert.equal(resolvedGreeting, "general_conversation");
  assert.equal(getResponseTypeBadgeInfo(resolvedGreeting).label, "General Conversation");
  assert.equal(isPostRetrievalGeneralFallback(greetingUnderStrict), false);
});

test("legacy uncited DOCUMENT_GROUNDED messages missing response_type never display misleading Document Grounded badge", () => {
  const legacyMislabeledGreeting = {
    knowledge_mode_used: "strict_document",
    conversation_mode: "rag",
    citations: [],
    guardrails: {
      input_safe: true,
      unsupported_question: false,
      is_grounded: true,
      response_mode: "DOCUMENT_GROUNDED",
      hallucination_risk: "low",
      grounding_score: 1.0,
      violations: [],
      warnings: [],
      tenant_user_id: "u1",
      provenance: {
        answer_source: "DOCUMENT_GROUNDED",
        knowledge_mode: "strict_document",
        retrieved_document_references: [],
        evidence_available: true,
        general_knowledge_used: false,
      },
    },
  };
  assert.equal(resolveResponseType(legacyMislabeledGreeting), null);

  // Legacy genuinely cited response still resolves to document_grounded
  const legacyCited = {
    citations: [{ citation_index: 1, chunk_id: "c1", document_id: "d1", filename: "f.pdf", quote_snippet: "q", score: 0.9 }],
    guardrails: {
      response_mode: "DOCUMENT_GROUNDED",
      provenance: {
        answer_source: "DOCUMENT_GROUNDED",
        knowledge_mode: "strict_document",
        retrieved_document_references: [{ filename: "f.pdf", page_numbers: [1], chunk_count: 1 }],
        evidence_available: true,
        general_knowledge_used: false,
      },
    },
  };
  assert.equal(resolveResponseType(legacyCited), "document_grounded");
});

test("resolves PARTIALLY_GROUNDED / partially_grounded badge cleanly", () => {
  assert.equal(getSourceBadgeInfo("PARTIALLY_GROUNDED").label, "Partially Grounded");
  assert.equal(getResponseTypeBadgeInfo("partially_grounded").label, "Partially Grounded");

  const partialMeta = {
    response_type: "partially_grounded",
    grounding_status: "partial",
    citations: [{ citation_index: 1, chunk_id: "c1", document_id: "d1", filename: "resume.pdf", quote_snippet: "q", score: 0.85 }],
    provenance: {
      answer_source: "PARTIALLY_GROUNDED",
      knowledge_mode: "strict_document",
      response_type: "partially_grounded",
      grounding_status: "partial",
      retrieved_document_references: [{ filename: "resume.pdf", page_numbers: [1], chunk_count: 1 }],
      evidence_available: true,
      general_knowledge_used: false,
    },
  };
  assert.equal(resolveResponseType(partialMeta), "partially_grounded");
  assert.equal(resolveResponseAnswerSource(partialMeta), "PARTIALLY_GROUNDED");
});
