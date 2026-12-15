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
  getSourceBadgeInfo,
  isPostRetrievalGeneralFallback,
  resolveResponseAnswerSource,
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
