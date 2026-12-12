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
  getSourceBadgeInfo,
  isPostRetrievalGeneralFallback,
  resolveResponseAnswerSource,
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
