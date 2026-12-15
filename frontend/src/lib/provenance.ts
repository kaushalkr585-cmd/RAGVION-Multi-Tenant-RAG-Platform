import type {
  ChatHistoryItem,
  ChatResponse,
  ChatThreadItem,
  ResponseMode,
} from "./types";

export const FALLBACK_EXPLANATION_TEXT =
  "Your uploaded documents did not contain sufficient evidence for this answer. The following response uses general AI knowledge.";

export const HYBRID_EXPLANATION_TEXT =
  "Combines cited evidence from your uploaded documents with clearly labeled general AI knowledge.";

export interface SourceBadgeInfo {
  label: string;
  badgeClass: string;
}

const SOURCE_BADGE_META: Record<ResponseMode, SourceBadgeInfo> = {
  DOCUMENT_GROUNDED: {
    label: "Document Grounded",
    badgeClass:
      "border-emerald-500/25 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300",
  },
  GENERAL_KNOWLEDGE: {
    label: "General AI Knowledge",
    badgeClass:
      "border-[var(--border-subtle)] bg-stone/70 dark:bg-white/[0.06] text-secondary",
  },
  HYBRID: {
    label: "Hybrid Answer",
    badgeClass:
      "border-sky-500/25 bg-sky-500/10 text-sky-700 dark:text-sky-300",
  },
  INSUFFICIENT_EVIDENCE: {
    label: "Insufficient Evidence",
    badgeClass:
      "border-amber-500/25 bg-amber-500/10 text-amber-700 dark:text-amber-300",
  },
};

const DIRECT_GENERAL_REASONS = new Set([
  "greeting_casual_or_identity",
  "no_workspace_documents",
  "user_selected_general_ai_mode",
  "general_chat",
]);

export function resolveResponseAnswerSource(
  meta?: Partial<ChatResponse> | null
): ResponseMode | null {
  if (!meta) return null;
  const provenance = meta.provenance || meta.guardrails?.provenance || null;
  if (provenance?.answer_source) return provenance.answer_source;
  if (meta.guardrails?.response_mode) return meta.guardrails.response_mode;
  const sourceTypes = meta.source_types || [];
  if (sourceTypes.includes("document") && sourceTypes.includes("general_knowledge")) {
    return "HYBRID";
  }
  if (sourceTypes.includes("document")) return "DOCUMENT_GROUNDED";
  if (meta.guardrails?.unsupported_question) return "INSUFFICIENT_EVIDENCE";
  if (sourceTypes.includes("general_knowledge")) return "GENERAL_KNOWLEDGE";
  return null;
}

export function getSourceBadgeInfo(
  answerSource: ResponseMode | null
): SourceBadgeInfo | null {
  return answerSource ? SOURCE_BADGE_META[answerSource] : null;
}

export function isPostRetrievalGeneralFallback(
  meta?: Partial<ChatResponse> | null
): boolean {
  const answerSource = resolveResponseAnswerSource(meta);
  if (answerSource !== "GENERAL_KNOWLEDGE") return false;
  const provenance = meta?.provenance || meta?.guardrails?.provenance || null;
  if (!provenance || !provenance.general_knowledge_used || provenance.evidence_available) {
    return false;
  }
  if ((provenance.retrieved_document_references || []).length > 0) {
    return true;
  }
  if (provenance.fallback_reason && !DIRECT_GENERAL_REASONS.has(provenance.fallback_reason)) {
    return true;
  }
  return false;
}

export function serializeThreadHistory(
  messages: ChatThreadItem[],
  limit = 8
): ChatHistoryItem[] {
  return messages
    .filter((m) => !m.errorMessage && m.content.trim().length > 0)
    .slice(-limit)
    .map((m) => ({
      role: m.role,
      content: m.content,
      message_id: m.id,
      citations: m.responseMeta?.citations || [],
      sources: m.responseMeta?.sources || [],
      knowledge_mode: m.responseMeta?.knowledge_mode_used || null,
      response_mode:
        m.responseMeta?.provenance?.answer_source ||
        m.responseMeta?.guardrails?.response_mode ||
        null,
      created_at: m.createdAt || null,
    }));
}

export function formatInspectorPageLabel(pageNumber?: number | null): string {
  if (typeof pageNumber === "number" && Number.isFinite(pageNumber) && pageNumber > 0) {
    return `Page ${pageNumber}`;
  }
  return "Document passage";
}
