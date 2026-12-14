import type { KnowledgeMode } from "./types";

export const KNOWLEDGE_MODE_STORAGE_KEY = "ragvion-knowledge-mode";

export type KnowledgeModeTraceLabel = "STRICT_DOCUMENT" | "HYBRID" | "GENERAL_AI";

const MODE_ALIASES: Record<string, KnowledgeMode> = {
  strict_document: "strict_document",
  strict: "strict_document",
  strict_doc: "strict_document",
  strict_docs: "strict_document",
  document_only: "strict_document",
  hybrid_knowledge: "hybrid_knowledge",
  hybrid: "hybrid_knowledge",
  general_ai: "general_ai",
  general: "general_ai",
  general_knowledge: "general_ai",
};

const TRACE_LABELS: Record<KnowledgeMode, KnowledgeModeTraceLabel> = {
  strict_document: "STRICT_DOCUMENT",
  hybrid_knowledge: "HYBRID",
  general_ai: "GENERAL_AI",
};

/**
 * Normalize UI, legacy, or API knowledge mode strings to canonical KnowledgeMode values.
 */
export function normalizeKnowledgeMode(
  value: unknown,
  fallback: KnowledgeMode = "hybrid_knowledge"
): KnowledgeMode {
  if (typeof value !== "string") return fallback;
  const cleaned = value.trim().toLowerCase().replace(/[\s-]+/g, "_");
  return MODE_ALIASES[cleaned] ?? fallback;
}

/**
 * Map canonical KnowledgeMode to standardized observability / UI trace labels.
 */
export function knowledgeModeTraceLabel(mode: unknown): KnowledgeModeTraceLabel {
  return TRACE_LABELS[normalizeKnowledgeMode(mode)];
}

export function readStoredKnowledgeMode(
  storage?: Pick<Storage, "getItem"> | null
): KnowledgeMode | null {
  const store =
    storage !== undefined
      ? storage
      : typeof window !== "undefined"
      ? (() => {
          try {
            return window.localStorage;
          } catch {
            return null;
          }
        })()
      : null;
  if (!store) return null;
  try {
    const raw = store.getItem(KNOWLEDGE_MODE_STORAGE_KEY);
    if (!raw) return null;
    const cleaned = raw.trim().toLowerCase().replace(/[\s-]+/g, "_");
    return MODE_ALIASES[cleaned] ?? null;
  } catch {
    return null;
  }
}

export function persistKnowledgeMode(
  mode: KnowledgeMode,
  storage?: Pick<Storage, "setItem"> | null
): void {
  const normalized = normalizeKnowledgeMode(mode);
  const store =
    storage !== undefined
      ? storage
      : typeof window !== "undefined"
      ? (() => {
          try {
            return window.localStorage;
          } catch {
            return null;
          }
        })()
      : null;
  if (!store) return;
  try {
    store.setItem(KNOWLEDGE_MODE_STORAGE_KEY, normalized);
  } catch {
    // Ignore storage quota or private browsing errors
  }
}

/**
 * Decide which knowledge mode should apply when async bootstrap profile arrives
 * without overriding an explicit user selection made during startup.
 */
export function resolveBootstrappedKnowledgeMode(params: {
  profileMode: unknown;
  storedMode: KnowledgeMode | null;
  currentMode: KnowledgeMode;
  hasLocalUserOverride: boolean;
  isSignedIn: boolean;
}): KnowledgeMode {
  if (params.hasLocalUserOverride) {
    return normalizeKnowledgeMode(params.currentMode);
  }
  if (params.storedMode) {
    return normalizeKnowledgeMode(params.storedMode);
  }
  if (params.isSignedIn && typeof params.profileMode === "string") {
    return normalizeKnowledgeMode(params.profileMode);
  }
  return normalizeKnowledgeMode(params.currentMode);
}
