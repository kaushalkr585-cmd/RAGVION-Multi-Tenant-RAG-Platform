import type {
  DocumentSuggestionsResponse,
  ManagedDocument,
  PredefinedSuggestion,
  SuggestionCategoryId,
} from "./types";

export const EMPTY_SUGGESTION_CATEGORY_ORDER: SuggestionCategoryId[] = [
  "rag",
  "ai",
  "ragvion",
];

export const EMPTY_SUGGESTION_POOL: readonly PredefinedSuggestion[] = [
  {
    id: "rag-0",
    category: "rag",
    categoryLabel: "RAG & Document Intelligence",
    text: "How does Retrieval-Augmented Generation (RAG) work?",
  },
  {
    id: "rag-1",
    category: "rag",
    categoryLabel: "RAG & Document Intelligence",
    text: "Why is hybrid search better than dense retrieval?",
  },
  {
    id: "rag-2",
    category: "rag",
    categoryLabel: "RAG & Document Intelligence",
    text: "What is Reciprocal Rank Fusion (RRF)?",
  },
  {
    id: "ai-0",
    category: "ai",
    categoryLabel: "AI & LLM Exploration",
    text: "How do large language models understand context?",
  },
  {
    id: "ai-1",
    category: "ai",
    categoryLabel: "AI & LLM Exploration",
    text: "What is the difference between embeddings and tokens?",
  },
  {
    id: "ai-2",
    category: "ai",
    categoryLabel: "AI & LLM Exploration",
    text: "How does an AI agent differ from a traditional chatbot?",
  },
  {
    id: "ragvion-0",
    category: "ragvion",
    categoryLabel: "Discover Ragvion",
    text: "How can Ragvion help me analyze multiple research papers?",
  },
  {
    id: "ragvion-1",
    category: "ragvion",
    categoryLabel: "Discover Ragvion",
    text: "How does document-grounded question answering work?",
  },
  {
    id: "ragvion-2",
    category: "ragvion",
    categoryLabel: "Discover Ragvion",
    text: "What can I do with Ragvion's document intelligence?",
  },
] as const;

const SUGGESTION_BY_ID = new Map<string, PredefinedSuggestion>(
  EMPTY_SUGGESTION_POOL.map((item) => [item.id, item])
);

/**
 * Balanced 4-chip combinations guaranteed to span all three categories
 * ("rag", "ai", "ragvion") on every rotation without duplicate items.
 */
const BALANCED_ROTATION_SETS: readonly (readonly [string, string, string, string])[] = [
  ["rag-0", "ai-0", "ragvion-0", "rag-1"],
  ["ai-1", "ragvion-1", "rag-2", "ai-2"],
  ["ragvion-2", "rag-0", "ai-1", "ragvion-0"],
  ["rag-1", "ai-2", "ragvion-1", "ai-0"],
  ["ai-0", "ragvion-2", "rag-2", "ragvion-1"],
  ["ragvion-0", "rag-2", "ai-2", "rag-0"],
];

export const EMPTY_SUGGESTION_ROTATION_COUNT = BALANCED_ROTATION_SETS.length;

/**
 * Returns 4 predefined empty-state suggestion chips selected across all three
 * categories. Pure and local so rotation never calls an LLM or backend API.
 */
export function getEmptyStateSuggestions(rotationIndex: number): PredefinedSuggestion[] {
  const normalized =
    ((Math.trunc(rotationIndex) % BALANCED_ROTATION_SETS.length) +
      BALANCED_ROTATION_SETS.length) %
    BALANCED_ROTATION_SETS.length;
  const ids = BALANCED_ROTATION_SETS[normalized];
  const resolved: PredefinedSuggestion[] = [];
  for (const id of ids) {
    const item = SUGGESTION_BY_ID.get(id);
    if (item) resolved.push(item);
  }
  return resolved;
}

export const DOCUMENT_PROCESSING_STATUSES = new Set([
  "uploaded",
  "validating",
  "queued",
  "processing",
  "extracting",
  "cleaning",
  "chunking",
  "embedding",
  "indexing",
]);

export function isDocumentProcessingStatus(status?: string | null): boolean {
  return Boolean(status && DOCUMENT_PROCESSING_STATUSES.has(status));
}

function stableHash64(input: string): string {
  let h1 = 0xdeadbeef;
  let h2 = 0x41c6ce57;
  for (let i = 0; i < input.length; i++) {
    const ch = input.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 2654435761);
    h2 = Math.imul(h2 ^ ch, 1597334677);
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
  return `${(h2 >>> 0).toString(16).padStart(8, "0")}${(h1 >>> 0).toString(16).padStart(8, "0")}`;
}

/**
 * Produces a deterministic fingerprint for the active completed document collection
 * so re-renders, tab switches, and page refreshes reuse cached suggestions.
 */
export function computeDocumentCollectionFingerprint(
  docs: readonly Pick<
    ManagedDocument,
    "id" | "filename" | "fileSizeBytes" | "totalChunks" | "strategy" | "createdAt" | "workspaceId"
  >[],
  count = 4
): string {
  if (docs.length === 0) return "empty";
  const normalized = [...docs]
    .sort((a, b) => a.id.localeCompare(b.id))
    .map(
      (doc) =>
        `${doc.workspaceId}|${doc.id}|${doc.filename}|${doc.fileSizeBytes ?? 0}|${
          doc.totalChunks ?? 0
        }|${doc.strategy || ""}|${doc.createdAt || ""}`
    )
    .join(";;");
  return `docs:${docs.length}:c${count}:${stableHash64(normalized)}`;
}

interface CachedSuggestionEntry {
  scopeKey: string;
  localFingerprint: string;
  serverFingerprint: string;
  suggestions: string[];
  groundedSuggestions?: import("./types").GroundedSuggestionItem[];
  cachedAt: number;
}

const SESSION_CACHE_KEY = "ragvion:doc-suggestions:v2";
const SUGGESTION_CACHE_TTL_MS = 30 * 60 * 1000;
const MAX_MEMORY_CACHE_ENTRIES = 80;
const MAX_SESSION_CACHE_ENTRIES = 32;

const memorySuggestionCache = new Map<string, CachedSuggestionEntry>();

function buildCacheCompositeKey(scopeKey: string, localFingerprint: string): string {
  return `${scopeKey}::${localFingerprint}`;
}

function readSessionCacheMap(): Record<string, CachedSuggestionEntry> {
  if (typeof window === "undefined") return {};
  try {
    const raw = window.sessionStorage.getItem(SESSION_CACHE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as Record<string, CachedSuggestionEntry>;
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

function writeSessionCacheMap(store: Record<string, CachedSuggestionEntry>): void {
  if (typeof window === "undefined") return;
  try {
    const entries = Object.entries(store)
      .filter(([, value]) => value && Date.now() - value.cachedAt < SUGGESTION_CACHE_TTL_MS)
      .sort((a, b) => b[1].cachedAt - a[1].cachedAt)
      .slice(0, MAX_SESSION_CACHE_ENTRIES);
    window.sessionStorage.setItem(SESSION_CACHE_KEY, JSON.stringify(Object.fromEntries(entries)));
  } catch {
    // Ignore storage quota / private-browsing errors cleanly
  }
}

export function readCachedDocumentSuggestions(
  scopeKey: string,
  localFingerprint: string
): DocumentSuggestionsResponse | null {
  if (!scopeKey || !localFingerprint || localFingerprint === "empty") return null;
  const key = buildCacheCompositeKey(scopeKey, localFingerprint);
  const now = Date.now();

  const memEntry = memorySuggestionCache.get(key);
  if (memEntry && memEntry.suggestions.length > 0 && now - memEntry.cachedAt < SUGGESTION_CACHE_TTL_MS) {
    // Refresh LRU position
    memorySuggestionCache.delete(key);
    memorySuggestionCache.set(key, memEntry);
    return {
      state: "ready",
      fingerprint: memEntry.serverFingerprint || localFingerprint,
      document_count: 0,
      cached: true,
      suggestions: memEntry.suggestions,
      grounded_suggestions: memEntry.groundedSuggestions || [],
      error: null,
    };
  }
  if (memEntry) {
    memorySuggestionCache.delete(key);
  }

  const sessionMap = readSessionCacheMap();
  const stored = sessionMap[key];
  if (
    stored &&
    stored.scopeKey === scopeKey &&
    stored.localFingerprint === localFingerprint &&
    Array.isArray(stored.suggestions) &&
    stored.suggestions.length > 0 &&
    now - stored.cachedAt < SUGGESTION_CACHE_TTL_MS
  ) {
    memorySuggestionCache.set(key, stored);
    return {
      state: "ready",
      fingerprint: stored.serverFingerprint || localFingerprint,
      document_count: 0,
      cached: true,
      suggestions: stored.suggestions,
      grounded_suggestions: stored.groundedSuggestions || [],
      error: null,
    };
  }

  return null;
}

export function writeCachedDocumentSuggestions(
  scopeKey: string,
  localFingerprint: string,
  response: DocumentSuggestionsResponse
): void {
  if (
    !scopeKey ||
    !localFingerprint ||
    localFingerprint === "empty" ||
    response.state !== "ready" ||
    !Array.isArray(response.suggestions) ||
    response.suggestions.length === 0
  ) {
    return;
  }

  const key = buildCacheCompositeKey(scopeKey, localFingerprint);
  const entry: CachedSuggestionEntry = {
    scopeKey,
    localFingerprint,
    serverFingerprint: response.fingerprint || localFingerprint,
    suggestions: response.suggestions,
    groundedSuggestions: response.grounded_suggestions || [],
    cachedAt: Date.now(),
  };

  if (memorySuggestionCache.has(key)) {
    memorySuggestionCache.delete(key);
  } else if (memorySuggestionCache.size >= MAX_MEMORY_CACHE_ENTRIES) {
    const oldest = memorySuggestionCache.keys().next().value;
    if (oldest) memorySuggestionCache.delete(oldest);
  }
  memorySuggestionCache.set(key, entry);

  const sessionMap = readSessionCacheMap();
  sessionMap[key] = entry;
  writeSessionCacheMap(sessionMap);
}

export function clearCachedDocumentSuggestionsForScope(scopePrefix: string): void {
  if (!scopePrefix) return;
  for (const key of Array.from(memorySuggestionCache.keys())) {
    if (key.startsWith(`${scopePrefix}::`) || key.startsWith(scopePrefix)) {
      memorySuggestionCache.delete(key);
    }
  }
  const sessionMap = readSessionCacheMap();
  let mutated = false;
  for (const key of Object.keys(sessionMap)) {
    if (key.startsWith(`${scopePrefix}::`) || key.startsWith(scopePrefix)) {
      delete sessionMap[key];
      mutated = true;
    }
  }
  if (mutated) {
    writeSessionCacheMap(sessionMap);
  }
}

export function buildFallbackDocumentSuggestions(
  docs: readonly Pick<ManagedDocument, "filename">[]
): string[] {
  if (docs.length === 0) return [];
  const names = docs.map((d) => d.filename).filter(Boolean);
  const primary = names[0] || "the active document";
  if (names.length === 1) {
    return [
      `Summarize the key findings in ${primary} with supporting citations.`,
      `Extract important metrics, dates, or numerical results from ${primary}.`,
      `What limitations, assumptions, or open questions are noted in ${primary}?`,
      `Explain the core methodology or structure presented in ${primary}.`,
    ];
  }
  const secondary = names[1] || "the second document";
  return [
    `Compare key findings and conclusions across ${primary} and ${secondary}.`,
    `Extract shared metrics, figures, and citations across the ${names.length} active documents.`,
    `Where do the uploaded documents agree, differ, or leave open questions?`,
    `Summarize the main methodologies or recommendations across your active documents.`,
  ];
}
