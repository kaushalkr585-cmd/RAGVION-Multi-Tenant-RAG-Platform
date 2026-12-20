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

const CONVERSATIONAL_FOLLOW_UP_RE =
  /(?:\?|\bwhat\s+(?:can|could|should|would)\s+(?:i|we)\s+(?:help|do|assist|explore|start|work)\b|\bwhat\s+(?:topic|task|question|concept|file|document|code|issue)\s+(?:would\s+you|do\s+you|are\s+you)\b|\b(?:do|would|could|did)\s+you\s+(?:need|want|like|prefer|have\s+a\s+specific|have\s+any)\b|\bis\s+there\s+(?:a|any|anything|something)\b|\b(?:can|could|may|shall)\s+i\s+(?:help|assist|clarify|explain|start|suggest)\b|\bhow\s+(?:can|may|could|should)\s+i\s+(?:help|assist)\b|\b(?:let\s+me\s+know|tell\s+me\s+what|anything\s+else|which\s+(?:one|topic)\s+would)\b|\b(?:struggling\s+to\s+understand|specific\s+code\s+snippet|particular\s+task|help\s+you\s+with)\b|\b(?:like\s+to\s+start|explore\s+first|happy\s+to\s+help|need\s+assistance|assist\s+you)\b|\b(?:feel\s+free\s+to|got\s+any\s+questions|questions\s+about\s+your)\b)/i;

const FOLLOW_UP_STOPWORDS = new Set([
  "a", "an", "the", "this", "that", "these", "those", "your", "my", "our",
  "for", "to", "in", "on", "of", "with", "and", "or", "from", "into", "about",
  "as", "by", "at", "is", "are", "me", "it",
]);

function followUpTokens(text: string): Set<string> {
  const words = (text || "").toLowerCase().match(/[a-z0-9]+/g) || [];
  return new Set(words.filter((w) => w.length > 1 && !FOLLOW_UP_STOPWORDS.has(w)));
}

function isDuplicateFollowUp(candidate: string, priorTexts: readonly string[]): boolean {
  const candNorm = (candidate || "").toLowerCase().replace(/\W+/g, " ").trim();
  if (!candNorm) return true;
  const candToks = followUpTokens(candidate);
  for (const prior of priorTexts) {
    const priorNorm = (prior || "").toLowerCase().replace(/\W+/g, " ").trim();
    if (!priorNorm) continue;
    if (candNorm === priorNorm) return true;
    const priorToks = followUpTokens(prior);
    if (candToks.size > 0 && priorToks.size > 0) {
      let shared = 0;
      candToks.forEach((t) => {
        if (priorToks.has(t)) shared += 1;
      });
      const union = candToks.size + priorToks.size - shared;
      if (union > 0 && shared / union >= 0.72) return true;
    }
  }
  return false;
}

/**
 * Returns true if a follow-up chip is a generic conversational question
 * rather than an actionable task (also strips legacy chips from older chats).
 */
export function isConversationalFollowUp(text: string): boolean {
  const cleaned = (text || "").trim();
  if (!cleaned) return true;
  return CONVERSATIONAL_FOLLOW_UP_RE.test(cleaned);
}

/**
 * Filters follow-up suggestions to at most 3 unique, actionable, non-conversational
 * items, removing anything already asked, displayed, or completed.
 */
export function filterActionableFollowUps(
  rawFollowUps: readonly string[] | undefined,
  options: {
    priorUserMessages?: readonly string[];
    completedActions?: readonly string[];
    isGuest?: boolean;
    hasDocuments?: boolean;
    maxItems?: number;
  } = {}
): string[] {
  if (!rawFollowUps || rawFollowUps.length === 0) return [];
  const maxItems = Math.min(Math.max(0, options.maxItems ?? 3), 3);
  if (maxItems === 0) return [];

  const priors: string[] = [
    ...(options.priorUserMessages || []),
    ...(options.completedActions || []),
  ];
  const results: string[] = [];

  for (const item of rawFollowUps) {
    const cleaned = (item || "").trim();
    if (!cleaned || isConversationalFollowUp(cleaned)) continue;
    const low = cleaned.toLowerCase();
    // Never suggest Google Drive connect for guest sessions.
    if (options.isGuest && low.includes("google drive")) continue;
    // Don't tell a user with active documents to upload the very first document on greeting chips.
    if (options.hasDocuments && /^upload a (?:document|file)$/i.test(cleaned)) continue;
    if (isDuplicateFollowUp(cleaned, [...priors, ...results])) continue;
    results.push(cleaned);
    if (results.length >= maxItems) break;
  }
  return results;
}

export type FollowUpAction =
  | { kind: "upload" }
  | { kind: "connect_drive" }
  | { kind: "explore_workspace" }
  | { kind: "prompt"; prompt: string };

/**
 * Resolves an actionable suggestion chip label into either a direct UI workflow
 * action (upload, Drive connect, workspace explorer) or an executable task prompt.
 */
export function resolveFollowUpAction(
  label: string,
  context: {
    hasDocuments?: boolean;
    documentCount?: number;
    documentNames?: readonly string[];
  } = {}
): FollowUpAction {
  const cleaned = (label || "").trim();
  const low = cleaned.toLowerCase();

  if (/^upload\s+(?:a\s+)?(?:document|file|documents|files)\b/.test(low)) {
    return { kind: "upload" };
  }
  if (/^(?:connect|link|import\s+from)\s+google\s+drive\b/.test(low)) {
    return { kind: "connect_drive" };
  }
  if (/^(?:explore|open|browse|view)\s+(?:the\s+|your\s+)?(?:workspace|documents|vault)\b/.test(low)) {
    return { kind: "explore_workspace" };
  }

  const docCount = context.documentCount ?? (context.hasDocuments ? 1 : 0);
  const docName = context.documentNames?.[0];

  if (/^summarize\s+documents?\b/.test(low)) {
    return {
      kind: "prompt",
      prompt:
        docCount >= 2
          ? "Summarize the active documents with main topics, key findings, and citations."
          : docName
            ? `Summarize ${docName} with key sections, takeaways, and citations.`
            : "Summarize the active document with key sections, takeaways, and citations.",
    };
  }
  if (/^extract\s+key\s+insights\b/.test(low)) {
    return {
      kind: "prompt",
      prompt: docName
        ? `Extract the key insights, metrics, and conclusions from ${docName} with citations.`
        : "Extract the key insights, metrics, and conclusions from the active documents with citations.",
    };
  }
  if (/^generate\s+faqs?\b/.test(low)) {
    return {
      kind: "prompt",
      prompt: docName
        ? `Generate concise FAQs with grounded answers and citations from ${docName}.`
        : "Generate concise FAQs with grounded answers and citations from the active documents.",
    };
  }
  if (/^compare\s+documents\b/.test(low)) {
    return {
      kind: "prompt",
      prompt: "Compare the active documents in a structured table highlighting agreements, differences, and key citations.",
    };
  }
  if (/^find\s+supporting\s+evidence\b/.test(low)) {
    return {
      kind: "prompt",
      prompt: "Find the strongest supporting evidence and exact citations for the key claims in your previous answer.",
    };
  }
  if (/^generate\s+(?:a\s+)?structured\s+report\b/.test(low)) {
    return {
      kind: "prompt",
      prompt: "Generate a structured report with an executive summary, key findings, supporting evidence, and open risks.",
    };
  }
  if (/^generate\s+(?:a\s+)?code\s+example\b/.test(low)) {
    return {
      kind: "prompt",
      prompt: "Generate a clean, runnable code example demonstrating the concept from your previous answer.",
    };
  }
  if (/^show\s+implementation\s+steps\b/.test(low)) {
    return {
      kind: "prompt",
      prompt: "Show concise, numbered implementation steps for the approach from your previous answer.",
    };
  }
  if (/^create\s+(?:a\s+)?practical\s+example\b/.test(low)) {
    return {
      kind: "prompt",
      prompt: "Create a concrete, practical real-world example illustrating the concept from your previous answer.",
    };
  }

  return { kind: "prompt", prompt: cleaned };
}
