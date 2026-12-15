import type {
  GreetingCategory,
  GreetingEntry,
  GreetingHistoryState,
} from "./greetingTypes";

export const GREETING_HISTORY_STORAGE_KEY = "ragvion_greeting_history_v1";
export const RECENT_GREETING_HISTORY_LIMIT = 30;
export const RECENT_SIMILARITY_GROUP_LIMIT = 8;
export const RECENT_CATEGORY_LIMIT = 4;
export const RECENT_STEM_LIMIT = 6;

const EMPTY_HISTORY: GreetingHistoryState = {
  recentIds: [],
  recentSimilarityGroups: [],
  recentCategories: [],
  recentStems: [],
  lastId: null,
  lastSimilarityGroup: null,
  lastCategory: null,
  lastDisplayedAt: 0,
};

let inMemoryFallbackHistory: GreetingHistoryState = { ...EMPTY_HISTORY };

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

function resolveStorage(override?: StorageLike | null): StorageLike | null {
  if (override !== undefined) return override;
  if (typeof window === "undefined") return null;
  try {
    return window.localStorage ?? null;
  } catch {
    return null;
  }
}

export function extractGreetingStem(text: string): string {
  const words = text
    .toLowerCase()
    .replace(/[^a-z0-9'\s]/g, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
  if (words.length === 0) return "";
  if (words.length === 1) return words[0];
  return `${words[0]} ${words[1]}`;
}

function normalizeHistoryState(raw: unknown): GreetingHistoryState {
  if (!raw || typeof raw !== "object") {
    return { ...EMPTY_HISTORY };
  }
  const candidate = raw as Partial<GreetingHistoryState>;
  const recentIds = Array.isArray(candidate.recentIds)
    ? candidate.recentIds
        .filter((item): item is string => typeof item === "string" && item.trim().length > 0)
        .slice(0, RECENT_GREETING_HISTORY_LIMIT)
    : [];
  const recentSimilarityGroups = Array.isArray(candidate.recentSimilarityGroups)
    ? candidate.recentSimilarityGroups
        .filter((item): item is string => typeof item === "string" && item.trim().length > 0)
        .slice(0, RECENT_SIMILARITY_GROUP_LIMIT)
    : [];
  const recentCategories = Array.isArray(candidate.recentCategories)
    ? candidate.recentCategories
        .filter((item): item is GreetingCategory => typeof item === "string" && item.trim().length > 0)
        .slice(0, RECENT_CATEGORY_LIMIT)
    : [];
  const recentStems = Array.isArray(candidate.recentStems)
    ? candidate.recentStems
        .filter((item): item is string => typeof item === "string" && item.trim().length > 0)
        .slice(0, RECENT_STEM_LIMIT)
    : [];

  return {
    recentIds,
    recentSimilarityGroups,
    recentCategories,
    recentStems,
    lastId: typeof candidate.lastId === "string" ? candidate.lastId : recentIds[0] ?? null,
    lastSimilarityGroup:
      typeof candidate.lastSimilarityGroup === "string"
        ? candidate.lastSimilarityGroup
        : recentSimilarityGroups[0] ?? null,
    lastCategory:
      typeof candidate.lastCategory === "string"
        ? (candidate.lastCategory as GreetingCategory)
        : recentCategories[0] ?? null,
    lastDisplayedAt:
      typeof candidate.lastDisplayedAt === "number" && Number.isFinite(candidate.lastDisplayedAt)
        ? candidate.lastDisplayedAt
        : 0,
  };
}

function pushUniqueHead<T extends string>(items: readonly T[], value: T, limit: number): T[] {
  if (!value) return items.slice(0, limit);
  const filtered = items.filter((item) => item !== value);
  return [value, ...filtered].slice(0, limit);
}

/**
 * Reads persisted greeting ID history (never stores active frozen greeting text).
 */
export function readGreetingHistory(storageOverride?: StorageLike | null): GreetingHistoryState {
  const storage = resolveStorage(storageOverride);
  if (!storage) {
    return {
      ...inMemoryFallbackHistory,
      recentIds: [...inMemoryFallbackHistory.recentIds],
      recentSimilarityGroups: [...inMemoryFallbackHistory.recentSimilarityGroups],
      recentCategories: [...inMemoryFallbackHistory.recentCategories],
      recentStems: [...inMemoryFallbackHistory.recentStems],
    };
  }
  try {
    const raw = storage.getItem(GREETING_HISTORY_STORAGE_KEY);
    if (!raw) return { ...EMPTY_HISTORY };
    const parsed = normalizeHistoryState(JSON.parse(raw));
    inMemoryFallbackHistory = parsed;
    return parsed;
  } catch {
    return { ...EMPTY_HISTORY };
  }
}

/**
 * Records a newly selected greeting ID cleanly across tabs without excessive writes.
 */
export function recordShownGreeting(
  entry: Pick<GreetingEntry, "id" | "text" | "category" | "similarityGroup">,
  options?: {
    now?: number;
    storage?: StorageLike | null;
  }
): GreetingHistoryState {
  const storage = resolveStorage(options?.storage);
  const current = readGreetingHistory(storage);
  const stem = extractGreetingStem(entry.text);
  const updatedAt = options?.now ?? Date.now();

  const next: GreetingHistoryState = {
    recentIds: pushUniqueHead(current.recentIds, entry.id, RECENT_GREETING_HISTORY_LIMIT),
    recentSimilarityGroups: pushUniqueHead(
      current.recentSimilarityGroups,
      entry.similarityGroup,
      RECENT_SIMILARITY_GROUP_LIMIT
    ),
    recentCategories: pushUniqueHead(
      current.recentCategories,
      entry.category,
      RECENT_CATEGORY_LIMIT
    ),
    recentStems: pushUniqueHead(current.recentStems, stem, RECENT_STEM_LIMIT),
    lastId: entry.id,
    lastSimilarityGroup: entry.similarityGroup,
    lastCategory: entry.category,
    lastDisplayedAt: updatedAt,
  };

  inMemoryFallbackHistory = next;
  if (storage) {
    try {
      storage.setItem(GREETING_HISTORY_STORAGE_KEY, JSON.stringify(next));
    } catch {
      // Non-fatal in quota-restricted or privacy environments.
    }
  }
  return next;
}

export function clearGreetingHistory(storageOverride?: StorageLike | null): void {
  inMemoryFallbackHistory = { ...EMPTY_HISTORY };
  const storage = resolveStorage(storageOverride);
  if (!storage) return;
  try {
    storage.removeItem(GREETING_HISTORY_STORAGE_KEY);
  } catch {
    // Ignore storage restriction errors.
  }
}

export function subscribeGreetingHistorySync(
  onExternalUpdate: (history: GreetingHistoryState) => void
): () => void {
  if (typeof window === "undefined") return () => {};
  const handleStorage = (event: StorageEvent) => {
    if (event.key !== GREETING_HISTORY_STORAGE_KEY) return;
    const next = readGreetingHistory();
    inMemoryFallbackHistory = next;
    onExternalUpdate(next);
  };
  window.addEventListener("storage", handleStorage);
  return () => {
    window.removeEventListener("storage", handleStorage);
  };
}
