import type {
  DynamicGreeting,
  GreetingEntry,
  GreetingHistoryState,
  GreetingResolvedContext,
} from "./greetingTypes";
import { GREETING_CATEGORIES, PERIOD_TO_PRIMARY_CATEGORY } from "./greetingCategories";
import {
  GREETING_SUBTITLE,
  GREETING_LIBRARY,
  TIME_BASED_GREETINGS,
} from "./greetingLibrary";
import {
  getGreetingPeriodForHour,
  getLocalTimeParts,
  resolveGreetingContext,
} from "./greetingContext";
import {
  extractGreetingStem,
  readGreetingHistory,
  type StorageLike,
} from "./greetingHistory";

export interface SelectIntelligentGreetingParams {
  date?: Date;
  timeZone?: string;
  sessionKey?: string;
  excludeHeadline?: string | null;
  history?: GreetingHistoryState;
  storage?: StorageLike | null;
  context?: Partial<GreetingResolvedContext>;
  activeSessionId?: string | null;
  hasActiveMessages?: boolean;
  isConversationLoading?: boolean;
  hasUploadedDocuments?: boolean;
  uploadedDocumentCount?: number;
  hasResearchActivity?: boolean;
  isNewConversation?: boolean;
  userName?: string | null;
  isGuest?: boolean;
  randomFn?: () => number;
  deterministic?: boolean;
}

function hashSeed32(seed: string): number {
  let hash = 0x811c9dc5;
  for (let i = 0; i < seed.length; i += 1) {
    hash ^= seed.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  hash ^= hash >>> 16;
  hash = Math.imul(hash, 0x85ebca6b);
  hash ^= hash >>> 13;
  hash = Math.imul(hash, 0xc2b2ae35);
  hash ^= hash >>> 16;
  return hash >>> 0;
}

function createCryptoRandomFloat(): number {
  if (typeof globalThis !== "undefined" && globalThis.crypto?.getRandomValues) {
    const arr = new Uint32Array(1);
    globalThis.crypto.getRandomValues(arr);
    return arr[0] / 4294967296;
  }
  return Math.random();
}

function buildSeededRandom(seedKey: string): () => number {
  let state = hashSeed32(seedKey) || 1;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function computeCandidateWeight(
  entry: GreetingEntry,
  resolvedContext: GreetingResolvedContext,
  history: GreetingHistoryState
): number {
  const categoryDescriptor = GREETING_CATEGORIES[entry.category];
  let score = Math.max(0.1, entry.weight * categoryDescriptor.baseWeight);

  const activeTimeCategory = PERIOD_TO_PRIMARY_CATEGORY[resolvedContext.period];
  if (entry.category === activeTimeCategory) {
    // Keep time-of-day greetings prominent without repeating two time-bucket greetings back-to-back.
    score *= history.lastCategory === activeTimeCategory ? 0.55 : 1.45;
  }

  if (entry.contextTags.includes(resolvedContext.primaryContext)) {
    score *= 1.85;
  } else if (
    resolvedContext.hasUploadedDocuments &&
    entry.contextTags.includes("document_uploaded")
  ) {
    score *= 1.45;
  } else if (
    resolvedContext.hasResearchActivity &&
    entry.contextTags.includes("research_activity")
  ) {
    score *= 1.4;
  }

  // Promote category diversity over the trailing selection window.
  const recentCategoryCount = history.recentCategories.filter((c) => c === entry.category).length;
  if (recentCategoryCount > 0) {
    score *= Math.max(0.25, Math.pow(0.55, recentCategoryCount));
  }

  return Math.max(0.05, score);
}

function weightedPick<T>(
  candidates: readonly T[],
  getWeight: (item: T) => number,
  randomFn: () => number
): T {
  let total = 0;
  const weights = candidates.map((item) => {
    const w = Math.max(0.001, getWeight(item));
    total += w;
    return w;
  });

  const roll = Math.min(0.9999999, Math.max(0, randomFn())) * total;
  let running = 0;
  for (let i = 0; i < candidates.length; i += 1) {
    running += weights[i];
    if (roll <= running) {
      return candidates[i];
    }
  }
  return candidates[candidates.length - 1];
}

export function getCandidateTierPool(
  periodEligible: readonly GreetingEntry[],
  history: GreetingHistoryState,
  excludeHeadline?: string | null
): GreetingEntry[] {
  const recentIdSet = new Set(history.recentIds);
  const recentGroupSet = new Set(history.recentSimilarityGroups);
  const recentStemSet = new Set(history.recentStems);
  const lastStem = history.recentStems[0] ?? null;

  const notExcludedHeadline = (entry: GreetingEntry) =>
    !excludeHeadline || entry.text !== excludeHeadline;

  // Tier 1: Strictly unused in last 30 + fresh similarity group + distinct opening stem
  const tier1 = periodEligible.filter(
    (entry) =>
      notExcludedHeadline(entry) &&
      !recentIdSet.has(entry.id) &&
      !recentGroupSet.has(entry.similarityGroup) &&
      !recentStemSet.has(extractGreetingStem(entry.text))
  );
  if (tier1.length > 0) return tier1;

  // Tier 2: Unused in last 30 + different from immediately preceding group/stem
  const tier2 = periodEligible.filter(
    (entry) =>
      notExcludedHeadline(entry) &&
      !recentIdSet.has(entry.id) &&
      entry.id !== history.lastId &&
      entry.similarityGroup !== history.lastSimilarityGroup &&
      extractGreetingStem(entry.text) !== lastStem
  );
  if (tier2.length > 0) return tier2;

  // Tier 3: Any entry not in last 30 (handles edge cases with very small custom pools)
  const tier3 = periodEligible.filter(
    (entry) => notExcludedHeadline(entry) && !recentIdSet.has(entry.id) && entry.id !== history.lastId
  );
  if (tier3.length > 0) return tier3;

  // Tier 4: Pool exhausted fallback — avoid consecutive repeat of ID, group, and headline
  const tier4 = periodEligible.filter(
    (entry) =>
      notExcludedHeadline(entry) &&
      entry.id !== history.lastId &&
      entry.similarityGroup !== history.lastSimilarityGroup
  );
  if (tier4.length > 0) return tier4;

  // Tier 5: Ultimate fallback
  const tier5 = periodEligible.filter(
    (entry) => notExcludedHeadline(entry) && entry.id !== history.lastId
  );
  return tier5.length > 0 ? tier5 : [...periodEligible];
}

/**
 * Pure hour -> canonical greeting function used for deterministic boundary checks.
 */
export function getDynamicGreeting(
  date: Date = new Date(),
  explicitTimeZone?: string
): string {
  const hour = explicitTimeZone
    ? getLocalTimeParts(date, explicitTimeZone).hour
    : date.getHours();
  return TIME_BASED_GREETINGS[getGreetingPeriodForHour(hour)];
}

/**
 * Core intelligent greeting selector incorporating local time, context, history exclusion,
 * similarity de-duplication, and weighted randomization.
 */
export function selectIntelligentGreeting(
  params: SelectIntelligentGreetingParams = {}
): { entry: GreetingEntry; greeting: DynamicGreeting; context: GreetingResolvedContext } {
  const resolvedContext = {
    ...resolveGreetingContext({
      date: params.date,
      timeZone: params.timeZone,
      activeSessionId: params.activeSessionId,
      hasActiveMessages: params.hasActiveMessages,
      isConversationLoading: params.isConversationLoading,
      uploadedDocumentCount: params.uploadedDocumentCount,
      hasUploadedDocuments: params.hasUploadedDocuments,
      hasResearchActivity: params.hasResearchActivity,
      isNewConversation: params.isNewConversation,
    }),
    ...params.context,
  };

  const history = params.history ?? readGreetingHistory(params.storage);
  const periodEligible = GREETING_LIBRARY.filter((entry) =>
    entry.timePeriods.includes(resolvedContext.period)
  );
  const pool = getCandidateTierPool(periodEligible, history, params.excludeHeadline);

  const randomFn =
    params.randomFn ??
    (params.deterministic && params.sessionKey
      ? buildSeededRandom(`${resolvedContext.period}:${params.sessionKey}`)
      : createCryptoRandomFloat);

  const chosen = weightedPick(
    pool,
    (entry) => computeCandidateWeight(entry, resolvedContext, history),
    randomFn
  );

  return {
    entry: chosen,
    context: resolvedContext,
    greeting: {
      id: chosen.id,
      headline: chosen.text,
      subtext: GREETING_SUBTITLE,
      category: chosen.category,
      period: resolvedContext.period,
      similarityGroup: chosen.similarityGroup,
      contextMode: resolvedContext.primaryContext,
    },
  };
}

/**
 * Backward-compatible entrypoint:
 * - Without `sessionKey`, returns canonical time-period greeting deterministically.
 * - With `sessionKey`, runs the full intelligent multi-category weighted selector.
 */
export function selectDynamicGreeting(
  params: SelectIntelligentGreetingParams = {}
): DynamicGreeting {
  const effectiveDate = params.date ?? new Date();
  const normalizedKey = typeof params.sessionKey === "string" ? params.sessionKey.trim() : "";
  if (!normalizedKey) {
    const period = getGreetingPeriodForHour(
      params.timeZone
        ? getLocalTimeParts(effectiveDate, params.timeZone).hour
        : effectiveDate.getHours()
    );
    const canonical = TIME_BASED_GREETINGS[period];
    if (params.excludeHeadline && canonical === params.excludeHeadline) {
      return selectIntelligentGreeting({
        ...params,
        date: effectiveDate,
        deterministic: true,
        sessionKey: `${period}-fallback`,
      }).greeting;
    }
    return {
      headline: canonical,
      subtext: GREETING_SUBTITLE,
      category: PERIOD_TO_PRIMARY_CATEGORY[period],
      period,
    };
  }

  return selectIntelligentGreeting({
    ...params,
    date: effectiveDate,
    deterministic: params.deterministic ?? Boolean(params.timeZone && params.date && !params.randomFn),
  }).greeting;
}
