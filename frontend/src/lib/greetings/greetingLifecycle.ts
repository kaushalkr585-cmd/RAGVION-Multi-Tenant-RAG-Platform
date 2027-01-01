import type {
  DynamicGreeting,
  GreetingEntry,
  GreetingLifecycleSnapshot,
  GreetingPeriod,
  GreetingResolvedContext,
} from "./greetingTypes";
import { GREETING_LIBRARY } from "./greetingLibrary";
import {
  getGreetingPeriodForHour,
  getLocalTimeParts,
  resolveGreetingContext,
} from "./greetingContext";
import {
  readGreetingHistory,
  recordShownGreeting,
  type StorageLike,
} from "./greetingHistory";
import { selectIntelligentGreeting } from "./greetingSelector";
import { shouldSkipGreetingAnimation } from "./greetingAnimations";

export interface LockedSessionGreetingRecord {
  sessionKey: string;
  period: GreetingPeriod;
  entry: GreetingEntry;
  greeting: DynamicGreeting;
  context: GreetingResolvedContext;
  animationRunId: number;
  animationCompleted: boolean;
}

/**
 * Ephemeral in-memory lock keyed by legitimate greetingSessionKey.
 * Preserves locked greetings and single-run animation state across React re-renders,
 * React Strict Mode double-invocations, and sidebar refreshes without leaking across full page reloads.
 */
const lockedSessionGreetings = new Map<string, LockedSessionGreetingRecord>();
let globalAnimationRunCounter = 0;

export function clearSessionGreetingLock(sessionKey?: string): void {
  if (sessionKey) {
    lockedSessionGreetings.delete(sessionKey);
    return;
  }
  lockedSessionGreetings.clear();
}

export function getLockedSessionGreeting(
  sessionKey: string
): LockedSessionGreetingRecord | undefined {
  return lockedSessionGreetings.get(sessionKey);
}

export function markSessionGreetingAnimationCompleted(
  sessionKey: string,
  animationRunId?: number
): boolean {
  const existing = lockedSessionGreetings.get(sessionKey);
  if (!existing) return false;
  if (
    typeof animationRunId === "number" &&
    animationRunId > 0 &&
    existing.animationRunId !== animationRunId
  ) {
    return false;
  }
  existing.animationCompleted = true;
  return true;
}

export interface ResolveGreetingLifecycleParams {
  initialGreeting?: DynamicGreeting | null;
  greetingSessionKey: string;
  activeSessionId?: string | null;
  hasActiveMessages?: boolean;
  isConversationLoading?: boolean;
  uploadedDocumentCount?: number;
  hasResearchActivity?: boolean;
  lastShownHeadline?: string | null;
  date?: Date;
  timeZone?: string;
  storage?: StorageLike | null;
  randomFn?: () => number;
  reducedMotion?: boolean;
}

/**
 * Deterministic lifecycle transition handler enforcing three decoupled states:
 * - greetingInitialized
 * - conversationInitialized (external conversation lifecycle; never blocks or resets this)
 * - greetingAnimationCompleted
 */
export function resolveGreetingLifecycleStep(
  params: ResolveGreetingLifecycleParams
): {
  status: "missing_session" | "returning_conversation" | "preserved" | "initialized";
  snapshot: GreetingLifecycleSnapshot;
} {
  const normalizedKey = params.greetingSessionKey.trim();
  const date = params.date ?? new Date();
  const context = resolveGreetingContext({
    date,
    timeZone: params.timeZone,
    activeSessionId: params.activeSessionId,
    hasActiveMessages: params.hasActiveMessages,
    isConversationLoading: params.isConversationLoading,
    uploadedDocumentCount: params.uploadedDocumentCount,
    hasResearchActivity: params.hasResearchActivity,
    isNewConversation: true,
  });

  if (!context.allowGreeting) {
    return {
      status: "returning_conversation",
      snapshot: {
        greetingInitialized: false,
        greetingAnimationCompleted: false,
        activeGreeting: null,
        activeGreetingSessionKey: normalizedKey || null,
        animationRunId: 0,
      },
    };
  }

  if (!normalizedKey) {
    return {
      status: "missing_session",
      snapshot: {
        greetingInitialized: false,
        greetingAnimationCompleted: false,
        activeGreeting: null,
        activeGreetingSessionKey: normalizedKey || null,
        animationRunId: 0,
      },
    };
  }

  const currentPeriod = getGreetingPeriodForHour(
    params.timeZone ? getLocalTimeParts(date, params.timeZone).hour : date.getHours()
  );

  const existing = lockedSessionGreetings.get(normalizedKey);
  if (existing && existing.period === currentPeriod) {
    return {
      status: "preserved",
      snapshot: {
        greetingInitialized: true,
        greetingAnimationCompleted: existing.animationCompleted,
        activeGreeting: existing.greeting,
        activeGreetingSessionKey: normalizedKey,
        animationRunId: existing.animationRunId,
      },
    };
  }

  const history = readGreetingHistory(params.storage);
  const excludeHeadline =
    params.lastShownHeadline ??
    (history.lastId
      ? GREETING_LIBRARY.find((g) => g.id === history.lastId)?.text ?? null
      : null);

  // Adopt the server text once. A later local time boundary uses the normal selector.
  const initialGreeting = !existing ? params.initialGreeting : null;
  const initialEntry = initialGreeting?.id
    ? GREETING_LIBRARY.find((entry) => entry.id === initialGreeting.id)
    : undefined;
  const selected = initialEntry && initialGreeting
    ? { entry: initialEntry, greeting: initialGreeting, context }
    : selectIntelligentGreeting({
        date,
        timeZone: params.timeZone,
        sessionKey: normalizedKey,
        excludeHeadline,
        history,
        storage: params.storage,
        context,
        randomFn: params.randomFn,
      });

  recordShownGreeting(selected.entry, {
    now: date.getTime(),
    storage: params.storage,
  });

  globalAnimationRunCounter += 1;
  const runId = globalAnimationRunCounter;
  const skipAnimation = Boolean(initialEntry) || (params.reducedMotion ?? shouldSkipGreetingAnimation());

  lockedSessionGreetings.set(normalizedKey, {
    sessionKey: normalizedKey,
    period: currentPeriod,
    entry: selected.entry,
    greeting: selected.greeting,
    context: selected.context,
    animationRunId: runId,
    animationCompleted: skipAnimation,
  });

  // Cap ephemeral session lock map to prevent unbounded growth in long-lived sessions
  if (lockedSessionGreetings.size > 24) {
    const firstKey = lockedSessionGreetings.keys().next().value;
    if (firstKey) lockedSessionGreetings.delete(firstKey);
  }

  return {
    status: "initialized",
    snapshot: {
      greetingInitialized: true,
      greetingAnimationCompleted: skipAnimation,
      activeGreeting: selected.greeting,
      activeGreetingSessionKey: normalizedKey,
      animationRunId: runId,
    },
  };
}
