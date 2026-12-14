/** Browser-local, non-persisted dynamic greeting utilities for Ragvion. */
export interface DynamicGreeting {
  headline: string;
  subtext: string;
}

export type GreetingPeriod = "morning" | "afternoon" | "evening" | "late";

export interface LocalTimeParts {
  timeZone: string;
  hour: number;
  minute: number;
  second: number;
  dateKey: string;
}

export const TIME_BASED_GREETINGS: Record<GreetingPeriod, string> = {
  morning: "Good morning. What are we working on?",
  afternoon: "Good afternoon. What are we working on?",
  evening: "Good evening. What are we working on?",
  late: "Working late? What are we working on?",
};

export const GREETING_SUBTITLE =
  "Ask about your files and follow answers back to their sources.";

const TRANSITION_HOURS = [5, 12, 17, 21, 24] as const;
const MAX_TRANSITION_WAIT_MS = 60 * 1000;

export function getBrowserTimeZone(): string | undefined {
  try {
    const resolved = Intl.DateTimeFormat().resolvedOptions().timeZone;
    return typeof resolved === "string" && resolved.trim().length > 0 ? resolved : undefined;
  } catch {
    return undefined;
  }
}

export function getLocalTimeParts(
  date: Date = new Date(),
  explicitTimeZone?: string
): LocalTimeParts {
  const timeZone = explicitTimeZone || getBrowserTimeZone() || "local";
  if (explicitTimeZone) {
    try {
      const formatter = new Intl.DateTimeFormat("en-CA", {
        timeZone: explicitTimeZone,
        year: "numeric",
        month: "2-digit",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
        hourCycle: "h23",
      });
      const partMap = Object.fromEntries(
        formatter.formatToParts(date).map((part) => [part.type, part.value])
      );
      const parsedHour = Number.parseInt(partMap.hour ?? "", 10);
      const parsedMinute = Number.parseInt(partMap.minute ?? "", 10);
      const parsedSecond = Number.parseInt(partMap.second ?? "", 10);
      if (
        Number.isFinite(parsedHour) &&
        Number.isFinite(parsedMinute) &&
        Number.isFinite(parsedSecond) &&
        partMap.year &&
        partMap.month &&
        partMap.day
      ) {
        return {
          timeZone,
          hour: ((parsedHour % 24) + 24) % 24,
          minute: parsedMinute,
          second: parsedSecond,
          dateKey: `${partMap.year}-${partMap.month}-${partMap.day}`,
        };
      }
    } catch {
      // Fall back to Date local getters if the runtime rejects a custom timezone identifier.
    }
  }

  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");
  return {
    timeZone,
    hour: date.getHours(),
    minute: date.getMinutes(),
    second: date.getSeconds(),
    dateKey: `${year}-${month}-${day}`,
  };
}

export function getGreetingPeriodForHour(hour: number): GreetingPeriod {
  const normalizedHour = ((Math.floor(hour) % 24) + 24) % 24;
  if (normalizedHour >= 5 && normalizedHour < 12) return "morning";
  if (normalizedHour >= 12 && normalizedHour < 17) return "afternoon";
  if (normalizedHour >= 17 && normalizedHour < 21) return "evening";
  return "late";
}

/**
 * Pure reusable greeting calculator using browser-local `Date.getHours()` by default.
 * Optionally accepts an explicit IANA timezone for cross-timezone testing.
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

export function getMsUntilNextGreetingTransition(
  date: Date = new Date(),
  explicitTimeZone?: string
): number {
  const { hour, minute, second } = getLocalTimeParts(date, explicitTimeZone);
  const secondsIntoDay = hour * 3600 + minute * 60 + second;
  const nextBoundaryHour = TRANSITION_HOURS.find((target) => target > hour) ?? 24;
  const secondsUntilBoundary = Math.max(1, nextBoundaryHour * 3600 - secondsIntoDay);
  const exactMs = secondsUntilBoundary * 1000 - date.getMilliseconds() + 50;
  // Cap wait at 60 seconds so sleep, OS clock changes, or throttled timers recover promptly.
  return Math.max(1000, Math.min(exactMs, MAX_TRANSITION_WAIT_MS));
}

export function extractFirstName(fullNameOrEmail?: string | null): string {
  if (!fullNameOrEmail) return "";
  const trimmed = fullNameOrEmail.trim();
  if (!trimmed || trimmed.toLowerCase() === "guest") return "";
  const source = trimmed.includes("@") ? trimmed.split("@")[0].replace(/[._-]/g, " ") : trimmed;
  const first = source.trim().split(/\s+/)[0];
  return first ? first.charAt(0).toUpperCase() + first.slice(1) : "";
}

/**
 * Compute Ragvion's greeting freshly from current browser local time without persistence.
 * Never call during server rendering so SSR never leaks backend/UTC timezones.
 */
export function selectDynamicGreeting(params: {
  userName?: string | null;
  isGuest?: boolean;
  hasUploadedDocuments?: boolean;
  sessionKey?: string;
  date?: Date;
  timeZone?: string;
} = {}): DynamicGreeting {
  const { date, timeZone } = params;
  return {
    headline: getDynamicGreeting(date ?? new Date(), timeZone),
    subtext: GREETING_SUBTITLE,
  };
}

export function getContextualSuggestedPrompts(
  hasUploadedDocuments: boolean,
  documentNames: string[] = [],
  seed: number = 0
): string[] {
  if (hasUploadedDocuments && documentNames.length > 0) {
    const primaryDoc = documentNames[0];
    const pool = [
      `Summarize ${primaryDoc} and identify its 5 most critical topics`,
      "Compare key findings and methodologies across my active documents",
      "Extract statistics and numerical findings with page citations",
      "What limitations or future recommendations appear in these files?",
      `Explain the technical workflow in ${primaryDoc} step by step`,
      "Trace the evidence for the primary conclusions in my documents",
    ];
    const start = Math.abs(seed) % pool.length;
    return [pool[start], pool[(start + 1) % pool.length], pool[(start + 2) % pool.length]];
  }
  const pool = [
    "How does Ragvion's hybrid retrieval pipeline work?",
    "Explain how reciprocal rank fusion and reranking improve retrieval",
    "What document formats and chunking methods are supported?",
    "Demonstrate document question answering with verified citations",
    "Compare dense vector search with BM25 keyword retrieval",
  ];
  const start = Math.abs(seed) % pool.length;
  return [pool[start], pool[(start + 1) % pool.length], pool[(start + 2) % pool.length]];
}
