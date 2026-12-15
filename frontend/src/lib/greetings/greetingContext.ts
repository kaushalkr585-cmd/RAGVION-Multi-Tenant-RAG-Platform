import type {
  GreetingContextTag,
  GreetingPeriod,
  GreetingResolvedContext,
  LocalTimeParts,
} from "./greetingTypes";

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
      // Fall back to Date local getters if an explicit timezone string fails runtime validation.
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

export function getMsUntilNextGreetingTransition(
  date: Date = new Date(),
  explicitTimeZone?: string
): number {
  const { hour, minute, second } = getLocalTimeParts(date, explicitTimeZone);
  const secondsIntoDay = hour * 3600 + minute * 60 + second;
  const nextBoundaryHour = TRANSITION_HOURS.find((target) => target > hour) ?? 24;
  const secondsUntilBoundary = Math.max(1, nextBoundaryHour * 3600 - secondsIntoDay);
  const exactMs = secondsUntilBoundary * 1000 - date.getMilliseconds() + 50;
  // Cap wait at 60s so OS sleep, clock changes, or background tab throttling recover cleanly.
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

export interface ResolveGreetingContextParams {
  date?: Date;
  timeZone?: string;
  activeSessionId?: string | null;
  hasActiveMessages?: boolean;
  isConversationLoading?: boolean;
  uploadedDocumentCount?: number;
  hasUploadedDocuments?: boolean;
  hasResearchActivity?: boolean;
  isNewConversation?: boolean;
}

/**
 * Resolves reliable user activity & time-of-day context without fabricating state.
 */
export function resolveGreetingContext(
  params: ResolveGreetingContextParams = {}
): GreetingResolvedContext {
  const date = params.date ?? new Date();
  const explicitTimeZone = params.timeZone;
  const parts = getLocalTimeParts(date, explicitTimeZone);
  const hour = explicitTimeZone ? parts.hour : date.getHours();
  const period = getGreetingPeriodForHour(hour);

  const normalizedSessionId =
    typeof params.activeSessionId === "string" ? params.activeSessionId.trim() : "";
  const hasMessages = Boolean(params.hasActiveMessages);
  const isReturningConversation =
    Boolean(params.isConversationLoading) ||
    (normalizedSessionId !== "" && normalizedSessionId !== "draft" && hasMessages);

  const docCount =
    typeof params.uploadedDocumentCount === "number" && params.uploadedDocumentCount > 0
      ? params.uploadedDocumentCount
      : params.hasUploadedDocuments
        ? 1
        : 0;
  const hasDocs = docCount > 0;
  const hasResearch = Boolean(params.hasResearchActivity) && hasDocs;
  const isNewConversation =
    !isReturningConversation && (params.isNewConversation ?? true);

  let primaryContext: GreetingContextTag = "general";
  if (isReturningConversation) {
    primaryContext = "returning_conversation";
  } else if (hasResearch) {
    primaryContext = "research_activity";
  } else if (hasDocs) {
    primaryContext = "document_uploaded";
  } else if (isNewConversation) {
    primaryContext = "new_conversation";
  }

  return {
    period,
    timeZone: parts.timeZone,
    primaryContext,
    hasUploadedDocuments: hasDocs,
    documentCount: docCount,
    hasResearchActivity: hasResearch,
    isNewConversation,
    isReturningConversation,
    allowGreeting: !isReturningConversation,
  };
}
