import { prefersReducedMotion } from "@/lib/motion";

export interface GreetingAnimationWord {
  word: string;
  trailingSpace: boolean;
  delayMs: number;
  index: number;
}

export const GREETING_ANIMATION_CONFIG = {
  baseDelayMs: 25,
  staggerPerWordMs: 36,
  maxStaggerBudgetMs: 260,
  wordDurationMs: 360,
  subtitleDelayMs: 120,
  subtitleDurationMs: 340,
  totalSettleBufferMs: 80,
} as const;

export function tokenizeGreetingHeadline(headline: string): GreetingAnimationWord[] {
  const words = headline.trim().split(/\s+/).filter(Boolean);
  if (words.length === 0) return [];
  const stepMs =
    words.length > 1
      ? Math.min(
          GREETING_ANIMATION_CONFIG.staggerPerWordMs,
          Math.floor(GREETING_ANIMATION_CONFIG.maxStaggerBudgetMs / (words.length - 1))
        )
      : 0;

  return words.map((word, index) => ({
    word,
    trailingSpace: index < words.length - 1,
    delayMs: GREETING_ANIMATION_CONFIG.baseDelayMs + index * stepMs,
    index,
  }));
}

export function getGreetingAnimationDurationMs(headline: string): number {
  const tokens = tokenizeGreetingHeadline(headline);
  if (tokens.length === 0) {
    return GREETING_ANIMATION_CONFIG.wordDurationMs;
  }
  const lastDelay = tokens[tokens.length - 1].delayMs;
  const wordEnd = lastDelay + GREETING_ANIMATION_CONFIG.wordDurationMs;
  const subtitleEnd =
    GREETING_ANIMATION_CONFIG.subtitleDelayMs + GREETING_ANIMATION_CONFIG.subtitleDurationMs;
  return Math.max(wordEnd, subtitleEnd) + GREETING_ANIMATION_CONFIG.totalSettleBufferMs;
}

export function shouldSkipGreetingAnimation(): boolean {
  return prefersReducedMotion();
}
