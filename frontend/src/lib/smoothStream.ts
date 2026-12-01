/**
 * Adaptive requestAnimationFrame Streaming Scheduler.
 *
 * Smoothly paces incoming LLM/SSE token bursts (including ultra-fast Groq LPU streams)
 * into natural, word-aligned progressive rendering (~28-36ms frames, 1-3 words per frame):
 * - Immediately reveals initial content with zero artificial startup hold.
 * - Preserves exact token order with zero dropped, reordered, or duplicated characters.
 * - Snaps advances cleanly to word/whitespace boundaries for readable visual rhythm.
 * - Automatically adapts slightly on large queues so long answers never stall or feel sluggish.
 * - Immediately cancels on AbortSignal and flushes cleanly in hidden tabs.
 */

export interface SmoothTextStreamer {
  push: (delta: string) => void;
  markStreamEnded: () => void;
  waitUntilDrained: () => Promise<string>;
  abort: () => void;
  getFullText: () => string;
  getVisibleText: () => string;
}

const FRAME_INTERVAL_MS = 32; // ~30fps: balanced 25-40ms cadence

export function createSmoothTextStreamer(options: {
  onUpdate: (visibleText: string) => void;
  signal?: AbortSignal;
}): SmoothTextStreamer {
  const { onUpdate, signal } = options;

  let fullSource = "";
  let renderedLength = 0;
  let rafId: number | null = null;
  let lastTickMs = 0;
  let streamEnded = false;
  let aborted = false;
  let drainResolvers: Array<(visibleText: string) => void> = [];

  const resolveDrainWaiters = () => {
    const current = fullSource.slice(0, renderedLength);
    const waiters = drainResolvers;
    drainResolvers = [];
    for (const resolve of waiters) {
      resolve(current);
    }
  };

  const stopLoop = () => {
    if (rafId !== null && typeof cancelAnimationFrame !== "undefined") {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  };

  const abort = () => {
    if (aborted) return;
    aborted = true;
    stopLoop();
    resolveDrainWaiters();
  };

  if (signal) {
    if (signal.aborted) {
      aborted = true;
    } else {
      signal.addEventListener("abort", abort, { once: true });
    }
  }

  /**
   * Compute target character step (~1-3 words normally, scaling smoothly under deep queues).
   */
  const computeStepChars = (remaining: number, dtMs: number): number => {
    const dtScale = Math.max(0.85, Math.min(2.0, dtMs / FRAME_INTERVAL_MS));

    let basePerTick: number;
    if (remaining <= 16) {
      basePerTick = remaining;
    } else if (remaining <= 120) {
      basePerTick = 9;
    } else if (remaining <= 400) {
      basePerTick = streamEnded ? 14 : 11;
    } else if (remaining <= 1200) {
      basePerTick = streamEnded ? 20 : 16;
    } else {
      // Scale proportionally on very long technical/code answers so total reveal stays crisp
      basePerTick = Math.min(34, Math.ceil(remaining / 48));
    }

    return Math.max(1, Math.min(38, Math.round(basePerTick * dtScale)));
  };

  /**
   * Snap reveal boundary cleanly to the nearest word/whitespace end so whole words appear smoothly.
   */
  const snapEndToWordBoundary = (targetEnd: number): number => {
    if (targetEnd >= fullSource.length) return fullSource.length;
    if (/\s/.test(fullSource[targetEnd - 1])) return targetEnd;

    // Look ahead to complete the active short word cleanly without cutting mid-word;
    // allow raw progress on unbroken URLs/identifiers > 20 chars.
    const lookahead = fullSource.slice(targetEnd, targetEnd + 18);
    const wsIndex = lookahead.search(/\s/);
    if (wsIndex !== -1) {
      return Math.min(fullSource.length, targetEnd + wsIndex + 1);
    }
    return targetEnd;
  };

  const tick = (now: number) => {
    rafId = null;
    if (aborted) return;

    // Background-tab safeguard: browsers throttle rAF when hidden, so flush cleanly to avoid stalled awaits
    if (typeof document !== "undefined" && document.hidden) {
      if (renderedLength < fullSource.length) {
        renderedLength = fullSource.length;
        onUpdate(fullSource);
      }
      if (streamEnded) {
        resolveDrainWaiters();
      }
      return;
    }

    const elapsed = lastTickMs === 0 ? FRAME_INTERVAL_MS : now - lastTickMs;
    if (elapsed < FRAME_INTERVAL_MS - 4) {
      rafId = requestAnimationFrame(tick);
      return;
    }
    lastTickMs = now;

    const remaining = fullSource.length - renderedLength;
    if (remaining <= 0) {
      if (streamEnded) {
        resolveDrainWaiters();
      }
      return;
    }

    const step = computeStepChars(remaining, elapsed);
    const rawTarget = Math.min(fullSource.length, renderedLength + step);
    const nextEnd = snapEndToWordBoundary(rawTarget);

    if (nextEnd > renderedLength) {
      renderedLength = nextEnd;
      onUpdate(fullSource.slice(0, renderedLength));
    }

    if (renderedLength < fullSource.length) {
      rafId = requestAnimationFrame(tick);
    } else if (streamEnded) {
      resolveDrainWaiters();
    }
  };

  const scheduleTick = () => {
    if (aborted || rafId !== null) return;
    if (typeof requestAnimationFrame === "undefined") {
      renderedLength = fullSource.length;
      onUpdate(fullSource);
      if (streamEnded) resolveDrainWaiters();
      return;
    }
    rafId = requestAnimationFrame(tick);
  };

  return {
    push(delta: string) {
      if (aborted || !delta) return;
      fullSource += delta;
      scheduleTick();
    },

    markStreamEnded() {
      streamEnded = true;
      if (aborted || renderedLength >= fullSource.length) {
        resolveDrainWaiters();
        return;
      }
      scheduleTick();
    },

    waitUntilDrained(): Promise<string> {
      streamEnded = true;
      if (aborted || renderedLength >= fullSource.length) {
        return Promise.resolve(fullSource.slice(0, renderedLength));
      }
      scheduleTick();
      return new Promise<string>((resolve) => {
        drainResolvers.push(resolve);
      });
    },

    abort,

    getFullText() {
      return fullSource;
    },

    getVisibleText() {
      return fullSource.slice(0, renderedLength);
    },
  };
}
