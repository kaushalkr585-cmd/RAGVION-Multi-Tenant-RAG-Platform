/**
 * Batches streamed provider deltas into animation-frame updates. Slow model
 * output is rendered as it arrives; only a backlog is paced, so generation is
 * never delayed and the UI does not turn into a character-by-character timer.
 */

export interface SmoothTextStreamer {
  push: (delta: string) => void;
  markStreamEnded: () => void;
  waitUntilDrained: () => Promise<string>;
  abort: () => void;
  getFullText: () => string;
  getVisibleText: () => string;
}

const FRAME_INTERVAL_MS = 32;
const BASE_RENDER_RATE = 150;
const MAX_RENDER_RATE = 320;
const BACKLOG_FOR_MAX_RATE = 4_000;

export function createSmoothTextStreamer(options: {
  onUpdate: (visibleText: string) => void;
  signal?: AbortSignal;
}): SmoothTextStreamer {
  const { onUpdate, signal } = options;

  let fullSource = "";
  let renderedLength = 0;
  let rafId: number | null = null;
  let lastTickMs: number | null = null;
  let renderCredit = 0;
  let streamEnded = false;
  let aborted = false;
  let drainResolvers: Array<(visibleText: string) => void> = [];

  const visibleText = () => fullSource.slice(0, renderedLength);

  const resolveDrainWaiters = () => {
    const current = visibleText();
    const waiters = drainResolvers;
    drainResolvers = [];
    for (const resolve of waiters) resolve(current);
  };

  const stopLoop = () => {
    if (rafId !== null && typeof cancelAnimationFrame !== "undefined") {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  };

  // On Stop/error, show all content already received. This keeps a partial
  // answer intact instead of dropping the text still waiting in the buffer.
  const abort = () => {
    if (aborted) return;
    aborted = true;
    stopLoop();
    if (renderedLength < fullSource.length) {
      renderedLength = fullSource.length;
      onUpdate(fullSource);
    }
    resolveDrainWaiters();
  };

  if (signal) {
    if (signal.aborted) aborted = true;
    else signal.addEventListener("abort", abort, { once: true });
  }

  const snapEndToWordBoundary = (targetEnd: number): number => {
    if (targetEnd >= fullSource.length) return fullSource.length;
    if (targetEnd <= renderedLength) return renderedLength;
    if (/\s/.test(fullSource[targetEnd - 1])) return targetEnd;

    const lookahead = fullSource.slice(targetEnd, targetEnd + 18);
    const whitespace = lookahead.search(/\s/);
    if (whitespace >= 0) return Math.min(fullSource.length, targetEnd + whitespace + 1);
    return targetEnd;
  };

  const tick = (now: number) => {
    rafId = null;
    if (aborted) return;

    if (typeof document !== "undefined" && document.hidden) {
      // rAF is heavily throttled in background tabs. Render received content so
      // it is ready when the user returns, while still waiting for stream end.
      if (renderedLength < fullSource.length) {
        renderedLength = fullSource.length;
        renderCredit = 0;
        onUpdate(fullSource);
      }
      lastTickMs = now;
      if (streamEnded) resolveDrainWaiters();
      return;
    }

    if (lastTickMs !== null && now - lastTickMs < FRAME_INTERVAL_MS - 4) {
      rafId = requestAnimationFrame(tick);
      return;
    }

    const elapsed = lastTickMs === null ? FRAME_INTERVAL_MS : Math.min(100, now - lastTickMs);
    lastTickMs = now;
    const remaining = fullSource.length - renderedLength;

    if (remaining <= 0) {
      renderCredit = 0;
      if (streamEnded) resolveDrainWaiters();
      return;
    }

    // Do not pace ordinary/sparse provider output: batch whatever arrived for
    // this frame. Apply a readable cap only after input outruns rendering.
    const frameBudget = (BASE_RENDER_RATE * elapsed) / 1_000;
    if (remaining <= frameBudget + 12) {
      renderedLength = fullSource.length;
      renderCredit = 0;
      onUpdate(fullSource);
    } else {
      const backlogRatio = Math.min(1, remaining / BACKLOG_FOR_MAX_RATE);
      const adaptiveRate = BASE_RENDER_RATE + (MAX_RENDER_RATE - BASE_RENDER_RATE) * backlogRatio;
      renderCredit += (adaptiveRate * elapsed) / 1_000;
      const step = Math.max(1, Math.floor(renderCredit));
      renderCredit -= step;
      const nextEnd = snapEndToWordBoundary(Math.min(fullSource.length, renderedLength + step));

      if (nextEnd > renderedLength) {
        // Avoid splitting a UTF-16 surrogate pair when a long identifier or
        // URL has no whitespace to snap to.
        let safeEnd = nextEnd;
        if (safeEnd < fullSource.length) {
          const previous = fullSource.charCodeAt(safeEnd - 1);
          const next = fullSource.charCodeAt(safeEnd);
          if (previous >= 0xd800 && previous <= 0xdbff && next >= 0xdc00 && next <= 0xdfff) safeEnd++;
        }
        renderedLength = safeEnd;
        onUpdate(visibleText());
      }
    }

    if (renderedLength < fullSource.length) {
      rafId = requestAnimationFrame(tick);
    } else {
      renderCredit = 0;
      if (streamEnded) resolveDrainWaiters();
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
        return Promise.resolve(visibleText());
      }
      scheduleTick();
      return new Promise<string>((resolve) => drainResolvers.push(resolve));
    },

    abort,

    getFullText() {
      return fullSource;
    },

    getVisibleText() {
      return visibleText();
    },
  };
}
