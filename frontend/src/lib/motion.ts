"use client";

import { useEffect, useState } from "react";

export const MOTION_TIMINGS = {
  buttonMs: 150,
  pageMs: 180,
  cardMs: 200,
  navMs: 200,
  modalMs: 200,
  modalExitMs: 160,
  sidebarMs: 250,
  messageMs: 250,
} as const;

export const MOTION_CLASSES = {
  button: "ragvion-btn",
  cardInteractive: "ragvion-card-interactive",
  messageEnter: "ragvion-msg-enter",
  streamEnter: "assistant-stream-enter",
  sectionReveal: "ragvion-section-reveal",
  threadEnter: "ragvion-thread-enter",
  viewEnter: "ragvion-view-enter",
  popoverEnter: "ragvion-popover-enter",
  panelEnter: "ragvion-panel-enter",
  sheetEnter: "ragvion-sheet-enter",
  modalBackdropEnter: "ragvion-backdrop-enter",
  modalBackdropExit: "ragvion-backdrop-exit",
  modalPanelEnter: "ragvion-modal-enter",
  modalPanelExit: "ragvion-modal-exit",
  drawerEnter: "ragvion-drawer-enter",
  drawerExit: "ragvion-drawer-exit",
  bannerEnter: "ragvion-banner-enter",
  successPop: "ragvion-success-pop",
  skeleton: "ragvion-skeleton",
} as const;

export interface MessageAnimationTrackerState {
  sessionId: string;
  seenIds: Set<string>;
  animatedIds: Set<string>;
  initialized: boolean;
}

export function createMessageAnimationTrackerState(): MessageAnimationTrackerState {
  return {
    sessionId: "",
    seenIds: new Set<string>(),
    animatedIds: new Set<string>(),
    initialized: false,
  };
}

/**
 * Determine which newly appended live chat message IDs should play the subtle
 * entrance animation while strictly preventing historical messages, conversation
 * switches, cache hydration, or older-page prepends from re-animating.
 */
export function resolveAnimatedMessageIds(
  tracker: MessageAnimationTrackerState,
  params: {
    sessionId: string;
    messageIds: string[];
    isConversationLoading: boolean;
    isGenerating?: boolean;
  }
): Set<string> {
  const { sessionId, messageIds, isConversationLoading, isGenerating = false } = params;

  const isSameSession = sessionId === tracker.sessionId;
  const isDraftPromotion =
    isGenerating &&
    (tracker.sessionId === "" || tracker.sessionId === "draft") &&
    sessionId !== "" &&
    sessionId !== "draft";

  if (tracker.initialized && !isSameSession && !isDraftPromotion) {
    tracker.sessionId = sessionId;
    tracker.seenIds = new Set(messageIds);
    tracker.animatedIds.clear();
    tracker.initialized = !isConversationLoading || messageIds.length > 0;
    return tracker.animatedIds;
  }

  tracker.sessionId = sessionId || tracker.sessionId;

  if (!tracker.initialized) {
    if (isConversationLoading) {
      return tracker.animatedIds;
    }
    if (messageIds.length > 0 && tracker.seenIds.size === 0) {
      if (!isGenerating && messageIds.length > 2) {
        tracker.seenIds = new Set(messageIds);
        tracker.initialized = true;
        return tracker.animatedIds;
      }
      if (!isGenerating && sessionId !== "" && sessionId !== "draft") {
        tracker.seenIds = new Set(messageIds);
        tracker.initialized = true;
        return tracker.animatedIds;
      }
      for (const id of messageIds) {
        tracker.seenIds.add(id);
        tracker.animatedIds.add(id);
      }
      tracker.initialized = true;
      return tracker.animatedIds;
    }
    tracker.initialized = true;
  }

  // Never animate older paginated messages prepended before an already-seen ID.
  const firstSeenIndex = messageIds.findIndex((id) => tracker.seenIds.has(id));
  if (firstSeenIndex > 0) {
    for (let i = 0; i < firstSeenIndex; i += 1) {
      tracker.seenIds.add(messageIds[i]);
    }
  }

  const unseenAfterTail = messageIds.filter((id) => !tracker.seenIds.has(id));
  if (tracker.seenIds.size === 0 && !isGenerating && unseenAfterTail.length > 0 && sessionId !== "" && sessionId !== "draft") {
    for (const id of messageIds) {
      tracker.seenIds.add(id);
    }
    return tracker.animatedIds;
  }

  for (const id of unseenAfterTail) {
    tracker.seenIds.add(id);
    tracker.animatedIds.add(id);
  }

  return tracker.animatedIds;
}

export function prefersReducedMotion(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return false;
  }
  try {
    return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  } catch {
    return false;
  }
}

/**
 * Lightweight zero-dependency presence hook that keeps modals/drawers mounted
 * briefly during exit animations without blocking interaction or violating reduced motion.
 */
export function useAnimatedPresence(
  open: boolean,
  exitDurationMs: number = MOTION_TIMINGS.modalExitMs
) {
  const [rendered, setRendered] = useState(open);
  const [closing, setClosing] = useState(false);

  useEffect(() => {
    if (open) {
      setRendered(true);
      setClosing(false);
      return;
    }
    if (!rendered) return;
    if (prefersReducedMotion() || exitDurationMs <= 0) {
      setClosing(false);
      setRendered(false);
      return;
    }
    setClosing(true);
    const timer = window.setTimeout(() => {
      setClosing(false);
      setRendered(false);
    }, exitDurationMs);
    return () => window.clearTimeout(timer);
  }, [open, rendered, exitDurationMs]);

  return {
    shouldRender: open || rendered,
    isClosing: !open && closing,
  };
}
