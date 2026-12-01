"use client";

import { useEffect, useRef, useState } from "react";
import {
  getThinkingStatusGroup,
  getThinkingStatusIndex,
  THINKING_STATUS_MESSAGES,
} from "@/lib/thinkingStatus";

interface ThinkingIndicatorProps {
  stageId?: string | null;
}

export function ThinkingIndicator({ stageId }: ThinkingIndicatorProps) {
  const stageKey = stageId?.trim().toLowerCase() || "neutral";
  const group = getThinkingStatusGroup(stageId);
  const messages = THINKING_STATUS_MESSAGES[group];
  const [variationIndex, setVariationIndex] = useState(() => getThinkingStatusIndex(stageId));
  const nextMessage = messages[variationIndex] || messages[0];
  const [displayedMessage, setDisplayedMessage] = useState(nextMessage);
  const [isVisible, setIsVisible] = useState(true);
  const previousStage = useRef(stageKey);
  const hasMounted = useRef(false);

  useEffect(() => {
    if (previousStage.current !== stageKey) {
      previousStage.current = stageKey;
      setVariationIndex(getThinkingStatusIndex(stageId));
    }
  }, [stageId, stageKey]);

  useEffect(() => {
    if (variationIndex >= messages.length - 1) return;
    const timeout = window.setTimeout(() => {
      setVariationIndex((index) => Math.min(index + 1, messages.length - 1));
    }, 5200);
    return () => window.clearTimeout(timeout);
  }, [group, messages.length, variationIndex]);

  useEffect(() => {
    if (!hasMounted.current) {
      hasMounted.current = true;
      setDisplayedMessage(nextMessage);
      return;
    }
    if (displayedMessage === nextMessage) return;

    setIsVisible(false);
    const timeout = window.setTimeout(() => {
      setDisplayedMessage(nextMessage);
      setIsVisible(true);
    }, 130);
    return () => window.clearTimeout(timeout);
  }, [displayedMessage, nextMessage]);

  return (
    <div className="thinking-indicator py-2 text-[13.5px] select-none" role="status" aria-live="polite" aria-atomic="true">
      <span className={`thinking-indicator__sweep${isVisible ? " is-visible" : ""}`}>
        {displayedMessage}
      </span>
    </div>
  );
}
