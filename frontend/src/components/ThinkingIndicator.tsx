"use client";

import { RagvionLogo } from "./shared/RagvionLogo";

interface ThinkingIndicatorProps {
  stageId?: string | null;
  stageMessage?: string | null;
}

const STAGE_LABELS: Record<string, string> = {
  request_received: "Understanding your request",
  query_routing: "Choosing how to approach your question",
  query_processing: "Analyzing your question",
  retrieving: "Searching your documents",
  generating: "Writing your response",
  relevance_gate: "Checking source relevance",
  output_guard: "Checking the completed response",
};

export function ThinkingIndicator({ stageId, stageMessage }: ThinkingIndicatorProps) {
  const normalizedStage = stageId?.trim().toLowerCase() || "request_received";
  const label = STAGE_LABELS[normalizedStage] || stageMessage?.trim() || "Working on your response";

  return (
    <div className="thinking-indicator flex min-h-10 items-center gap-3 py-2 select-none" role="status" aria-live="polite" aria-atomic="true">
      <span className="thinking-indicator__orb" aria-hidden="true">
        <RagvionLogo showWordmark={false} size="xs" />
      </span>
      <span className="thinking-indicator__stage-track min-w-0 flex-1">
        <span className="thinking-indicator__stage text-[13.5px] text-muted">
          {label}
          <span className="sr-only"> in progress</span>
        </span>
        <span className="thinking-indicator__sweep" aria-hidden="true" />
      </span>
    </div>
  );
}
