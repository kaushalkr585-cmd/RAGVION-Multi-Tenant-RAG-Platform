import React from "react";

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

/**
 * Compact 6-spoke faceted crystalline star matching Gemini's generation particles.
 * Centered at (0, 0) with radius ~4.1 units so rotation/translation stays crisp.
 */
const CRYSTALLINE_STAR_PATH =
  "M0 -4.15 L0.62 -1.08 L3.59 -2.07 L1.24 0 L3.59 2.07 L0.62 1.08 L0 4.15 L-0.62 1.08 L-3.59 2.07 L-1.24 0 L-3.59 -2.07 L-0.62 -1.08 Z";

function GeminiThreeParticleIcon() {
  return (
    <svg
      className="ragvion-gemini-stars shrink-0"
      width="24"
      height="24"
      viewBox="0 0 28 28"
      fill="none"
      aria-hidden="true"
    >
      <defs>
        <radialGradient id="ragvion-star-grad-a" cx="50%" cy="50%" r="55%">
          <stop offset="0%" stopColor="var(--gemini-star-core)" />
          <stop offset="52%" stopColor="var(--gemini-star-mid)" />
          <stop offset="100%" stopColor="var(--gemini-star-edge)" />
        </radialGradient>
        <radialGradient id="ragvion-star-grad-b" cx="50%" cy="50%" r="58%">
          <stop offset="0%" stopColor="var(--gemini-star-core)" />
          <stop offset="48%" stopColor="var(--gemini-star-mid)" />
          <stop offset="100%" stopColor="var(--gemini-star-edge)" />
        </radialGradient>
        <radialGradient id="ragvion-star-grad-c" cx="50%" cy="50%" r="52%">
          <stop offset="0%" stopColor="var(--gemini-star-core)" />
          <stop offset="55%" stopColor="var(--gemini-star-mid)" />
          <stop offset="100%" stopColor="var(--gemini-star-edge)" />
        </radialGradient>
      </defs>

      {/* Each particle orbits via its outer <g> and gently rotates on its own axis via inner <path> */}
      <g className="ragvion-gemini-star ragvion-gemini-star--1">
        <path
          d={CRYSTALLINE_STAR_PATH}
          fill="url(#ragvion-star-grad-a)"
          className="ragvion-gemini-star__glyph ragvion-gemini-star__glyph--1"
        />
        <circle r="1.25" fill="var(--gemini-star-core)" />
      </g>

      <g className="ragvion-gemini-star ragvion-gemini-star--2">
        <path
          d={CRYSTALLINE_STAR_PATH}
          fill="url(#ragvion-star-grad-b)"
          className="ragvion-gemini-star__glyph ragvion-gemini-star__glyph--2"
        />
        <circle r="1.18" fill="var(--gemini-star-core)" />
      </g>

      <g className="ragvion-gemini-star ragvion-gemini-star--3">
        <path
          d={CRYSTALLINE_STAR_PATH}
          fill="url(#ragvion-star-grad-c)"
          className="ragvion-gemini-star__glyph ragvion-gemini-star__glyph--3"
        />
        <circle r="1.22" fill="var(--gemini-star-core)" />
      </g>
    </svg>
  );
}

export function ThinkingIndicator({ stageId, stageMessage }: ThinkingIndicatorProps) {
  const normalizedStage = stageId?.trim().toLowerCase() || "request_received";
  const label = STAGE_LABELS[normalizedStage] || stageMessage?.trim() || "Working on your response";

  return (
    <div
      className="thinking-indicator flex min-h-10 items-center gap-2.5 py-2 select-none"
      role="status"
      aria-live="polite"
      aria-atomic="true"
    >
      <GeminiThreeParticleIcon />
      <span className="thinking-indicator__stage-track min-w-0">
        <span className="thinking-indicator__stage text-[13.5px] text-muted">
          {label}
          <span className="sr-only"> in progress</span>
        </span>
      </span>
    </div>
  );
}
