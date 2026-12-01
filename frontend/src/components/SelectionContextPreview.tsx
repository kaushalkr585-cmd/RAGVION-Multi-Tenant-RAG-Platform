"use client";

import React, { useState } from "react";
import { ChevronDown, ChevronUp, X } from "@/components/icons";

interface SelectionContextPreviewProps {
  text: string;
  onClear: () => void;
}

const COLLAPSE_AT = 480;

export function SelectionContextPreview({ text, onClear }: SelectionContextPreviewProps) {
  const [expanded, setExpanded] = useState(false);
  const isLong = text.length > COLLAPSE_AT;

  return (
    <section
      aria-label="Selected text context"
      className="selection-context-preview"
    >
      <div className="flex items-center justify-between gap-3">
        <div className="min-w-0">
          <p className="m-0 text-[10px] font-semibold uppercase tracking-[0.11em] text-muted">
            Selected context
          </p>
          <p className="m-0 mt-0.5 text-[11px] text-secondary">
            Ragvion will use this passage as context for your question.
          </p>
        </div>
        <button
          type="button"
          onClick={onClear}
          aria-label="Remove selected context"
          title="Remove selected context"
          className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg text-muted hover:bg-[var(--surface-hover)] hover:text-ink"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>
      <p className={`selection-context-preview__text ${isLong && !expanded ? "is-collapsed" : ""}`}>
        {text}
      </p>
      {isLong && (
        <button
          type="button"
          onClick={() => setExpanded((value) => !value)}
          aria-expanded={expanded}
          className="mt-1 inline-flex items-center gap-1 text-[11px] font-medium text-secondary hover:text-ink"
        >
          {expanded ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
          {expanded ? "Show less" : "Show full selection"}
        </button>
      )}
    </section>
  );
}
