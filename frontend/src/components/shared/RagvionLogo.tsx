"use client";

import React from "react";

interface RagvionLogoProps {
  showWordmark?: boolean;
  size?: "xs" | "sm" | "md" | "lg" | "xl";
  className?: string;
}

const SIZE_CLASSES: Record<NonNullable<RagvionLogoProps["size"]>, string> = {
  xs: "w-5 h-5",
  sm: "w-7 h-7",
  md: "w-7 h-7",
  lg: "w-9 h-9",
  xl: "w-11 h-11",
};

/**
 * Ragvion geometric brand mark + serif wordmark.
 * Renders pure black in light mode and pure white in dark mode.
 */
export function RagvionLogo({ showWordmark = true, size = "md", className = "" }: RagvionLogoProps) {
  const iconDims = SIZE_CLASSES[size];

  return (
    <span className={`inline-flex items-center gap-2.5 select-none shrink-0 ${className}`}>
      <svg
        viewBox="0 0 100 100"
        fill="currentColor"
        aria-hidden="true"
        className={`${iconDims} text-black dark:text-white shrink-0`}
      >
        <path d="M 46.8 7.6 Q 50 4.4 53.2 7.6 L 91.8 46.2 Q 95 49.4 91.8 52.6 L 83.5 60.9 Q 80.3 64.1 77.1 60.9 L 68.2 52.0 Q 65.0 48.8 61.8 52.0 L 53.2 60.6 Q 50 63.8 46.8 60.6 L 38.2 52.0 Q 35.0 48.8 31.8 52.0 L 22.9 60.9 Q 19.7 64.1 16.5 60.9 L 8.2 52.6 Q 5 49.4 8.2 46.2 Z" />
        <rect
          x="39.6"
          y="68.6"
          width="20.8"
          height="20.8"
          rx="3.6"
          transform="rotate(45 50 79)"
        />
      </svg>
      {showWordmark && (
        <span className="font-serif text-[20px] tracking-[-0.02em] font-medium text-ink leading-none">
          Ragvion
        </span>
      )}
    </span>
  );
}
