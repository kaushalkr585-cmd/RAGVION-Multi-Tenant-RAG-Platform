"use client";

import React from "react";

export type AmbientGradientVariant =
  | "primary"
  | "subtle"
  | "minimal"
  | "active"
  | "none";

interface AmbientGradientProps {
  variant?: AmbientGradientVariant;
  className?: string;
}

const VARIANT_CLASS: Record<AmbientGradientVariant, string> = {
  primary: "ragvion-ambient--primary",
  subtle: "ragvion-ambient--subtle",
  minimal: "ragvion-ambient--minimal",
  active: "ragvion-ambient--active",
  none: "ragvion-ambient--none",
};

/**
 * Pure CSS ambient radial-gradient lighting layer derived from the active
 * RAGVION accent colour (default: Champagne Gold #B69A69 / Bronze #806B49 / #65543B).
 * Zero JS animation loops, pointer-events: none, respects prefers-reduced-motion.
 */
export function AmbientGradient({
  variant = "primary",
  className = "",
}: AmbientGradientProps) {
  if (variant === "none") return null;
  return (
    <div
      aria-hidden="true"
      data-ambient-variant={variant}
      className={`ragvion-ambient ${VARIANT_CLASS[variant]} ${className}`}
    >
      <div className="ragvion-ambient__layer ragvion-ambient__layer--core" />
      <div className="ragvion-ambient__layer ragvion-ambient__layer--secondary" />
    </div>
  );
}
