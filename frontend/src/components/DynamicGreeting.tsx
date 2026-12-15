"use client";

import React, { useEffect, useMemo } from "react";
import { RagvionLogo } from "./shared/RagvionLogo";
import {
  DynamicGreeting as DynamicGreetingPayload,
  GREETING_SUBTITLE,
  getGreetingAnimationDurationMs,
  tokenizeGreetingHeadline,
} from "@/lib/greetings";

export interface DynamicGreetingProps {
  greeting: DynamicGreetingPayload | null;
  greetingInitialized: boolean;
  greetingAnimationCompleted: boolean;
  animationRunId: number;
  onAnimationComplete: (runId: number) => void;
}

function DynamicGreetingInner({
  greeting,
  greetingInitialized,
  greetingAnimationCompleted,
  animationRunId,
  onAnimationComplete,
}: DynamicGreetingProps) {
  const shouldAnimate =
    greetingInitialized &&
    Boolean(greeting?.headline) &&
    !greetingAnimationCompleted &&
    animationRunId > 0;

  const words = useMemo(() => {
    if (!shouldAnimate || !greeting?.headline) return [];
    return tokenizeGreetingHeadline(greeting.headline);
  }, [shouldAnimate, greeting?.headline]);

  useEffect(() => {
    if (!shouldAnimate || !greeting?.headline) return;
    const durationMs = getGreetingAnimationDurationMs(greeting.headline);
    const timer = window.setTimeout(() => {
      onAnimationComplete(animationRunId);
    }, durationMs);
    return () => {
      window.clearTimeout(timer);
    };
  }, [shouldAnimate, greeting?.headline, animationRunId, onAnimationComplete]);

  return (
    <div
      className="w-full max-w-[720px] mx-auto text-center mb-5 sm:mb-7 md:mb-9 h-[248px] sm:h-[274px] shrink-0 flex flex-col justify-center"
      data-greeting-initialized={greetingInitialized ? "true" : "false"}
      data-greeting-animation-completed={greetingAnimationCompleted ? "true" : "false"}
      data-greeting-category={greeting?.category ?? "pending"}
      data-greeting-id={greeting?.id ?? ""}
    >
      <div className="w-full flex flex-col items-center gap-2.5 sm:gap-3.5">
        <div
          aria-hidden="true"
          className={`relative w-11 h-11 shrink-0 flex items-center justify-center mb-1 sm:mb-2 ${
            shouldAnimate ? "ragvion-greeting-accent" : ""
          }`}
        >
          <span
            aria-hidden="true"
            className={`pointer-events-none absolute -inset-2 rounded-full transition-opacity duration-500 ${
              shouldAnimate ? "opacity-100" : "opacity-0"
            }`}
            style={{
              background:
                "radial-gradient(circle, rgba(128,128,128,0.16) 0%, transparent 70%)",
            }}
          />
          <RagvionLogo showWordmark={false} size="xl" />
        </div>

        <div className="w-full min-w-0 max-w-[600px] mx-auto text-center">
          <h1
            className="font-display font-light text-[26px] sm:text-3xl md:text-[42px] leading-[1.3] tracking-[-0.02em] text-ink m-0 [overflow-wrap:break-word] [text-wrap:balance] select-text"
          >
            {!greetingInitialized || !greeting ? (
              "\u00A0"
            ) : shouldAnimate ? (
              words.map((token) => (
                <React.Fragment key={`${animationRunId}-${token.index}`}>
                  <span
                    className="ragvion-greeting-word"
                    style={{ animationDelay: `${token.delayMs}ms` }}
                  >
                    {token.word}
                  </span>
                  {token.trailingSpace ? " " : ""}
                </React.Fragment>
              ))
            ) : (
              greeting.headline
            )}
          </h1>
        </div>

        <p
          className={`text-[13.5px] sm:text-[15px] text-secondary font-sans max-w-[520px] mx-auto leading-relaxed m-0 select-text ${
            !greetingInitialized
              ? "opacity-0"
              : shouldAnimate
                ? "ragvion-greeting-subtext"
                : ""
          }`}
        >
          {greeting ? greeting.subtext : GREETING_SUBTITLE}
        </p>
      </div>
    </div>
  );
}

export const DynamicGreeting = React.memo(DynamicGreetingInner);
