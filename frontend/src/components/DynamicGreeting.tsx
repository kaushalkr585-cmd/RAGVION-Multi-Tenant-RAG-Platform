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
      className="w-full max-w-[720px] mx-auto text-center mb-2.5 sm:mb-4 md:mb-5 h-auto min-h-0 sm:h-[224px] shrink-0 flex flex-col justify-end pb-1 sm:pb-3"
      data-greeting-initialized={greetingInitialized ? "true" : "false"}
      data-greeting-animation-completed={greetingAnimationCompleted ? "true" : "false"}
      data-greeting-category={greeting?.category ?? "pending"}
      data-greeting-id={greeting?.id ?? ""}
    >
      <div className="w-full flex flex-col items-center gap-2 sm:gap-3.5">
        <div
          aria-hidden="true"
          className={`relative w-9 h-9 sm:w-11 sm:h-11 shrink-0 flex items-center justify-center mb-0.5 sm:mb-2 ${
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
                "radial-gradient(circle, var(--ambient-primary) 0%, transparent 72%)",
            }}
          />
          <RagvionLogo showWordmark={false} size="xl" />
        </div>

        <div className="w-full min-w-0 max-w-[620px] mx-auto text-center px-1">
          <h1
            className="font-display font-light text-[clamp(1.5rem,7.2vw,2rem)] sm:text-[34px] md:text-[44px] leading-[1.16] sm:leading-[1.22] tracking-[-0.022em] text-ink m-0 [overflow-wrap:break-word] [text-wrap:balance] select-text"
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
          className={`text-[13px] sm:text-[14.5px] text-secondary/90 font-sans max-w-[520px] mx-auto leading-[1.45] sm:leading-[1.6] tracking-[-0.005em] m-0 px-1 select-text ${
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
