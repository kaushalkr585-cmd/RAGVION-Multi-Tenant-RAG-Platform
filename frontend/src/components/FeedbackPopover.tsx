"use client";

import { type CSSProperties, type RefObject, useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

const FEEDBACK_REASONS = [
  "Incorrect answer",
  "Irrelevant response",
  "Incomplete answer",
  "Poor explanation",
  "Outdated information",
  "Hallucinated information",
  "Other",
];

interface FeedbackPopoverProps {
  open: boolean;
  id: string;
  anchorRef: RefObject<HTMLButtonElement>;
  reason: string;
  comment: string;
  submitting: boolean;
  error: string;
  onReasonChange: (reason: string) => void;
  onCommentChange: (comment: string) => void;
  onClose: () => void;
  onSubmit: () => void;
}

export function FeedbackPopover({
  open,
  id,
  anchorRef,
  reason,
  comment,
  submitting,
  error,
  onReasonChange,
  onCommentChange,
  onClose,
  onSubmit,
}: FeedbackPopoverProps) {
  const popoverRef = useRef<HTMLDivElement>(null);
  const firstReasonRef = useRef<HTMLInputElement>(null);
  const [isMobile, setIsMobile] = useState(false);
  const [position, setPosition] = useState<CSSProperties>({ opacity: 0 });

  useLayoutEffect(() => {
    if (!open) return;
    const updatePosition = () => {
      const mobile = window.matchMedia("(max-width: 639px)").matches;
      setIsMobile(mobile);
      const panel = popoverRef.current;
      const anchor = anchorRef.current;
      if (!panel || !anchor) return;

      if (mobile) {
        setPosition({
          position: "fixed",
          left: 12,
          right: 12,
          bottom: "calc(env(safe-area-inset-bottom, 0px) + 12px)",
          maxHeight: "min(78dvh, 560px)",
          opacity: 1,
        });
        return;
      }

      const rect = anchor.getBoundingClientRect();
      const bounds = panel.getBoundingClientRect();
      const width = Math.min(360, window.innerWidth - 24);
      const left = Math.max(12, Math.min(rect.right - width, window.innerWidth - width - 12));
      const above = rect.top - bounds.height - 10;
      const below = rect.bottom + 10;
      const top = above >= 12
        ? above
        : Math.min(below, window.innerHeight - bounds.height - 12);
      setPosition({
        position: "fixed",
        left,
        top: Math.max(12, top),
        width,
        maxHeight: "min(78vh, 560px)",
        opacity: 1,
      });
    };

    updatePosition();
    const frame = requestAnimationFrame(updatePosition);
    window.addEventListener("resize", updatePosition);
    window.addEventListener("scroll", updatePosition, true);
    window.visualViewport?.addEventListener("resize", updatePosition);
    window.visualViewport?.addEventListener("scroll", updatePosition);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("resize", updatePosition);
      window.removeEventListener("scroll", updatePosition, true);
      window.visualViewport?.removeEventListener("resize", updatePosition);
      window.visualViewport?.removeEventListener("scroll", updatePosition);
    };
  }, [open, anchorRef, reason, comment, error, isMobile]);

  useEffect(() => {
    if (!open) return;
    firstReasonRef.current?.focus({ preventScroll: true });

    const onPointerDown = (event: PointerEvent) => {
      const target = event.target as Node;
      if (popoverRef.current?.contains(target) || anchorRef.current?.contains(target)) return;
      onClose();
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.preventDefault();
      onClose();
      anchorRef.current?.focus({ preventScroll: true });
    };
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open, onClose, anchorRef]);

  if (!open || typeof document === "undefined") return null;

  return createPortal(
    <>
      {isMobile && <button type="button" className="feedback-sheet-backdrop" aria-label="Close feedback" onClick={onClose} />}
      <div
        ref={popoverRef}
        id={`feedback-popover-${id}`}
        style={position}
        role="dialog"
        aria-modal={isMobile}
        aria-labelledby={`feedback-popover-title-${id}`}
        className={`feedback-popover ragvion-scrollbar z-[100] overflow-y-auto rounded-2xl border border-black/[0.09] bg-paper p-4 text-ink shadow-[0_18px_55px_rgba(0,0,0,0.22)] dark:border-white/[0.12] dark:bg-[#20211f] ${isMobile ? "feedback-popover--sheet" : "feedback-popover--anchored"}`}
      >
        <h2 id={`feedback-popover-title-${id}`} className="m-0 text-[15px] font-semibold tracking-[-0.01em]">What went wrong?</h2>
        <p className="mb-3 mt-1 text-xs text-muted">Your feedback helps me improve Ragvion.</p>
        <fieldset className="m-0 min-w-0 border-0 p-0">
          <legend className="sr-only">Choose a reason</legend>
          <div className="grid grid-cols-2 gap-1.5">
            {FEEDBACK_REASONS.map((item, index) => (
              <label
                key={item}
                className={`ragvion-btn flex min-h-9 cursor-pointer items-center gap-2 rounded-lg border px-2.5 py-1.5 text-xs focus-within:ring-2 focus-within:ring-ink/30 ${
                  reason === item
                    ? "border-ink/30 bg-stone/70 text-ink dark:bg-white/[0.1]"
                    : "border-black/[0.07] text-secondary hover:bg-black/[0.035] dark:border-white/[0.08] dark:hover:bg-white/[0.04]"
                }`}
              >
                <input
                  ref={index === 0 ? firstReasonRef : undefined}
                  className="accent-ink"
                  type="radio"
                  name={`feedback-reason-${id}`}
                  value={item}
                  checked={reason === item}
                  onChange={() => onReasonChange(item)}
                />
                <span>{item}</span>
              </label>
            ))}
          </div>
        </fieldset>
        <label htmlFor={`feedback-comment-${id}`} className="mb-1.5 mt-3 block text-xs font-medium text-secondary">
          Additional comments <span className="font-normal text-muted">(optional)</span>
        </label>
        <textarea
          id={`feedback-comment-${id}`}
          value={comment}
          onChange={(event) => onCommentChange(event.target.value)}
          maxLength={2000}
          rows={2}
          className="w-full resize-y rounded-lg border border-black/10 bg-transparent px-3 py-2 text-sm text-ink placeholder:text-muted/70 focus:outline-none focus:ring-2 focus:ring-ink/20 dark:border-white/10"
          placeholder="Share a little more context"
        />
        {error && <p role="alert" className="mb-0 mt-2 text-xs text-red-600 dark:text-red-400">{error}</p>}
        <div className="mt-3 flex justify-end gap-2">
          <button type="button" disabled={submitting} onClick={onClose} className="ragvion-btn min-h-9 rounded-lg px-3 text-xs text-muted hover:bg-black/[0.05] disabled:opacity-50 dark:hover:bg-white/[0.06] cursor-pointer">
            Cancel
          </button>
          <button type="button" disabled={submitting} onClick={onSubmit} className="ragvion-btn inline-flex min-h-9 items-center gap-2 rounded-lg bg-obsidian px-3 text-xs font-medium text-alabaster disabled:opacity-60 cursor-pointer">
            {submitting && <span className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-current border-r-transparent" />}
            {submitting ? "Submitting…" : "Submit feedback"}
          </button>
        </div>
      </div>
    </>,
    document.body,
  );
}
