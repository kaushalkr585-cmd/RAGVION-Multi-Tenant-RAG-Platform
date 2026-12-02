"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { MAX_SELECTION_CONTEXT_CHARS } from "@/lib/textSelection";

interface TextSelectionActionProps {
  onAsk: (selectedText: string) => void;
}

interface SelectionActionState {
  text: string;
  x: number;
  y: number;
  tooLong: boolean;
}

const IGNORED_SELECTION_TARGETS = [
  "input",
  "textarea",
  "select",
  "button",
  "a",
  "[role='button']",
  "[role='textbox']",
  "[contenteditable='true']",
  ".monaco-editor",
  ".CodeMirror",
  ".cm-editor",
  ".cm-content",
  "[data-selection-action-ignore]",
].join(",");

const CHAT_SELECTION_SCOPE = "[data-ask-selection-scope='chat-message']";

function isInteractiveSelection(node: Node | null): boolean {
  const element = node instanceof Element ? node : node?.parentElement;
  return Boolean(element?.closest(IGNORED_SELECTION_TARGETS));
}

function isChatMessageSelection(node: Node | null): boolean {
  const element = node instanceof Element ? node : node?.parentElement;
  return Boolean(element?.closest(CHAT_SELECTION_SCOPE));
}

export function TextSelectionAction({ onAsk }: TextSelectionActionProps) {
  const [action, setAction] = useState<SelectionActionState | null>(null);
  const actionRef = useRef<HTMLDivElement>(null);
  const animationFrameRef = useRef<number | null>(null);
  const dismissedTextRef = useRef("");

  const updateSelection = useCallback(() => {
    if (animationFrameRef.current !== null) {
      cancelAnimationFrame(animationFrameRef.current);
    }
    animationFrameRef.current = requestAnimationFrame(() => {
      animationFrameRef.current = null;
      const selection = window.getSelection();
      const text = selection?.toString() || "";
      if (
        !selection ||
        selection.isCollapsed ||
        !text.trim() ||
        !isChatMessageSelection(selection.anchorNode) ||
        !isChatMessageSelection(selection.focusNode) ||
        isInteractiveSelection(selection.anchorNode) ||
        isInteractiveSelection(selection.focusNode)
      ) {
        setAction(null);
        return;
      }
      if (text !== dismissedTextRef.current) dismissedTextRef.current = "";
      if (text === dismissedTextRef.current) {
        setAction(null);
        return;
      }

      const range = selection.getRangeAt(0);
      const rect = range.getBoundingClientRect();
      if (!rect.width && !rect.height) return;

      const visualViewport = window.visualViewport;
      const viewportTop = visualViewport?.offsetTop || 0;
      const viewportLeft = visualViewport?.offsetLeft || 0;
      const viewportBottom = viewportTop + (visualViewport?.height || window.innerHeight);
      const viewportRight = viewportLeft + (visualViewport?.width || window.innerWidth);
      const toolbarWidth = text.length > MAX_SELECTION_CONTEXT_CHARS ? 270 : 142;
      const toolbarHeight = text.length > MAX_SELECTION_CONTEXT_CHARS ? 56 : 38;
      const margin = 8;
      const x = Math.min(
        Math.max(rect.left + rect.width / 2 - toolbarWidth / 2, viewportLeft + margin),
        viewportRight - toolbarWidth - margin,
      );
      let y = rect.top - toolbarHeight - 10;
      if (y < viewportTop + margin) y = rect.bottom + 10;
      y = Math.min(Math.max(y, viewportTop + margin), viewportBottom - toolbarHeight - margin);

      const next = {
        text,
        x,
        y,
        tooLong: text.length > MAX_SELECTION_CONTEXT_CHARS,
      };
      setAction((current) =>
        current &&
        current.text === next.text &&
        current.x === next.x &&
        current.y === next.y &&
        current.tooLong === next.tooLong
          ? current
          : next,
      );
    });
  }, []);

  useEffect(() => {
    const dismissOutside = (event: PointerEvent) => {
      if (actionRef.current?.contains(event.target as Node)) return;
      if (action?.text) dismissedTextRef.current = action.text;
      setAction(null);
    };
    const dismissOnEscape = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      if (action?.text) dismissedTextRef.current = action.text;
      setAction(null);
    };
    const reposition = () => updateSelection();
    const visualViewport = window.visualViewport;

    document.addEventListener("selectionchange", updateSelection);
    document.addEventListener("pointerup", updateSelection);
    document.addEventListener("keyup", updateSelection);
    document.addEventListener("pointerdown", dismissOutside);
    window.addEventListener("scroll", reposition, true);
    window.addEventListener("resize", reposition);
    visualViewport?.addEventListener("resize", reposition);
    visualViewport?.addEventListener("scroll", reposition);
    document.addEventListener("keydown", dismissOnEscape);

    return () => {
      document.removeEventListener("selectionchange", updateSelection);
      document.removeEventListener("pointerup", updateSelection);
      document.removeEventListener("keyup", updateSelection);
      document.removeEventListener("pointerdown", dismissOutside);
      window.removeEventListener("scroll", reposition, true);
      window.removeEventListener("resize", reposition);
      visualViewport?.removeEventListener("resize", reposition);
      visualViewport?.removeEventListener("scroll", reposition);
      document.removeEventListener("keydown", dismissOnEscape);
      if (animationFrameRef.current !== null) cancelAnimationFrame(animationFrameRef.current);
    };
  }, [action?.text, updateSelection]);

  if (!action) return null;

  return (
    <div
      ref={actionRef}
      className="text-selection-action fixed z-[90]"
      style={{ left: action.x, top: action.y }}
      role="status"
    >
      {action.tooLong ? (
        <div className="text-selection-action__warning" role="alert">
          Selection is too long. Select up to {MAX_SELECTION_CONTEXT_CHARS.toLocaleString()} characters.
        </div>
      ) : (
        <button
          type="button"
          className="text-selection-action__button"
          aria-label="Ask Ragvion about selected text"
          onMouseDown={(event) => event.preventDefault()}
          onClick={() => {
            const selectedText = action.text;
            dismissedTextRef.current = selectedText;
            window.getSelection()?.removeAllRanges();
            setAction(null);
            onAsk(selectedText);
          }}
        >
          <span>Ask Ragvion</span>
        </button>
      )}
    </div>
  );
}
