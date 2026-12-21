"use client";

import React, { useEffect, useRef, useState } from "react";
import { Check, Copy, RefreshCw, X } from "@/components/icons";
import { editDocumentWithAI } from "@/lib/api";
import type { DocumentEditAction, ResponseContentType } from "@/lib/types";

export interface EditorDraftState {
  messageId: string;
  title: string;
  content: string;
  originalContent: string;
  contentType: ResponseContentType;
  updatedAt: number;
}

const EDITOR_STORAGE_PREFIX = "ragvion_editor_draft_v1:";

export function loadEditorDraft(messageId: string): EditorDraftState | null {
  if (typeof window === "undefined" || !messageId) return null;
  try {
    const raw = window.localStorage.getItem(`${EDITOR_STORAGE_PREFIX}${messageId}`);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<EditorDraftState>;
    if (typeof parsed.content !== "string" || typeof parsed.title !== "string") return null;
    return {
      messageId,
      title: parsed.title,
      content: parsed.content,
      originalContent:
        typeof parsed.originalContent === "string" ? parsed.originalContent : parsed.content,
      contentType: parsed.contentType || "report",
      updatedAt: typeof parsed.updatedAt === "number" ? parsed.updatedAt : Date.now(),
    };
  } catch {
    return null;
  }
}

export function saveEditorDraft(draft: EditorDraftState): boolean {
  if (typeof window === "undefined" || !draft.messageId) return false;
  try {
    window.localStorage.setItem(
      `${EDITOR_STORAGE_PREFIX}${draft.messageId}`,
      JSON.stringify(draft)
    );
    return true;
  } catch {
    return false;
  }
}

const AI_QUICK_ACTIONS: { action: DocumentEditAction; label: string; tone?: string }[] = [
  { action: "improve_writing", label: "Improve writing" },
  { action: "make_shorter", label: "Make shorter" },
  { action: "make_longer", label: "Make longer" },
  { action: "fix_grammar", label: "Fix grammar" },
  { action: "simplify_language", label: "Simplify" },
  { action: "make_more_professional", label: "More professional" },
  { action: "change_tone", label: "Warmer tone", tone: "warm, polite, and approachable" },
];

interface DocumentEditorPanelProps {
  draft: EditorDraftState;
  isGuest?: boolean;
  onChangeDraft: (updated: EditorDraftState) => void;
  onClose: () => void;
}

export function DocumentEditorPanel({
  draft,
  isGuest = false,
  onChangeDraft,
  onClose,
}: DocumentEditorPanelProps) {
  const [title, setTitle] = useState(draft.title);
  const [content, setContent] = useState(draft.content);
  const [undoStack, setUndoStack] = useState<string[]>([]);
  const [redoStack, setRedoStack] = useState<string[]>([]);
  const [saveState, setSaveState] = useState<"saved" | "saving" | "unsaved">("saved");
  const [copied, setCopied] = useState(false);
  const [aiBusy, setAiBusy] = useState(false);
  const [aiError, setAiError] = useState<string | null>(null);
  const [customInstruction, setCustomInstruction] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const saveTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const lastDraftIdRef = useRef(draft.messageId);

  // Sync cleanly when switching to a different message's document
  useEffect(() => {
    if (lastDraftIdRef.current !== draft.messageId) {
      lastDraftIdRef.current = draft.messageId;
      setTitle(draft.title);
      setContent(draft.content);
      setUndoStack([]);
      setRedoStack([]);
      setSaveState("saved");
      setAiError(null);
      setCustomInstruction("");
    }
  }, [draft.messageId, draft.title, draft.content]);

  // Persist edits independently of the original conversation message
  useEffect(() => {
    if (saveTimerRef.current) clearTimeout(saveTimerRef.current);
    setSaveState("saving");
    saveTimerRef.current = setTimeout(() => {
      const next: EditorDraftState = {
        ...draft,
        title,
        content,
        updatedAt: Date.now(),
      };
      const ok = saveEditorDraft(next);
      onChangeDraft(next);
      setSaveState(ok ? "saved" : "unsaved");
    }, 350);
    return () => {
      if (saveTimerRef.current) clearTimeout(saveTimerRef.current);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [title, content, draft.messageId]);

  const commitContent = (nextContent: string) => {
    if (nextContent === content) return;
    setUndoStack((prev) => [...prev.slice(-39), content]);
    setRedoStack([]);
    setContent(nextContent);
  };

  const handleUndo = () => {
    if (undoStack.length === 0) return;
    const prev = undoStack[undoStack.length - 1];
    setUndoStack((s) => s.slice(0, -1));
    setRedoStack((r) => [...r, content]);
    setContent(prev);
  };

  const handleRedo = () => {
    if (redoStack.length === 0) return;
    const next = redoStack[redoStack.length - 1];
    setRedoStack((r) => r.slice(0, -1));
    setUndoStack((u) => [...u, content]);
    setContent(next);
  };

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // Clipboard fallback ignored
    }
  };

  const handleAiEdit = async (
    action: DocumentEditAction,
    opts?: { instruction?: string; tone?: string }
  ) => {
    if (aiBusy) return;
    if (isGuest) {
      setAiError("Sign in to use AI editing inside the editor.");
      return;
    }
    setAiBusy(true);
    setAiError(null);
    const el = textareaRef.current;
    const selectedText =
      el && el.selectionEnd > el.selectionStart
        ? content.slice(el.selectionStart, el.selectionEnd)
        : undefined;
    try {
      const res = await editDocumentWithAI({
        content,
        action,
        title,
        instruction: opts?.instruction,
        tone: opts?.tone,
        selected_text: selectedText,
      });
      if (res.content && res.content.trim()) {
        commitContent(res.content.trim());
        if (action === "custom") setCustomInstruction("");
      }
    } catch (err) {
      setAiError(err instanceof Error ? err.message : "AI edit failed. Please try again.");
    } finally {
      setAiBusy(false);
    }
  };

  return (
    <aside
      data-document-editor="true"
      aria-label="Document Editor"
      className="fixed inset-0 z-40 flex flex-col bg-alabaster text-ink lg:static lg:inset-auto lg:z-auto lg:h-full lg:w-[46%] lg:min-w-[360px] lg:max-w-[580px] lg:shrink-0 lg:border-l lg:border-[var(--border-subtle)]"
    >
      {/* Top Toolbar */}
      <header className="flex shrink-0 items-center justify-between gap-2 border-b border-[var(--border-subtle)] px-4 py-3 min-w-0">
        <div className="min-w-0 flex-1">
          <input
            type="text"
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            aria-label="Document title"
            placeholder="Document title"
            className="w-full min-w-0 bg-transparent text-[14.5px] font-semibold tracking-[-0.01em] text-ink outline-none placeholder:text-muted/70"
          />
          <div className="mt-0.5 flex items-center gap-2 text-[11px] text-muted">
            <span>
              {saveState === "saving"
                ? "Saving…"
                : saveState === "saved"
                  ? "Saved locally"
                  : "Unsaved changes"}
            </span>
            {undoStack.length > 0 && (
              <>
                <span aria-hidden="true">·</span>
                <button
                  type="button"
                  onClick={() => commitContent(draft.originalContent)}
                  className="hover:text-ink transition cursor-pointer"
                >
                  Restore original
                </button>
              </>
            )}
          </div>
        </div>
        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={handleUndo}
            disabled={undoStack.length === 0}
            className="ragvion-btn h-8 px-2 rounded-lg text-[11.5px] text-muted hover:text-ink hover:bg-[var(--surface-hover)] disabled:opacity-35 cursor-pointer"
            title="Undo"
          >
            Undo
          </button>
          <button
            type="button"
            onClick={handleRedo}
            disabled={redoStack.length === 0}
            className="ragvion-btn h-8 px-2 rounded-lg text-[11.5px] text-muted hover:text-ink hover:bg-[var(--surface-hover)] disabled:opacity-35 cursor-pointer"
            title="Redo"
          >
            Redo
          </button>
          <button
            type="button"
            onClick={handleCopy}
            className="ragvion-btn inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] px-2.5 text-[11.5px] font-medium text-ink/90 hover:bg-[var(--surface-hover)] cursor-pointer"
            title="Copy document"
          >
            {copied ? (
              <>
                <Check className="w-3.5 h-3.5 text-emerald-500" />
                <span>Copied</span>
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5" />
                <span>Copy</span>
              </>
            )}
          </button>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close editor"
            className="ragvion-btn inline-flex h-8 w-8 items-center justify-center rounded-lg text-muted hover:text-ink hover:bg-[var(--surface-hover)] cursor-pointer"
            title="Close editor"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      </header>

      {/* Editable Document Surface */}
      <div className="flex-1 min-h-0 overflow-y-auto px-4 sm:px-6 py-5">
        <textarea
          ref={textareaRef}
          value={content}
          onChange={(e) => commitContent(e.target.value)}
          aria-label="Editable document body"
          placeholder="Start editing…"
          onKeyDown={(e) => {
            if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
              e.preventDefault();
              if (e.shiftKey) handleRedo();
              else handleUndo();
            }
          }}
          className="h-full min-h-[340px] w-full resize-none bg-transparent font-sans text-[15px] leading-[1.72] text-ink outline-none whitespace-pre-wrap [overflow-wrap:anywhere]"
        />
      </div>

      {/* AI Editing Controls */}
      <footer className="shrink-0 border-t border-[var(--border-subtle)] bg-paper/60 dark:bg-white/[0.02] px-4 pt-3 pb-[max(0.85rem,env(safe-area-inset-bottom))] space-y-2.5">
        <div className="flex flex-wrap gap-1.5">
          {AI_QUICK_ACTIONS.map((item) => (
            <button
              key={item.label}
              type="button"
              disabled={aiBusy}
              onClick={() => void handleAiEdit(item.action, { tone: item.tone })}
              className="ragvion-btn rounded-full border border-black/[0.09] dark:border-white/[0.1] bg-alabaster px-2.5 py-1 text-[11.5px] font-medium text-ink/80 hover:text-ink hover:border-black/25 dark:hover:border-white/25 disabled:opacity-45 cursor-pointer"
            >
              {item.label}
            </button>
          ))}
        </div>

        <form
          className="flex items-center gap-2 min-w-0"
          onSubmit={(e) => {
            e.preventDefault();
            const q = customInstruction.trim();
            if (!q) return;
            void handleAiEdit("custom", { instruction: q });
          }}
        >
          <input
            type="text"
            value={customInstruction}
            onChange={(e) => setCustomInstruction(e.target.value)}
            disabled={aiBusy}
            placeholder={
              aiBusy ? "Applying AI edit…" : "Ask AI to revise this document…"
            }
            aria-label="Custom AI editing instruction"
            className="flex-1 min-w-0 rounded-lg border border-[var(--border-subtle)] bg-alabaster px-3 py-1.5 text-[13px] text-ink outline-none placeholder:text-muted/75 focus:border-ink/35"
          />
          <button
            type="submit"
            disabled={aiBusy || !customInstruction.trim()}
            className="ragvion-btn inline-flex h-8 shrink-0 items-center gap-1.5 rounded-lg bg-obsidian px-3 text-[12px] font-medium text-alabaster disabled:opacity-40 cursor-pointer"
          >
            {aiBusy ? (
              <RefreshCw className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <span>Apply</span>
            )}
          </button>
        </form>

        {aiError && (
          <p className="text-[11.5px] text-rose-500 m-0" role="alert">
            {aiError}
          </p>
        )}
      </footer>
    </aside>
  );
}
