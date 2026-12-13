"use client";

import React, { useEffect, useRef, useState } from "react";
import { Check, Copy, Pencil, RotateCcw } from "@/components/icons";
import { formatMessageTimestamp } from "@/lib/formatMessageTimestamp";

interface UserMessageProps {
  id: string;
  content: string;
  selectedContext?: string;
  createdAt?: string;
  isLoading?: boolean;
  onRetry?: () => void;
  onEdit?: (id: string, content: string) => Promise<void>;
}

export const UserMessage = React.memo(function UserMessage({
  id,
  content,
  selectedContext,
  createdAt,
  isLoading = false,
  onRetry,
  onEdit,
}: UserMessageProps) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(content);
  const [saving, setSaving] = useState(false);
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => setDraft(content), [content]);

  useEffect(() => {
    if (!editing || !textareaRef.current) return;
    const area = textareaRef.current;
    area.focus();
    area.setSelectionRange(area.value.length, area.value.length);
    area.style.height = "auto";
    area.style.height = `${area.scrollHeight}px`;
  }, [editing]);

  const cancel = () => {
    setDraft(content);
    setError(null);
    setEditing(false);
  };

  const save = async () => {
    const next = draft.trim();
    if (!next || next === content || !onEdit) {
      if (next === content) setEditing(false);
      return;
    }
    setSaving(true);
    setError(null);
    try {
      await onEdit(id, next);
      setEditing(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save this message. Try again.");
    } finally {
      setSaving(false);
    }
  };

  const copyMessage = async () => {
    try {
      await navigator.clipboard.writeText(content);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard access may be unavailable in an insecure or restricted context.
    }
  };

  return (
    <div className={`my-2 flex justify-end group ${editing ? "w-full" : ""}`}>
      <div className={`flex min-w-0 flex-col items-end ${editing ? "w-full sm:max-w-[86%]" : "w-fit max-w-[85%] sm:max-w-[78%]"}`}>
        <div className={`${editing ? "w-full" : "w-fit max-w-full"} px-4 py-3 rounded-2xl rounded-tr-xs bg-stone/90 dark:bg-[#232321] text-ink text-[14.5px] leading-relaxed shadow-2xs transition`}>
          {selectedContext && !editing && (
            <details className="mb-2.5 rounded-lg border border-[var(--border-subtle)] bg-black/[0.025] px-2.5 py-2 dark:bg-white/[0.035]">
              <summary className="cursor-pointer select-none text-[10px] font-semibold uppercase tracking-[0.1em] text-muted">
                Selected context
              </summary>
              <p className="m-0 mt-2 max-h-40 overflow-y-auto whitespace-pre-wrap break-words text-xs leading-relaxed text-secondary">
                {selectedContext}
              </p>
            </details>
          )}
          {editing ? (
            <>
              <textarea
                ref={textareaRef}
                value={draft}
                disabled={saving}
                rows={1}
                onChange={(event) => {
                  setDraft(event.target.value);
                  event.currentTarget.style.height = "auto";
                  event.currentTarget.style.height = `${event.currentTarget.scrollHeight}px`;
                }}
                onKeyDown={(event) => {
                  if (event.key === "Escape") { event.preventDefault(); cancel(); }
                  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) { event.preventDefault(); void save(); }
                }}
                className="w-full min-h-8 resize-none overflow-hidden bg-transparent font-sans text-[14.5px] leading-relaxed text-ink outline-none"
                aria-label="Edit your message"
              />
              {error && <p role="alert" className="mt-2 text-xs text-red-600 dark:text-red-400">{error}</p>}
              <div className="mt-2 flex items-center justify-between gap-3">
                <span className="text-[11px] text-muted">Ctrl + Enter to save · Esc to cancel</span>
                <div className="flex items-center gap-1.5">
                  <button type="button" onClick={cancel} disabled={saving} className="ragvion-btn h-7 px-2 rounded-md text-xs text-secondary hover:bg-black/5 dark:hover:bg-white/5 disabled:opacity-50 cursor-pointer">Cancel</button>
                  <button type="button" onClick={() => void save()} disabled={saving || !draft.trim()} className="ragvion-btn h-7 px-2.5 rounded-md bg-obsidian text-alabaster text-xs inline-flex items-center gap-1 disabled:opacity-50 cursor-pointer"><Check className="w-3.5 h-3.5" />{saving ? "Saving…" : "Save"}</button>
                </div>
              </div>
            </>
          ) : (
            <p data-ask-selection-scope="chat-message" className="m-0 whitespace-pre-wrap break-words select-text">{content}</p>
          )}
        </div>
        <div className="mt-1 flex w-full min-w-0 items-center justify-between gap-2 text-[11px] transition-opacity duration-150 opacity-100 sm:opacity-0 sm:group-hover:opacity-100 focus-within:opacity-100">
          <time dateTime={createdAt} className="min-w-0 truncate font-mono text-[10.5px] text-muted/75">
            {formatMessageTimestamp(createdAt)}
          </time>
          {!editing && (
            <div className="flex shrink-0 items-center gap-0.5">
              {onRetry && (
                <button
                  type="button"
                  onClick={onRetry}
                  disabled={isLoading}
                  aria-label="Retry this prompt"
                  title="Retry"
                  className="ragvion-btn inline-flex h-8 w-8 items-center justify-center rounded-lg text-muted hover:bg-black/[0.05] hover:text-ink dark:hover:bg-white/[0.08] disabled:cursor-not-allowed disabled:opacity-40 cursor-pointer"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                </button>
              )}
              {onEdit && (
                <button
                  type="button"
                  onClick={() => { setDraft(content); setEditing(true); }}
                  disabled={isLoading}
                  aria-label="Edit message"
                  title="Edit"
                  className="ragvion-btn inline-flex h-8 w-8 items-center justify-center rounded-lg text-muted hover:bg-black/[0.05] hover:text-ink dark:hover:bg-white/[0.08] disabled:cursor-not-allowed disabled:opacity-40 cursor-pointer"
                >
                  <Pencil className="h-3.5 w-3.5" />
                </button>
              )}
              <button
                type="button"
                onClick={() => void copyMessage()}
                aria-label={copied ? "Message copied" : "Copy message"}
                title={copied ? "Copied" : "Copy"}
                className="ragvion-btn inline-flex h-8 w-8 items-center justify-center rounded-lg text-muted hover:bg-black/[0.05] hover:text-ink dark:hover:bg-white/[0.08] cursor-pointer"
              >
                {copied ? <Check className="h-3.5 w-3.5 ragvion-success-pop" /> : <Copy className="h-3.5 w-3.5" />}
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}, (previous, next) =>
  previous.id === next.id &&
  previous.content === next.content &&
  previous.selectedContext === next.selectedContext &&
  previous.createdAt === next.createdAt &&
  previous.isLoading === next.isLoading
);
