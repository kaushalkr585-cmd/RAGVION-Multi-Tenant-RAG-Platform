"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { Loader2, MessageSquare, Search, X } from "@/components/icons";
import { ChatSession } from "@/lib/types";
import { useAnimatedPresence } from "@/lib/motion";

interface SearchConversationsModalProps {
  isOpen: boolean;
  onClose: () => void;
  sessions: ChatSession[];
  activeSessionId: string;
  searchQuery: string;
  isSearching?: boolean;
  onSearchChange: (q: string) => void;
  onSelectSession: (id: string) => void;
  onNewChat: () => void;
}

function formatConversationDate(iso?: string): string {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  const sameYear = d.getFullYear() === new Date().getFullYear();
  return d.toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    ...(sameYear ? {} : { year: "numeric" }),
  });
}

export function SearchConversationsModal({
  isOpen,
  onClose,
  sessions,
  activeSessionId,
  searchQuery,
  isSearching = false,
  onSearchChange,
  onSelectSession,
  onNewChat,
}: SearchConversationsModalProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const rowRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const [localQuery, setLocalQuery] = useState(searchQuery);
  const [selectedIndex, setSelectedIndex] = useState(0);
  const { shouldRender, isClosing } = useAnimatedPresence(isOpen, 160);

  useEffect(() => {
    setLocalQuery(searchQuery);
  }, [searchQuery]);

  const filtered = useMemo(() => {
    const q = localQuery.trim().toLowerCase();
    const list = q
      ? sessions.filter((s) => (s.title || "").toLowerCase().includes(q))
      : sessions;
    return [...list].sort(
      (a, b) => new Date(b.updatedAt || 0).getTime() - new Date(a.updatedAt || 0).getTime()
    );
  }, [sessions, localQuery]);

  // Reset active highlight when opening or when search query changes
  useEffect(() => {
    if (!isOpen) return;
    setSelectedIndex(0);
  }, [isOpen, localQuery]);

  // Clamp selectedIndex if filtered length shrinks
  useEffect(() => {
    if (filtered.length === 0) {
      setSelectedIndex(0);
    } else if (selectedIndex >= filtered.length) {
      setSelectedIndex(filtered.length - 1);
    }
  }, [filtered.length, selectedIndex]);

  // Focus input & attach modal keyboard navigation
  useEffect(() => {
    if (!isOpen) return;
    const focusTimer = setTimeout(() => inputRef.current?.focus(), 15);

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
        return;
      }
      if (filtered.length === 0) return;

      if (e.key === "ArrowDown") {
        e.preventDefault();
        setSelectedIndex((prev) => {
          const next = (prev + 1) % filtered.length;
          rowRefs.current[next]?.scrollIntoView({ block: "nearest" });
          return next;
        });
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        setSelectedIndex((prev) => {
          const next = (prev - 1 + filtered.length) % filtered.length;
          rowRefs.current[next]?.scrollIntoView({ block: "nearest" });
          return next;
        });
      } else if (e.key === "Enter" && !e.isComposing) {
        const chosen = filtered[selectedIndex];
        if (chosen) {
          e.preventDefault();
          onSelectSession(chosen.id);
          onClose();
        }
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => {
      clearTimeout(focusTimer);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [isOpen, filtered, selectedIndex, onClose, onSelectSession]);

  if (!shouldRender) return null;

  const trimmedQuery = localQuery.trim();

  return (
    <div
      className={`fixed inset-0 z-50 flex items-start justify-center pt-[10vh] sm:pt-[13vh] px-3 sm:px-4 pb-[max(1rem,env(safe-area-inset-bottom))] bg-black/45 ${
        isClosing ? "ragvion-backdrop-exit" : "ragvion-backdrop-enter"
      }`}
      role="dialog"
      aria-modal="true"
      aria-label="Search conversations"
      onClick={onClose}
    >
      <div
        className={`w-full max-w-[580px] rounded-[16px] bg-paper border border-[var(--border-subtle)] shadow-[0_18px_50px_-12px_rgba(0,0,0,0.28)] dark:shadow-[0_22px_56px_-12px_rgba(0,0,0,0.65)] overflow-hidden flex flex-col font-sans ${
          isClosing ? "ragvion-modal-exit" : "ragvion-modal-enter"
        }`}
        onClick={(e) => e.stopPropagation()}
      >
        {/* Fixed Search Input Bar */}
        <div className="shrink-0 h-14 px-4 sm:px-5 flex items-center gap-3 border-b border-[var(--border-subtle)] transition-colors duration-150 focus-within:border-ink/25">
          <Search className="w-[17px] h-[17px] text-muted shrink-0" />
          <input
            ref={inputRef}
            type="text"
            value={localQuery}
            onChange={(e) => {
              const next = e.target.value;
              setLocalQuery(next);
              onSearchChange(next);
            }}
            placeholder="Search conversations..."
            aria-label="Search conversations"
            className="flex-1 min-w-0 bg-transparent border-0 outline-none text-[14.5px] font-normal text-ink placeholder:text-muted leading-none"
          />
          {localQuery && (
            <button
              type="button"
              onClick={() => {
                setLocalQuery("");
                onSearchChange("");
                inputRef.current?.focus();
              }}
              aria-label="Clear search"
              className="w-7 h-7 rounded-md flex items-center justify-center text-muted hover:text-ink hover:bg-[var(--surface-hover)] transition-colors cursor-pointer shrink-0"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
          <button
            type="button"
            onClick={onClose}
            aria-label="Close search modal"
            className="shrink-0 h-6 px-2 rounded-md border border-[var(--border-subtle)] bg-alabaster/70 text-[11px] font-sans font-medium tracking-wide text-muted hover:text-ink hover:bg-[var(--surface-hover)] transition-colors cursor-pointer inline-flex items-center"
          >
            ESC
          </button>
        </div>

        {/* Fixed Section Label Row */}
        <div className="shrink-0 px-4 sm:px-5 pt-3 pb-1.5 flex items-center justify-between gap-2">
          <span className="text-[11.5px] font-medium text-muted tracking-[0.01em]">
            {trimmedQuery ? "Matching conversations" : "Recent conversations"}
          </span>
          {isSearching && (
            <span className="inline-flex items-center gap-1.5 text-[11px] text-muted">
              <Loader2 className="w-3 h-3 animate-spin" />
              <span>Searching</span>
            </span>
          )}
        </div>

        {/* Independently Scrollable Results Container (fixed dimensions prevent layout shifts) */}
        <div
          role="listbox"
          aria-label="Conversation results"
          className="h-[344px] sm:h-[372px] max-h-[56dvh] overflow-y-auto overscroll-contain px-2 pb-2.5 ragvion-scrollbar"
        >
          {filtered.length === 0 ? (
            <div className="h-full flex flex-col items-center justify-center px-6 text-center gap-2.5">
              {isSearching ? (
                <>
                  <Loader2 className="w-4 h-4 text-muted animate-spin" />
                  <p className="text-[13.5px] text-muted m-0">Searching conversations...</p>
                </>
              ) : (
                <>
                  <p className="text-[13.5px] text-muted m-0 max-w-[340px]">
                    {trimmedQuery
                      ? `No conversations matching "${trimmedQuery}".`
                      : "No conversations in history yet."}
                  </p>
                  <button
                    type="button"
                    onClick={() => {
                      onNewChat();
                      onClose();
                    }}
                    className="h-8 px-3 rounded-lg text-[12.5px] font-medium text-ink hover:bg-[var(--surface-hover)] transition-colors cursor-pointer"
                  >
                    Start a new chat
                  </button>
                </>
              )}
            </div>
          ) : (
            <div className="space-y-0.5">
              {filtered.map((s, idx) => {
                const isSelected = idx === selectedIndex;
                const isCurrent = s.id === activeSessionId;
                const dateLabel = formatConversationDate(s.updatedAt);

                return (
                  <button
                    key={s.id}
                    ref={(el) => {
                      rowRefs.current[idx] = el;
                    }}
                    type="button"
                    role="option"
                    aria-selected={isSelected}
                    onMouseEnter={() => setSelectedIndex(idx)}
                    onClick={() => {
                      onSelectSession(s.id);
                      onClose();
                    }}
                    className={`w-full h-[46px] px-3 rounded-[10px] flex items-center justify-between gap-4 text-left transition-colors duration-150 cursor-pointer ${
                      isSelected
                        ? "bg-[var(--surface-stone)] text-ink"
                        : isCurrent
                        ? "bg-[var(--surface-hover)]/60 text-ink"
                        : "text-ink/90 hover:bg-[var(--surface-hover)]"
                    }`}
                  >
                    <span className="flex items-center gap-3 flex-1 min-w-0">
                      <MessageSquare className="w-4 h-4 text-muted shrink-0" />
                      <span
                        className={`text-[13.5px] truncate flex-1 min-w-0 ${
                          isSelected || isCurrent ? "font-medium text-ink" : "font-normal text-ink/90"
                        }`}
                      >
                        {s.title || "Untitled conversation"}
                      </span>
                    </span>
                    {dateLabel && (
                      <span className="text-[12px] font-normal text-muted shrink-0 tabular-nums whitespace-nowrap">
                        {dateLabel}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
