"use client";

import React, { useRef, useState, useEffect, useCallback } from "react";
import {
  ArrowUp,
  FileCheck2,
  Paperclip,
  Plus,
  SlidersHorizontal,
  Loader2,
} from "@/components/icons";
import { KnowledgeMode, ManagedDocument, QueryMode, RetrievalStrategy } from "@/lib/types";
import { FannedDocumentCards } from "./FannedDocumentCards";
import { GoogleDriveIcon } from "./GoogleDriveIcon";
import { GitHubMark } from "./GitHubConnectorCard";
import { NotionMark } from "./NotionConnectorCard";
import { GlobeMark } from "./WebKnowledgeImportCard";

interface PromptCapsuleProps {
  query: string;
  onChangeQuery: (val: string) => void;
  placeholder?: string;
  onSubmit: () => void;
  onStop?: () => void;
  isLoading?: boolean;
  selectedFiles: ManagedDocument[];
  onOpenVault: () => void;
  onOpenGoogleDrive: () => void;
  onOpenGitHub?: () => void;
  onOpenNotion?: () => void;
  onOpenWebCrawler?: () => void;
  onUploadLocalFiles: (files: FileList | File[]) => Promise<void>;
  onToggleFile?: (id: string) => void;
  onSelectDocument?: (doc: ManagedDocument) => void;
  strategy: RetrievalStrategy;
  onChangeStrategy: (s: RetrievalStrategy) => void;
  queryMode: QueryMode;
  onChangeQueryMode: (q: QueryMode) => void;
  knowledgeMode: KnowledgeMode;
  onChangeKnowledgeMode: (m: KnowledgeMode) => void;
  topK: number;
  onChangeTopK: (k: number) => void;
  compact?: boolean;
  documentsLoading?: boolean;
}

export function PromptCapsule({
  query,
  onChangeQuery,
  placeholder,
  onSubmit,
  onStop,
  isLoading = false,
  selectedFiles,
  onOpenVault,
  onOpenGoogleDrive,
  onOpenGitHub,
  onOpenNotion,
  onOpenWebCrawler,
  onUploadLocalFiles,
  onToggleFile,
  onSelectDocument,
  strategy,
  onChangeStrategy,
  queryMode,
  onChangeQueryMode,
  knowledgeMode,
  onChangeKnowledgeMode,
  topK,
  onChangeTopK,
  compact = false,
  documentsLoading = false,
}: PromptCapsuleProps) {
  const MAX_TEXTAREA_HEIGHT = 200;
  const [showTune, setShowTune] = useState(false);
  const [tunePlacement, setTunePlacement] = useState<"top" | "bottom">("top");
  const [showAttachMenu, setShowAttachMenu] = useState(false);
  const [menuPlacement, setMenuPlacement] = useState<"top" | "bottom">("top");
  const [uploading, setUploading] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const attachMenuRef = useRef<HTMLDivElement>(null);
  const attachTriggerRef = useRef<HTMLButtonElement>(null);
  const menuItemRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const tunePanelRef = useRef<HTMLDivElement>(null);
  const tuneTriggerRef = useRef<HTMLButtonElement>(null);
  const tuneSummaryTriggerRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!showTune) return;
    const onPointerDown = (e: MouseEvent | TouchEvent) => {
      const target = e.target as Node | null;
      if (!target) return;
      if (
        tunePanelRef.current?.contains(target) ||
        tuneTriggerRef.current?.contains(target) ||
        tuneSummaryTriggerRef.current?.contains(target)
      ) {
        return;
      }
      setShowTune(false);
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        setShowTune(false);
        window.requestAnimationFrame(() => tuneTriggerRef.current?.focus());
      }
    };
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("touchstart", onPointerDown, { passive: true });
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("touchstart", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [showTune]);

  const closeAttachMenu = useCallback((restoreFocus = false) => {
    setShowAttachMenu(false);
    if (restoreFocus) {
      window.requestAnimationFrame(() => attachTriggerRef.current?.focus());
    }
  }, []);

  const toggleTunePanel = useCallback(
    (triggerEl: HTMLButtonElement | null) => {
      setShowAttachMenu(false);
      setShowTune((prev) => {
        const next = !prev;
        if (next && triggerEl && typeof window !== "undefined") {
          const rect = triggerEl.getBoundingClientRect();
          const estimatedHeight = 220;
          const spaceBelow = window.innerHeight - rect.bottom;
          const spaceAbove = rect.top;
          if (compact) {
            setTunePlacement(spaceAbove >= estimatedHeight || spaceAbove >= spaceBelow ? "top" : "bottom");
          } else {
            setTunePlacement(spaceBelow >= estimatedHeight ? "bottom" : "top");
          }
        }
        return next;
      });
    },
    [compact]
  );

  const toggleAttachMenu = useCallback(() => {
    setShowAttachMenu((prev) => {
      const next = !prev;
      if (next) {
        setShowTune(false);
      }
      if (next && attachTriggerRef.current && typeof window !== "undefined") {
        const rect = attachTriggerRef.current.getBoundingClientRect();
        const estimatedMenuHeight = 252;
        const spaceBelow = window.innerHeight - rect.bottom;
        const spaceAbove = rect.top;
        // Prefer above on compact/bottom-anchored composers, flip below if more room underneath
        if (compact) {
          setMenuPlacement(spaceAbove >= estimatedMenuHeight || spaceAbove >= spaceBelow ? "top" : "bottom");
        } else {
          setMenuPlacement(spaceBelow >= estimatedMenuHeight ? "bottom" : "top");
        }
      }
      return next;
    });
  }, [compact]);

  useEffect(() => {
    if (!showAttachMenu) return;
    const focusTimer = window.requestAnimationFrame(() => {
      menuItemRefs.current[0]?.focus();
    });
    const onPointerDown = (e: MouseEvent | TouchEvent) => {
      const target = e.target as Node | null;
      if (
        target &&
        attachMenuRef.current &&
        !attachMenuRef.current.contains(target) &&
        attachTriggerRef.current &&
        !attachTriggerRef.current.contains(target)
      ) {
        closeAttachMenu(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        closeAttachMenu(true);
      }
    };
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("touchstart", onPointerDown, { passive: true });
    document.addEventListener("keydown", onKeyDown);
    return () => {
      window.cancelAnimationFrame(focusTimer);
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("touchstart", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [showAttachMenu, closeAttachMenu]);

  const attachMenuItems = [
    {
      id: "files",
      label: "Attach files",
      description: "Upload documents from your device",
      icon: <Paperclip className="w-4 h-4 text-ink" />,
      onSelect: () => {
        closeAttachMenu(false);
        fileInputRef.current?.click();
      },
    },
    {
      id: "gdrive",
      label: "Google Drive",
      description: "Import files from Google Drive",
      icon: <GoogleDriveIcon className="w-4 h-4" />,
      onSelect: () => {
        closeAttachMenu(false);
        onOpenGoogleDrive();
      },
    },
    {
      id: "github",
      label: "GitHub",
      description: "Import repositories and source code",
      icon: <GitHubMark className="w-4 h-4 text-ink" />,
      onSelect: () => {
        closeAttachMenu(false);
        (onOpenGitHub || onOpenVault)();
      },
    },
    {
      id: "notion",
      label: "Notion",
      description: "Connect pages and databases via OAuth",
      icon: <NotionMark className="w-4 h-4 text-ink" />,
      onSelect: () => {
        closeAttachMenu(false);
        (onOpenNotion || onOpenVault)();
      },
    },
    {
      id: "web",
      label: "Web crawler",
      description: "Import websites and documentation",
      icon: <GlobeMark className="w-4 h-4 text-ink" />,
      onSelect: () => {
        closeAttachMenu(false);
        (onOpenWebCrawler || onOpenVault)();
      },
    },
  ];

  const handleMenuKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const count = attachMenuItems.length;
    const currentIndex = menuItemRefs.current.findIndex((el) => el === document.activeElement);
    if (e.key === "ArrowDown") {
      e.preventDefault();
      const next = currentIndex < 0 ? 0 : (currentIndex + 1) % count;
      menuItemRefs.current[next]?.focus();
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      const next = currentIndex < 0 ? count - 1 : (currentIndex - 1 + count) % count;
      menuItemRefs.current[next]?.focus();
    } else if (e.key === "Home") {
      e.preventDefault();
      menuItemRefs.current[0]?.focus();
    } else if (e.key === "End") {
      e.preventDefault();
      menuItemRefs.current[count - 1]?.focus();
    }
  };

  const STRATEGY_SHORT: Record<RetrievalStrategy, string> = {
    hybrid_rerank: "Hybrid + Rerank",
    hybrid: "Hybrid RRF",
    dense: "Dense",
    bm25: "BM25",
  };
  const KNOWLEDGE_MODE_META: Record<
    KnowledgeMode,
    { short: string; label: string; desc: string }
  > = {
    hybrid_knowledge: {
      short: "Hybrid AI",
      label: "Hybrid Knowledge Mode",
      desc: "Retrieves from documents first, then falls back cleanly to labeled General AI if evidence is missing.",
    },
    strict_document: {
      short: "Strict Docs",
      label: "Strict Document Mode",
      desc: "Answers exclusively from retrieved documents and returns Insufficient Evidence when unverified.",
    },
    general_ai: {
      short: "General AI",
      label: "General AI Mode",
      desc: "Responds directly with general model knowledge without searching uploaded documents.",
    },
  };

  // ChatGPT-style auto-expanding textarea: grows smoothly with zero scrollbar until MAX_TEXTAREA_HEIGHT
  const resizeTextarea = useCallback(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    const scrollH = el.scrollHeight;
    const clamped = Math.min(scrollH, MAX_TEXTAREA_HEIGHT);
    el.style.height = `${clamped}px`;
    el.style.overflowY = scrollH > MAX_TEXTAREA_HEIGHT ? "auto" : "hidden";
  }, []);

  useEffect(() => {
    resizeTextarea();
  }, [query, compact, resizeTextarea]);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (query.trim() && !isLoading) {
        onSubmit();
      }
    }
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      const selected = Array.from(e.target.files);
      e.target.value = "";
      setUploading(true);
      try {
        await onUploadLocalFiles(selected);
      } finally {
        setUploading(false);
      }
    }
  };

  const handleDrop = async (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer?.files && e.dataTransfer.files.length > 0) {
      const dropped = Array.from(e.dataTransfer.files);
      setUploading(true);
      try {
        await onUploadLocalFiles(dropped);
      } finally {
        setUploading(false);
      }
    }
  };

  return (
    <div className={`w-full ${compact ? "max-w-full" : "max-w-[720px]"} mx-auto relative prompt-group`}>
      {/* Document preview stack — desktop keeps tactile fanned cards; mobile uses compact inline chips inside composer so nothing overlaps responses */}
      {selectedFiles.length > 0 && (
        <div className="hidden md:flex items-end justify-between gap-2 px-2.5 sm:px-5 -mb-2.5 sm:-mb-4 relative z-0">
          <FannedDocumentCards
            selectedFiles={selectedFiles}
            compact={compact}
            onClick={onOpenVault}
            onSelectDocument={onSelectDocument}
            onRemoveFile={onToggleFile}
          />
          <button
            type="button"
            onClick={onOpenVault}
            className="mb-6 text-[11px] font-medium px-2.5 py-1 rounded-full bg-stone/90 dark:bg-white/[0.06] text-secondary hover:text-ink border border-[var(--border-subtle)] transition cursor-pointer inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 hover:border-ink/25 select-none"
            title="Manage all active documents"
          >
            <FileCheck2 className="w-3 h-3 text-muted shrink-0" />
            <span>{selectedFiles.length} {selectedFiles.length === 1 ? "file active" : "files active"}</span>
          </button>
        </div>
      )}

      <div
        onDragOver={(e) => {
          e.preventDefault();
          if (!isDragging) setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        className={`prompt-capsule relative z-10 transition-all ${
          compact ? "p-2.5 sm:p-3.5 md:px-4 md:py-3.5" : "min-h-[88px] sm:min-h-[110px] flex flex-col justify-between p-3 sm:p-4 md:px-5 md:py-4"
        } ${isDragging ? "ring-2 ring-ink/30" : ""}`}
      >
        {selectedFiles.length > 0 && (
          <div
            data-mobile-attachments="true"
            className="flex md:hidden items-center gap-1.5 overflow-x-auto ragvion-no-scrollbar pb-2 mb-1.5 border-b border-black/[0.06] dark:border-white/[0.07] max-w-full min-w-0"
            aria-label="Selected documents"
          >
            {selectedFiles.map((doc) => {
              const ext = doc.filename.split(".").pop()?.toLowerCase() || "doc";
              const badgeColor =
                ext === "pdf"
                  ? "text-rose-600 dark:text-rose-400 bg-rose-500/10 border-rose-500/20"
                  : ext === "docx" || ext === "doc"
                  ? "text-sky-600 dark:text-sky-400 bg-sky-500/10 border-sky-500/20"
                  : ext === "csv" || ext === "xlsx" || ext === "xls"
                  ? "text-emerald-600 dark:text-emerald-400 bg-emerald-500/10 border-emerald-500/20"
                  : "text-muted bg-stone dark:bg-white/[0.08] border-black/[0.08] dark:border-white/[0.1]";
              return (
                <div
                  key={doc.id}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-stone/50 dark:bg-white/[0.05] pl-1.5 pr-1 py-1 shrink-0 max-w-[180px] min-h-[30px]"
                >
                  <button
                    type="button"
                    onClick={() => (onSelectDocument ? onSelectDocument(doc) : onOpenVault())}
                    title={doc.filename}
                    className="inline-flex items-center gap-1.5 min-w-0 cursor-pointer text-left"
                  >
                    <span className={`text-[9px] font-mono font-bold uppercase tracking-wider px-1 py-0.5 rounded border leading-none shrink-0 ${badgeColor}`}>
                      {ext === "markdown" ? "MD" : ext.slice(0, 4).toUpperCase()}
                    </span>
                    <span className="text-[11.5px] font-medium text-ink truncate max-w-[104px]">
                      {doc.filename}
                    </span>
                  </button>
                  <button
                    type="button"
                    onClick={() => onToggleFile?.(doc.id)}
                    aria-label={`Remove ${doc.filename}`}
                    title={`Remove ${doc.filename}`}
                    className="ragvion-btn inline-flex h-5 w-5 items-center justify-center rounded-md text-muted hover:text-ink hover:bg-black/10 dark:hover:bg-white/15 shrink-0 cursor-pointer"
                  >
                    <span aria-hidden="true" className="text-[13px] leading-none">&times;</span>
                  </button>
                </div>
              );
            })}
            <button
              type="button"
              onClick={onOpenVault}
              className="inline-flex items-center gap-1 rounded-lg border border-dashed border-[var(--border-subtle)] px-2 py-1 min-h-[30px] text-[11px] font-medium text-muted hover:text-ink shrink-0 cursor-pointer whitespace-nowrap"
              title="Manage selected documents"
            >
              <FileCheck2 className="w-3 h-3 shrink-0" />
              <span>{selectedFiles.length}</span>
            </button>
          </div>
        )}
        {documentsLoading && selectedFiles.length === 0 && (
          <div className="px-1 pb-2 text-[11px] text-muted" role="status">Restoring selected documents…</div>
        )}
        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept=".pdf,.docx,.txt,.md,.markdown,.csv,.xlsx"
          onChange={handleFileChange}
          className="hidden"
        />

        {/* Input Textarea Area */}
        <div className="flex items-start gap-2.5">
          <textarea
            ref={textareaRef}
            rows={1}
            value={query}
            onChange={(e) => {
              onChangeQuery(e.target.value);
            }}
            onKeyDown={handleKeyDown}
            placeholder={placeholder || (
              knowledgeMode === "general_ai"
                ? "Ask anything using General AI knowledge (document search disabled)..."
                : selectedFiles.length > 0
                  ? "Ask about your selected documents..."
                  : "Ask anything, or attach files to ground responses in documents..."
            )}
            style={{ overflowY: "hidden" }}
            className="w-full bg-transparent border-0 outline-none resize-none text-[15px] leading-[1.55] placeholder:font-sans placeholder:text-[14.5px] placeholder:text-[#8E8E89] text-ink py-1 max-h-[200px]"
          />
        </div>

        {/* Floating Retrieval Strategy, Knowledge Mode & Intelligence Tuning Popover (does not resize composer) */}
        {showTune && (
          <div
            ref={tunePanelRef}
            className={`ragvion-section-reveal absolute left-0 right-0 z-50 p-3.5 sm:p-4 rounded-2xl bg-paper border border-[var(--border-subtle)] shadow-[0_12px_36px_rgba(0,0,0,0.22)] dark:shadow-[0_14px_40px_rgba(0,0,0,0.55)] space-y-3 text-xs max-h-[min(70vh,420px)] overflow-y-auto ${
              tunePlacement === "top" ? "bottom-full mb-2.5" : "top-full mt-2.5"
            }`}
          >
            <div>
              <div className="flex items-center justify-between mb-1.5 gap-2">
                <label className="text-[11px] font-medium text-muted">
                  Answer Knowledge Mode
                </label>
                <span className="text-[10.5px] text-muted truncate">
                  {KNOWLEDGE_MODE_META[knowledgeMode].desc}
                </span>
              </div>
              <div
                className="grid grid-cols-1 sm:grid-cols-3 gap-1.5"
                role="radiogroup"
                aria-label="Answer Knowledge Mode"
              >
                {(["hybrid_knowledge", "strict_document", "general_ai"] as KnowledgeMode[]).map(
                  (modeOpt) => {
                    const active = knowledgeMode === modeOpt;
                    return (
                      <button
                        key={modeOpt}
                        type="button"
                        role="radio"
                        aria-checked={active}
                        onClick={() => onChangeKnowledgeMode(modeOpt)}
                        className={`ragvion-btn h-8 px-2.5 rounded-lg border text-left text-[11.5px] font-medium cursor-pointer flex items-center justify-between ${
                          active
                            ? "border-ink/40 bg-stone/60 dark:bg-white/[0.08] text-ink shadow-2xs"
                            : "border-black/[0.08] dark:border-white/[0.08] bg-transparent text-secondary hover:text-ink hover:bg-[var(--surface-hover)]"
                        }`}
                      >
                        <span className="truncate">{KNOWLEDGE_MODE_META[modeOpt].label}</span>
                        {modeOpt === "hybrid_knowledge" && (
                          <span className="ml-1 text-[9.5px] uppercase tracking-wide text-muted shrink-0">
                            Default
                          </span>
                        )}
                      </button>
                    );
                  }
                )}
              </div>
              {knowledgeMode === "general_ai" && (
                <p className="mt-1.5 text-[11px] text-muted">
                  General AI Mode skips retrieval, citations, and attached document context injection.
                </p>
              )}
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div>
                <label className="block text-[11px] font-medium text-muted mb-1">
                  Retrieval Strategy
                </label>
                <select
                  value={strategy}
                  onChange={(e) => onChangeStrategy(e.target.value as RetrievalStrategy)}
                  className="w-full h-8 px-2.5 rounded-lg bg-alabaster border border-black/10 dark:border-white/10 text-ink font-medium outline-none cursor-pointer"
                >
                  <option value="hybrid_rerank">Hybrid + Rerank (Best)</option>
                  <option value="hybrid">Hybrid (Dense + BM25)</option>
                  <option value="dense">Dense Vector Only</option>
                  <option value="bm25">Sparse BM25 Keyword</option>
                </select>
              </div>

              <div>
                <label className="block text-[11px] font-medium text-muted mb-1">
                  Query Intelligence
                </label>
                <select
                  value={queryMode}
                  onChange={(e) => onChangeQueryMode(e.target.value as QueryMode)}
                  className="w-full h-8 px-2.5 rounded-lg bg-alabaster border border-black/10 dark:border-white/10 text-ink font-medium outline-none cursor-pointer"
                >
                  <option value="rewrite">Contextual Rewrite</option>
                  <option value="decompose">Multi-Hop Decompose</option>
                  <option value="hyde">HyDE Hypothetical</option>
                  <option value="step_back">Step-Back Abstraction</option>
                  <option value="direct">Direct (No Transform)</option>
                </select>
              </div>

              <div>
                <label className="block text-[11px] font-medium text-muted mb-1">
                  Top-K Passages: <span className="font-mono text-ink font-semibold">{topK}</span>
                </label>
                <input
                  type="range"
                  min={1}
                  max={10}
                  value={topK}
                  onChange={(e) => onChangeTopK(Number(e.target.value))}
                  className="w-full accent-obsidian mt-1.5 cursor-pointer"
                />
              </div>
            </div>
          </div>
        )}

        {/* Bottom Toolbar: Unified Plus (+) Attachment Menu, Tune, and Send/Stop */}
        <div className="flex items-center justify-between gap-1.5 sm:gap-2 pt-2 sm:pt-2.5 mt-1.5 sm:mt-2 border-t border-black/[0.06] dark:border-white/[0.06] min-w-0">
          <div className="flex items-center gap-1 sm:gap-1.5 min-w-0">
            {/* Unified Plus (+) Attachment Trigger & Popover */}
            <div className="relative shrink-0">
              <button
                ref={attachTriggerRef}
                type="button"
                onClick={toggleAttachMenu}
                aria-label={showAttachMenu ? "Close attachment menu" : "Add knowledge source"}
                aria-haspopup="menu"
                aria-expanded={showAttachMenu}
                aria-controls="composer-attachment-menu"
                title="Attach files or connect knowledge sources"
                disabled={uploading}
                className={`ragvion-btn w-8 h-8 rounded-full border flex items-center justify-center shrink-0 cursor-pointer disabled:opacity-50 transition-[background-color,border-color,color,transform] duration-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ink/30 ${
                  showAttachMenu
                    ? "bg-stone dark:bg-white/[0.12] border-ink/25 text-ink"
                    : "bg-stone/55 dark:bg-white/[0.05] border-[var(--border-subtle)] hover:bg-black/[0.06] dark:hover:bg-white/[0.1] hover:border-ink/20 text-secondary hover:text-ink"
                }`}
              >
                {uploading ? (
                  <Loader2 className="w-4 h-4 animate-spin text-ink" />
                ) : (
                  <Plus
                    className={`w-4 h-4 transition-transform duration-200 ease-[var(--motion-ease-out)] ${
                      showAttachMenu ? "rotate-45" : "rotate-0"
                    }`}
                  />
                )}
              </button>

              {showAttachMenu && (
                <div
                  ref={attachMenuRef}
                  id="composer-attachment-menu"
                  role="menu"
                  aria-label="Import knowledge sources"
                  onKeyDown={handleMenuKeyDown}
                  className={`ragvion-section-reveal absolute left-0 z-50 w-[264px] max-w-[calc(100vw-2rem)] rounded-2xl border border-[var(--border-subtle)] bg-paper p-1.5 shadow-[0_12px_36px_rgba(0,0,0,0.22)] dark:shadow-[0_14px_40px_rgba(0,0,0,0.55)] ${
                    menuPlacement === "top" ? "bottom-full mb-2.5" : "top-full mt-2.5"
                  }`}
                >
                  {attachMenuItems.map((item, idx) => (
                    <button
                      key={item.id}
                      ref={(el) => {
                        menuItemRefs.current[idx] = el;
                      }}
                      type="button"
                      role="menuitem"
                      onClick={item.onSelect}
                      className="w-full flex items-center gap-3 px-2.5 py-2.5 rounded-xl text-left hover:bg-[var(--surface-hover)] focus-visible:bg-[var(--surface-hover)] focus-visible:outline-none transition-colors duration-150 cursor-pointer group"
                    >
                      <span className="w-8 h-8 rounded-lg bg-[var(--surface-stone)]/75 border border-[var(--border-subtle)] flex items-center justify-center shrink-0">
                        {item.icon}
                      </span>
                      <span className="min-w-0 flex-1">
                        <span className="block text-[13px] font-medium text-ink leading-tight">
                          {item.label}
                        </span>
                        <span className="block text-[11.5px] text-muted leading-snug mt-0.5 truncate">
                          {item.description}
                        </span>
                      </span>
                    </button>
                  ))}
                </div>
              )}
            </div>

            {/* Settings/Tune Button */}
            <button
              ref={tuneTriggerRef}
              type="button"
              onClick={() => toggleTunePanel(tuneTriggerRef.current)}
              aria-label="Tune retrieval settings"
              aria-expanded={showTune}
              title="Adjust RAG retrieval strategy and query intelligence"
              className={`ragvion-btn h-8 px-2 sm:px-2.5 rounded-lg flex items-center gap-1.5 shrink-0 text-xs font-medium cursor-pointer ${
                showTune
                  ? "bg-stone dark:bg-white/[0.1] text-ink"
                  : "hover:bg-black/[0.05] dark:hover:bg-white/[0.08] text-muted hover:text-ink"
              }`}
            >
              <SlidersHorizontal className="w-3.5 h-3.5" />
              <span className="hidden md:inline">Tune</span>
            </button>
          </div>

          <div className="flex items-center gap-1.5 sm:gap-2 shrink-0">
            <button
              ref={tuneSummaryTriggerRef}
              type="button"
              onClick={() => toggleTunePanel(tuneSummaryTriggerRef.current)}
              aria-expanded={showTune}
              className="inline-flex items-center gap-1.5 px-1.5 sm:px-2 py-1 rounded-md text-[11px] sm:text-[11.5px] text-muted hover:text-ink hover:bg-[var(--surface-hover)] transition cursor-pointer whitespace-nowrap shrink-0"
              title="Configure knowledge mode, retrieval strategy & top-k"
            >
              <span>
                {selectedFiles.length === 0 ? "General AI" : KNOWLEDGE_MODE_META[knowledgeMode].short}
              </span>
              {selectedFiles.length === 0 ? (
                <>
                  <span className="hidden sm:inline opacity-50">&middot;</span>
                  <span className="hidden sm:inline">No docs selected</span>
                </>
              ) : knowledgeMode === "general_ai" ? (
                <>
                  <span className="hidden sm:inline opacity-50">&middot;</span>
                  <span className="hidden sm:inline">Direct LLM (no retrieval)</span>
                </>
              ) : (
                <>
                  <span className="hidden sm:inline opacity-50">&middot;</span>
                  <span className="hidden sm:inline">{STRATEGY_SHORT[strategy]}</span>
                  <span className="hidden sm:inline opacity-50">&middot;</span>
                  <span className="hidden sm:inline font-mono text-[11px]">k={topK}</span>
                </>
              )}
            </button>

            {isLoading && onStop ? (
              <button
                type="button"
                onClick={onStop}
                aria-label="Stop generation"
                title="Stop streaming response"
                className="ragvion-btn h-8 w-8 rounded-full bg-white hover:bg-white text-black ring-1 ring-black/10 dark:ring-white/15 flex items-center justify-center cursor-pointer shadow-xs"
              >
                <span aria-hidden="true" className="h-2.5 w-2.5 rounded-[2px] bg-black" />
              </button>
            ) : (
              <button
                type="button"
                onClick={onSubmit}
                disabled={!query.trim() || isLoading}
                aria-label="Send message"
                title="Send query"
                className={`ragvion-btn w-8 h-8 rounded-full flex items-center justify-center transition-[background-color,color,transform,box-shadow] duration-200 ${
                  query.trim() && !isLoading
                    ? "ragvion-accent-btn cursor-pointer shadow-xs"
                    : "bg-black/[0.06] dark:bg-white/[0.07] text-muted/70 cursor-not-allowed"
                }`}
              >
                <ArrowUp className="w-4 h-4 stroke-[2.2]" />
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
