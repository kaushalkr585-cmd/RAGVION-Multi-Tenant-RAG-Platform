"use client";

import React, { useRef, useState, useEffect, useCallback } from "react";
import {
  ArrowUp,
  FileCheck2,
  Paperclip,
  SlidersHorizontal,
  Loader2,
} from "@/components/icons";
import { KnowledgeMode, ManagedDocument, QueryMode, RetrievalStrategy } from "@/lib/types";
import { FannedDocumentCards } from "./FannedDocumentCards";
import { GoogleDriveIcon } from "./GoogleDriveIcon";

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
  const [uploading, setUploading] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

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
      {/* Document preview stack */}
      {selectedFiles.length > 0 && (
        <>
          <div className="flex md:hidden items-end px-2 -mb-3.5 relative z-0">
            <FannedDocumentCards
              selectedFiles={selectedFiles}
              compact={compact}
              onClick={onOpenVault}
              onSelectDocument={onSelectDocument}
              onRemoveFile={onToggleFile}
            />
          </div>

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
        </>
      )}

      <div
        onDragOver={(e) => {
          e.preventDefault();
          if (!isDragging) setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        className={`prompt-capsule relative z-10 transition-all ${
          compact ? "p-3 sm:p-3.5 md:px-4 md:py-3.5" : "min-h-[96px] sm:min-h-[110px] flex flex-col justify-between p-3.5 sm:p-4 md:px-5 md:py-4"
        } ${isDragging ? "ring-2 ring-ink/30" : ""}`}
      >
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

        {/* Retrieval Strategy, Knowledge Mode & Intelligence Tuning Panel */}
        {showTune && (
          <div className="ragvion-section-reveal my-2.5 p-3.5 rounded-xl bg-stone/50 dark:bg-white/[0.04] border border-black/[0.08] dark:border-white/[0.08] space-y-3 text-xs">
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
                            ? "border-ink/40 bg-paper text-ink shadow-2xs"
                            : "border-black/[0.08] dark:border-white/[0.08] bg-transparent text-secondary hover:text-ink hover:bg-paper/60"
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
                  className="w-full h-8 px-2.5 rounded-lg bg-paper border border-black/10 dark:border-white/10 text-ink font-medium outline-none cursor-pointer"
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
                  className="w-full h-8 px-2.5 rounded-lg bg-paper border border-black/10 dark:border-white/10 text-ink font-medium outline-none cursor-pointer"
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
              {knowledgeMode === "general_ai" && (
                <p className="mt-1.5 text-[11px] text-muted">
                  General AI Mode skips retrieval, citations, and attached document context injection.
                </p>
              )}
            </div>
          </div>
        )}

        {/* Bottom Toolbar: Attach, Google Drive, Tune, and Send/Stop */}
        <div className="flex items-center justify-between gap-2 pt-2.5 mt-2 border-t border-black/[0.06] dark:border-white/[0.06]">
          <div className="flex items-center gap-1 sm:gap-1.5">
            {/* File Attach Button */}
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              aria-label="Upload document"
              title="Upload PDF, DOCX, CSV, XLSX, TXT, or MD (up to 50 MB)"
              disabled={uploading}
              className="ragvion-btn h-8 px-2.5 rounded-lg flex items-center gap-1.5 hover:bg-black/[0.05] dark:hover:bg-white/[0.08] text-muted hover:text-ink text-xs font-medium cursor-pointer disabled:opacity-50"
            >
              {uploading ? (
                <Loader2 className="w-4 h-4 animate-spin text-ink" />
              ) : (
                <Paperclip className="w-4 h-4" />
              )}
              <span className="hidden sm:inline">Attach</span>
            </button>

            {/* Google Drive Button */}
            <button
              type="button"
              onClick={onOpenGoogleDrive}
              aria-label="Import from Google Drive"
              title="Import files from Google Drive"
              className="ragvion-btn h-8 px-2.5 rounded-lg flex items-center gap-1.5 hover:bg-black/[0.05] dark:hover:bg-white/[0.08] text-muted hover:text-ink text-xs font-medium cursor-pointer"
            >
              <GoogleDriveIcon className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Google Drive</span>
            </button>

            {/* Settings/Tune Button */}
            <button
              type="button"
              onClick={() => setShowTune((p) => !p)}
              aria-label="Tune retrieval settings"
              title="Adjust RAG retrieval strategy and query intelligence"
              className={`ragvion-btn h-8 px-2.5 rounded-lg flex items-center gap-1.5 text-xs font-medium cursor-pointer ${
                showTune
                  ? "bg-stone dark:bg-white/[0.1] text-ink"
                  : "hover:bg-black/[0.05] dark:hover:bg-white/[0.08] text-muted hover:text-ink"
              }`}
            >
              <SlidersHorizontal className="w-3.5 h-3.5" />
              <span className="hidden md:inline">Tune</span>
            </button>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setShowTune((p) => !p)}
              className="inline-flex items-center gap-1.5 px-2 py-1 rounded-md text-[11.5px] text-muted hover:text-ink hover:bg-[var(--surface-hover)] transition cursor-pointer"
              title="Configure knowledge mode, retrieval strategy & top-k"
            >
              <span>{KNOWLEDGE_MODE_META[knowledgeMode].short}</span>
              {knowledgeMode === "general_ai" ? (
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
