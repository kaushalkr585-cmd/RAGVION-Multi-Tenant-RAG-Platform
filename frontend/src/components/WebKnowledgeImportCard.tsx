"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  Check,
  ChevronDown,
  ChevronRight,
  ExternalLink,
  Loader2,
  RefreshCw,
  Square,
  Trash2,
} from "@/components/icons";
import {
  cancelCrawlJob,
  deleteCrawlCollection,
  deleteCrawlPage,
  getCrawlJobStatus,
  listCrawlCollectionPages,
  listCrawlCollections,
  recrawlCollection,
  startWebCrawl,
} from "@/lib/api";
import { streamIngestionJobsSSE } from "@/lib/ingestionJobs";
import type {
  ChunkingStrategy,
  CrawlCollection,
  CrawlJob,
  CrawlMode,
  CrawlPage,
} from "@/lib/types";

export function GlobeMark({ className = "w-5 h-5" }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.75"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
    >
      <circle cx="12" cy="12" r="9.5" />
      <path d="M2.5 12h19" />
      <path d="M12 2.5a14.5 14.5 0 0 1 0 19a14.5 14.5 0 0 1 0-19Z" />
    </svg>
  );
}

interface WebKnowledgeImportCardProps {
  workspaceId: string;
  chunkStrategy?: ChunkingStrategy;
  onDocumentsChanged?: () => void | Promise<void>;
  ingestionActivity?: React.ReactNode;
}

const MODE_OPTIONS: Array<{ id: CrawlMode; label: string; hint: string }> = [
  { id: "single", label: "Single URL", hint: "Import one webpage or article" },
  { id: "sitemap", label: "Sitemap", hint: "Parse sitemap.xml / sitemap index" },
  { id: "crawl", label: "Website Crawl", hint: "Follow same-origin doc links" },
];

const ACTIVE_STATUSES = new Set(["queued", "running"]);

function formatElapsed(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return "0s";
  const sec = Math.floor(ms / 1000);
  if (sec < 60) return `${sec}s`;
  const min = Math.floor(sec / 60);
  return `${min}m ${sec % 60}s`;
}

function statusPillClass(status: string): string {
  switch (status) {
    case "completed":
    case "indexed":
      return "text-emerald-700 dark:text-emerald-400";
    case "unchanged":
    case "skipped":
      return "text-muted";
    case "partially_completed":
      return "text-amber-600 dark:text-amber-400";
    case "failed":
      return "text-red-600 dark:text-red-400";
    case "cancelled":
      return "text-muted";
    default:
      return "text-secondary";
  }
}

function formatStatusLabel(status: string): string {
  return status.replace(/_/g, " ");
}

function isSafeHttpUrl(raw?: string | null): boolean {
  if (!raw) return false;
  return raw.startsWith("https://") || raw.startsWith("http://");
}

export function WebKnowledgeImportCard({
  workspaceId,
  chunkStrategy = "recursive",
  onDocumentsChanged,
  ingestionActivity,
}: WebKnowledgeImportCardProps) {
  const [url, setUrl] = useState("");
  const [mode, setMode] = useState<CrawlMode>("single");
  const [name, setName] = useState("");
  const [maxPages, setMaxPages] = useState(50);
  const [maxDepth, setMaxDepth] = useState(2);
  const [respectRobots, setRespectRobots] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const [collections, setCollections] = useState<CrawlCollection[]>([]);
  const [loadingCols, setLoadingCols] = useState(false);
  const [activeJob, setActiveJob] = useState<CrawlJob | null>(null);
  const [lastCompletedJob, setLastCompletedJob] = useState<CrawlJob | null>(null);

  const [expandedColId, setExpandedColId] = useState<string | null>(null);
  const [pagesByCol, setPagesByCol] = useState<Record<string, CrawlPage[]>>({});
  const [loadingPagesColId, setLoadingPagesColId] = useState<string | null>(null);
  const [busyColId, setBusyColId] = useState<string | null>(null);

  const pollTimerRef = useRef<number | null>(null);

  const stopPolling = useCallback(() => {
    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  const refreshCollections = useCallback(async () => {
    if (!workspaceId) return;
    setLoadingCols(true);
    try {
      const list = await listCrawlCollections(workspaceId);
      setCollections(list);
      const running = list
        .map((c) => c.active_job)
        .find((j): j is CrawlJob => Boolean(j && ACTIVE_STATUSES.has(j.status)));
      if (running) {
        setActiveJob(running);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load crawl collections.");
    } finally {
      setLoadingCols(false);
    }
  }, [workspaceId]);

  useEffect(() => {
    void refreshCollections();
    return () => stopPolling();
  }, [refreshCollections, stopPolling]);

  const loadPages = useCallback(async (colId: string) => {
    setLoadingPagesColId(colId);
    try {
      const pages = await listCrawlCollectionPages(colId);
      setPagesByCol((prev) => ({ ...prev, [colId]: pages }));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load collection pages.");
    } finally {
      setLoadingPagesColId(null);
    }
  }, []);

  // Subscribe to unified SSE stream for live crawl job updates (zero polling timer loop!)
  useEffect(() => {
    stopPolling();
    if (!activeJob || !ACTIVE_STATUSES.has(activeJob.status) || !workspaceId) return;

    const controller = new AbortController();
    let cancelled = false;
    let reconnectTimer: number | null = null;
    const trackedCrawlJobId = activeJob.id;

    const syncTerminalOrLatest = async () => {
      try {
        const next = await getCrawlJobStatus(trackedCrawlJobId);
        if (cancelled) return;
        setActiveJob(next);
        if (!ACTIVE_STATUSES.has(next.status)) {
          setLastCompletedJob(next);
          setActiveJob(null);
          await refreshCollections();
          if (expandedColId === next.collection_id) {
            await loadPages(next.collection_id);
          }
          await onDocumentsChanged?.();
        }
      } catch {
        // Ignore transient fetch errors; SSE reconnect handles recovery
      }
    };

    const connect = () => {
      if (cancelled) return;
      void streamIngestionJobsSSE({
        workspaceId,
        signal: controller.signal,
        idleTimeoutMs: 45000,
        onJob: (uJob) => {
          if (cancelled || uJob.source_ref_id !== trackedCrawlJobId) return;
          setActiveJob((prev) =>
            prev
              ? {
                  ...prev,
                  status: uJob.status === "running" ? "running" : uJob.status,
                  stage: uJob.current_stage,
                  discovered_count: uJob.files_total || prev.discovered_count,
                  fetched_count: uJob.pages_processed || prev.fetched_count,
                  indexed_count: uJob.files_succeeded,
                  skipped_count: uJob.files_skipped,
                  failed_count: uJob.files_failed,
                  total_chunks_created: uJob.total_chunks,
                  elapsed_ms: uJob.duration_ms || prev.elapsed_ms,
                  error_message: uJob.error_message ?? prev.error_message,
                }
              : prev
          );
          if (!ACTIVE_STATUSES.has(uJob.status)) {
            void syncTerminalOrLatest();
          }
        },
        onError: () => {
          if (!cancelled && !controller.signal.aborted) {
            reconnectTimer = window.setTimeout(connect, 2000);
          }
        },
      });
    };

    connect();
    // Initial sync in case the job already finished before SSE attached
    void syncTerminalOrLatest();
    return () => {
      cancelled = true;
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
      controller.abort();
      stopPolling();
    };
  }, [activeJob?.id, activeJob?.status, expandedColId, loadPages, onDocumentsChanged, refreshCollections, stopPolling, workspaceId]);

  const handleStart = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setNotice(null);
    const trimmed = url.trim();
    if (!trimmed) {
      setError("Enter an http:// or https:// URL to import.");
      return;
    }
    if (!isSafeHttpUrl(trimmed)) {
      setError("Only http:// and https:// URLs are supported.");
      return;
    }

    setSubmitting(true);
    setLastCompletedJob(null);
    try {
      const res = await startWebCrawl({
        url: trimmed,
        mode,
        name: name.trim() || undefined,
        workspaceId: workspaceId || undefined,
        maxPages: mode === "single" ? 1 : maxPages,
        maxDepth: mode === "crawl" ? maxDepth : 0,
        respectRobots,
        chunkingStrategy: chunkStrategy,
      });
      setActiveJob(res.job);
      setUrl("");
      setName("");
      setExpandedColId(res.collection.id);
      await refreshCollections();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start web crawl.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancelJob = async () => {
    if (!activeJob) return;
    try {
      const next = await cancelCrawlJob(activeJob.id);
      setActiveJob(next);
      setNotice("Cancellation requested — already indexed pages will be preserved.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to cancel crawl job.");
    }
  };

  const handleToggleExpand = async (colId: string) => {
    if (expandedColId === colId) {
      setExpandedColId(null);
      return;
    }
    setExpandedColId(colId);
    await loadPages(colId);
  };

  const handleRecrawl = async (colId: string, retryFailedOnly: boolean) => {
    setBusyColId(colId);
    setError(null);
    setNotice(null);
    setLastCompletedJob(null);
    try {
      const res = await recrawlCollection(colId, { retryFailedOnly, chunkingStrategy: chunkStrategy });
      setActiveJob(res.job);
      setExpandedColId(colId);
      await refreshCollections();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start re-crawl.");
    } finally {
      setBusyColId(null);
    }
  };

  const handleDeleteCollection = async (colId: string) => {
    setBusyColId(colId);
    setError(null);
    try {
      await deleteCrawlCollection(colId);
      if (expandedColId === colId) setExpandedColId(null);
      await refreshCollections();
      await onDocumentsChanged?.();
      setNotice("Collection and all associated vectors deleted.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete collection.");
    } finally {
      setBusyColId(null);
    }
  };

  const handleDeletePage = async (colId: string, pageId: string) => {
    setError(null);
    try {
      await deleteCrawlPage(colId, pageId);
      await loadPages(colId);
      await refreshCollections();
      await onDocumentsChanged?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete crawled page.");
    }
  };

  return (
    <div id="web-crawler" className="scroll-mt-6 rounded-2xl bg-paper border border-[var(--border-subtle)] overflow-hidden">
      {/* Header */}
      <div className="px-3.5 sm:px-5 py-3 sm:py-4 flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 border-b border-[var(--border-subtle)]">
        <div className="flex items-center gap-3 min-w-0">
          <div className="w-7 h-7 rounded-lg flex items-center justify-center text-ink shrink-0">
            <GlobeMark className="w-5 h-5" />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <span className="text-[14px] font-semibold text-ink">Web Knowledge Import</span>
              <span className="text-[11px] sm:text-[11.5px] text-muted">&middot; URL, Sitemap &amp; Docs</span>
            </div>
            <div className="text-[11.5px] sm:text-[12px] text-muted truncate">
              Extract clean Markdown, chunk, embed, and index webpages with SSRF protection
            </div>
          </div>
        </div>
        {collections.length > 0 && (
          <button
            type="button"
            disabled={loadingCols}
            onClick={() => void refreshCollections()}
            aria-label="Refresh web crawl collections"
            title="Refresh collections"
            className="h-8 w-8 rounded-lg border border-[var(--border-subtle)] hover:bg-[var(--surface-hover)] flex items-center justify-center text-muted hover:text-ink transition cursor-pointer shrink-0 self-start sm:self-center disabled:opacity-50"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loadingCols ? "animate-spin" : ""}`} />
          </button>
        )}
      </div>

      {/* Import Form */}
      <form onSubmit={(e) => void handleStart(e)} className="px-3.5 sm:px-5 py-4 space-y-3 border-b border-[var(--border-subtle)]">
        <div className="flex flex-col sm:flex-row gap-2">
          <input
            type="url"
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            placeholder={
              mode === "sitemap"
                ? "https://docs.example.com/sitemap.xml"
                : mode === "crawl"
                ? "https://docs.example.com/"
                : "https://example.com/docs/getting-started"
            }
            aria-label="Target web URL"
            className="flex-1 min-w-0 h-9 rounded-lg border border-[var(--border-subtle)] bg-alabaster px-3 text-[13px] text-ink outline-none focus:border-[var(--accent-border)] placeholder:text-muted/70"
          />
          <button
            type="submit"
            disabled={submitting || Boolean(activeJob)}
            className="ragvion-accent-btn h-9 px-4 rounded-lg text-[13px] font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50 shrink-0"
          >
            {submitting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <GlobeMark className="w-3.5 h-3.5" />}
            <span>{mode === "single" ? "Import Page" : mode === "sitemap" ? "Import Sitemap" : "Start Crawl"}</span>
          </button>
        </div>

        {/* Mode selector + options */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-lg border border-[var(--border-subtle)] bg-alabaster/60 p-0.5 gap-0.5">
            {MODE_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                title={opt.hint}
                onClick={() => setMode(opt.id)}
                className={`h-7 px-2.5 rounded-md text-[12px] font-medium transition cursor-pointer whitespace-nowrap ${
                  mode === opt.id
                    ? "bg-paper text-ink shadow-2xs"
                    : "text-muted hover:text-ink"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <input
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="Collection name (optional)"
            aria-label="Collection name"
            className="h-8 w-full sm:w-48 rounded-lg border border-[var(--border-subtle)] bg-alabaster/60 px-2.5 text-[12px] text-ink outline-none focus:border-[var(--accent-border)] placeholder:text-muted/70"
          />

          {mode !== "single" && (
            <label className="inline-flex items-center gap-1.5 text-[12px] text-secondary">
              <span>Max pages</span>
              <input
                type="number"
                min={1}
                max={500}
                value={maxPages}
                onChange={(e) => setMaxPages(Math.max(1, Math.min(500, Number(e.target.value) || 1)))}
                className="h-8 w-16 rounded-lg border border-[var(--border-subtle)] bg-alabaster/60 px-2 text-[12px] text-ink outline-none tabular-nums"
              />
            </label>
          )}

          {mode === "crawl" && (
            <label className="inline-flex items-center gap-1.5 text-[12px] text-secondary">
              <span>Depth</span>
              <input
                type="number"
                min={0}
                max={5}
                value={maxDepth}
                onChange={(e) => setMaxDepth(Math.max(0, Math.min(5, Number(e.target.value) || 0)))}
                className="h-8 w-14 rounded-lg border border-[var(--border-subtle)] bg-alabaster/60 px-2 text-[12px] text-ink outline-none tabular-nums"
              />
            </label>
          )}

          <label className="inline-flex items-center gap-1.5 text-[12px] text-secondary cursor-pointer select-none ml-auto">
            <input
              type="checkbox"
              checked={respectRobots}
              onChange={(e) => setRespectRobots(e.target.checked)}
              className="rounded border-[var(--border-subtle)] accent-[var(--accent-primary)]"
            />
            <span>Respect robots.txt</span>
          </label>
        </div>

        {(error || notice) && (
          <div
            role={error ? "alert" : "status"}
            className={`px-3 py-2 rounded-lg text-[12px] flex items-start gap-2 ${
              error
                ? "text-red-600 dark:text-red-400 bg-red-500/[0.06] border border-red-500/20"
                : "text-emerald-700 dark:text-emerald-400 bg-emerald-500/[0.06] border border-emerald-500/20"
            }`}
          >
            {error ? <AlertCircle className="w-3.5 h-3.5 shrink-0 mt-0.5" /> : <Check className="w-3.5 h-3.5 shrink-0 mt-0.5" />}
            <span className="min-w-0 break-words">{error || notice}</span>
          </div>
        )}
      </form>

      {/* Live Crawl Progress Panel (unified activity slot when provided) */}
      {ingestionActivity ? (
        ingestionActivity
      ) : (
        activeJob && (
          <div className="px-3.5 sm:px-5 py-3.5 bg-alabaster/40 border-b border-[var(--border-subtle)] space-y-2.5" role="status" aria-live="polite">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <Loader2 className="w-4 h-4 animate-spin text-ink shrink-0" />
                <span className="text-[12.5px] font-medium text-ink capitalize">
                  {formatStatusLabel(activeJob.stage)}
                </span>
                <span className="text-[11.5px] text-muted tabular-nums">
                  &middot; {formatElapsed(activeJob.elapsed_ms)}
                </span>
              </div>
              <button
                type="button"
                onClick={() => void handleCancelJob()}
                disabled={activeJob.cancel_requested}
                className="h-7 px-2.5 rounded-lg border border-[var(--border-subtle)] hover:bg-[var(--surface-hover)] text-[11.5px] text-secondary hover:text-red-500 inline-flex items-center gap-1 cursor-pointer disabled:opacity-50"
              >
                <Square className="w-3 h-3" />
                <span>{activeJob.cancel_requested ? "Cancelling…" : "Cancel Crawl"}</span>
              </button>
            </div>
            {activeJob.current_url && (
              <div className="text-[11.5px] font-mono text-muted truncate" title={activeJob.current_url}>
                {activeJob.current_url}
              </div>
            )}
            <div className="grid grid-cols-3 sm:grid-cols-6 gap-2 text-[11.5px] tabular-nums">
              <div><span className="text-muted block text-[10.5px]">Discovered</span><span className="text-ink font-medium">{activeJob.discovered_count}</span></div>
              <div><span className="text-muted block text-[10.5px]">Fetched</span><span className="text-ink font-medium">{activeJob.fetched_count}</span></div>
              <div><span className="text-muted block text-[10.5px]">Indexed</span><span className="text-emerald-600 dark:text-emerald-400 font-medium">{activeJob.indexed_count}</span></div>
              <div><span className="text-muted block text-[10.5px]">Unchanged</span><span className="text-ink font-medium">{activeJob.unchanged_count}</span></div>
              <div><span className="text-muted block text-[10.5px]">Skipped</span><span className="text-ink font-medium">{activeJob.skipped_count}</span></div>
              <div><span className="text-muted block text-[10.5px]">Chunks</span><span className="text-ink font-medium">{activeJob.total_chunks_created}</span></div>
            </div>
          </div>
        )
      )}

      {/* Completion Summary */}
      {!ingestionActivity && !activeJob && lastCompletedJob && (
        <div className="px-3.5 sm:px-5 py-3 bg-alabaster/30 border-b border-[var(--border-subtle)] text-[12px] flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 tabular-nums">
            <span className={`font-semibold capitalize ${statusPillClass(lastCompletedJob.status)}`}>
              {formatStatusLabel(lastCompletedJob.status)}
            </span>
            <span className="text-muted">{lastCompletedJob.discovered_count} discovered</span>
            <span className="text-emerald-700 dark:text-emerald-400">{lastCompletedJob.indexed_count} indexed</span>
            {lastCompletedJob.unchanged_count > 0 && <span className="text-muted">{lastCompletedJob.unchanged_count} unchanged</span>}
            {lastCompletedJob.skipped_count > 0 && <span className="text-muted">{lastCompletedJob.skipped_count} skipped</span>}
            {lastCompletedJob.failed_count > 0 && <span className="text-red-600 dark:text-red-400">{lastCompletedJob.failed_count} failed</span>}
            <span className="text-ink font-medium">{lastCompletedJob.total_chunks_created} chunks</span>
            <span className="text-muted">{formatElapsed(lastCompletedJob.elapsed_ms)}</span>
          </div>
          {lastCompletedJob.error_message && (
            <span className="text-[11.5px] text-red-600 dark:text-red-400 break-words">{lastCompletedJob.error_message}</span>
          )}
        </div>
      )}

      {/* Collections List */}
      {collections.length > 0 && (
        <div className="divide-y divide-[var(--border-subtle)]">
          {collections.map((col) => {
            const isExpanded = expandedColId === col.id;
            const colPages = pagesByCol[col.id] || [];
            const isBusy = busyColId === col.id || Boolean(activeJob && activeJob.collection_id === col.id);
            return (
              <div key={col.id} className="min-w-0">
                <div className="px-3.5 sm:px-5 py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2.5">
                  <button
                    type="button"
                    onClick={() => void handleToggleExpand(col.id)}
                    className="flex items-center gap-2 min-w-0 text-left cursor-pointer group"
                  >
                    {isExpanded ? (
                      <ChevronDown className="w-4 h-4 text-muted shrink-0" />
                    ) : (
                      <ChevronRight className="w-4 h-4 text-muted shrink-0" />
                    )}
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
                        <span className="text-[13px] font-medium text-ink truncate group-hover:opacity-85">
                          {col.name}
                        </span>
                        <span className={`text-[11px] capitalize ${statusPillClass(col.status)}`}>
                          {formatStatusLabel(col.status)}
                        </span>
                      </div>
                      <div className="text-[11.5px] text-muted truncate tabular-nums">
                        {col.indexed_count} indexed
                        {col.skipped_count > 0 ? ` · ${col.skipped_count} skipped` : ""}
                        {col.failed_count > 0 ? ` · ${col.failed_count} failed` : ""}
                        {` · ${col.total_chunks} chunks · ${col.mode}`}
                        {col.robots_status === "ok" ? " · robots.txt respected" : ""}
                      </div>
                    </div>
                  </button>

                  <div className="flex items-center gap-1.5 shrink-0 pl-6 sm:pl-0">
                    {col.failed_count > 0 && (
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => void handleRecrawl(col.id, true)}
                        className="h-7 px-2.5 rounded-lg border border-[var(--border-subtle)] hover:bg-[var(--surface-hover)] text-[11.5px] text-amber-600 dark:text-amber-400 cursor-pointer disabled:opacity-50"
                      >
                        Retry Failed
                      </button>
                    )}
                    <button
                      type="button"
                      disabled={isBusy}
                      onClick={() => void handleRecrawl(col.id, false)}
                      title="Incrementally re-crawl collection"
                      className="h-7 px-2.5 rounded-lg border border-[var(--border-subtle)] hover:bg-[var(--surface-hover)] text-[11.5px] text-secondary hover:text-ink inline-flex items-center gap-1 cursor-pointer disabled:opacity-50"
                    >
                      <RefreshCw className={`w-3 h-3 ${isBusy ? "animate-spin" : ""}`} />
                      <span>Re-crawl</span>
                    </button>
                    <button
                      type="button"
                      disabled={busyColId === col.id}
                      onClick={() => void handleDeleteCollection(col.id)}
                      aria-label={`Delete collection ${col.name}`}
                      title="Delete collection and all indexed pages"
                      className="h-7 w-7 rounded-lg border border-[var(--border-subtle)] hover:bg-[var(--surface-hover)] text-muted hover:text-red-500 flex items-center justify-center cursor-pointer disabled:opacity-50"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>

                {isExpanded && (
                  <div className="bg-alabaster/30 border-t border-[var(--border-subtle)]/60 max-h-64 overflow-y-auto divide-y divide-[var(--border-subtle)]/50">
                    {loadingPagesColId === col.id ? (
                      <div className="px-5 py-5 text-[12px] text-muted flex items-center justify-center gap-2">
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        <span>Loading pages…</span>
                      </div>
                    ) : colPages.length === 0 ? (
                      <div className="px-5 py-4 text-[12px] text-muted">No pages recorded yet.</div>
                    ) : (
                      colPages.map((p) => (
                        <div key={p.id} className="px-4 sm:px-6 py-2 flex items-center justify-between gap-2 text-[12px] min-w-0">
                          <div className="min-w-0 flex-1">
                            <div className="flex items-center gap-1.5 min-w-0">
                              <span className="truncate font-medium text-ink">
                                {p.page_title || p.normalized_url}
                              </span>
                              {isSafeHttpUrl(p.normalized_url) && (
                                <a
                                  href={p.normalized_url}
                                  target="_blank"
                                  rel="noopener noreferrer"
                                  aria-label={`Open ${p.normalized_url}`}
                                  className="text-muted hover:text-ink shrink-0"
                                >
                                  <ExternalLink className="w-3 h-3" />
                                </a>
                              )}
                            </div>
                            <div className="text-[11px] font-mono text-muted truncate">
                              {p.normalized_url}
                            </div>
                            {(p.skip_reason || p.error_message) && (
                              <div className={`text-[11px] truncate ${p.error_message ? "text-red-600 dark:text-red-400" : "text-muted"}`}>
                                {p.error_message || p.skip_reason}
                              </div>
                            )}
                          </div>
                          <div className="flex items-center gap-2 shrink-0">
                            <span className={`text-[11px] capitalize ${statusPillClass(p.status)}`}>
                              {p.status}
                            </span>
                            {p.chunk_count > 0 && (
                              <span className="text-[11px] text-muted tabular-nums hidden sm:inline">
                                {p.chunk_count}ch
                              </span>
                            )}
                            <button
                              type="button"
                              onClick={() => void handleDeletePage(col.id, p.id)}
                              aria-label={`Delete page ${p.normalized_url}`}
                              className="h-6 w-6 rounded hover:bg-[var(--surface-hover)] text-muted hover:text-red-500 flex items-center justify-center cursor-pointer"
                            >
                              <Trash2 className="w-3 h-3" />
                            </button>
                          </div>
                        </div>
                      ))
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
