"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  Check,
  ChevronDown,
  ChevronUp,
  FileText,
  Loader2,
  RotateCcw,
  Square,
  X,
} from "@/components/icons";
import {
  cancelIngestionJob,
  deriveUnifiedStageRows,
  formatJobDuration,
  formatSourceTypeLabel,
  isJobActive,
  listIngestionJobs,
  mergeJobSnapshot,
  retryIngestionJob,
  streamIngestionJobsSSE,
  type UnifiedIngestionJob,
} from "@/lib/ingestionJobs";
import { formatUploadBytes } from "@/lib/uploadProgress";
import { GoogleDriveIcon } from "./GoogleDriveIcon";
import { GitHubMark } from "./GitHubConnectorCard";
import { NotionMark } from "./NotionConnectorCard";
import { GlobeMark } from "./WebKnowledgeImportCard";

const ACTIVE_UNIFIED_STATUSES_LOCAL = new Set(["queued", "running"]);
const DISMISS_STORAGE_PREFIX = "ragvion:dismissed_ingestion_jobs:";

function loadDismissedIds(workspaceId: string): Set<string> {
  if (typeof window === "undefined" || !workspaceId) return new Set();
  try {
    const raw = window.sessionStorage.getItem(`${DISMISS_STORAGE_PREFIX}${workspaceId}`);
    if (!raw) return new Set();
    const parsed = JSON.parse(raw);
    return new Set(Array.isArray(parsed) ? parsed.filter((x) => typeof x === "string") : []);
  } catch {
    return new Set();
  }
}

function saveDismissedIds(workspaceId: string, ids: Set<string>): void {
  if (typeof window === "undefined" || !workspaceId) return;
  try {
    window.sessionStorage.setItem(
      `${DISMISS_STORAGE_PREFIX}${workspaceId}`,
      JSON.stringify(Array.from(ids).slice(-100))
    );
  } catch {
    // Ignore storage quota issues
  }
}

/**
 * Shared single-connection hook powering all per-source ingestion activity panels.
 * Opens ONE SSE stream for the active workspace and hydrates from persisted DB rows
 * so browser refreshes immediately recover every running/recent job without extra streams.
 */
export function useUnifiedIngestionJobs({
  workspaceId,
  refreshSignal = 0,
  onJobCompleted,
}: {
  workspaceId: string;
  refreshSignal?: number;
  onJobCompleted?: (job: UnifiedIngestionJob) => void | Promise<void>;
}) {
  const [jobs, setJobs] = useState<UnifiedIngestionJob[]>([]);
  const [dismissedIds, setDismissedIds] = useState<Set<string>>(() => loadDismissedIds(workspaceId));
  const lastEventIdRef = useRef<string | undefined>(undefined);
  const prevStatusMapRef = useRef<Map<string, string>>(new Map());
  const onJobCompletedRef = useRef(onJobCompleted);
  onJobCompletedRef.current = onJobCompleted;

  useEffect(() => {
    setDismissedIds(loadDismissedIds(workspaceId));
    lastEventIdRef.current = undefined;
  }, [workspaceId]);

  const hydrateJobs = useCallback(async () => {
    if (!workspaceId) return;
    try {
      const res = await listIngestionJobs({ workspaceId, limit: 25 });
      setJobs((prev) => {
        let next = res.jobs;
        for (const p of prev) {
          if (!next.some((n) => n.id === p.id)) continue;
          next = mergeJobSnapshot(next, p);
        }
        return next;
      });
      for (const j of res.jobs) {
        prevStatusMapRef.current.set(j.id, j.status);
      }
    } catch {
      // Quietly tolerate transient network hiccups; SSE reconnect will recover state
    }
  }, [workspaceId]);

  useEffect(() => {
    void hydrateJobs();
  }, [hydrateJobs, refreshSignal]);

  useEffect(() => {
    if (!workspaceId) return;
    const controller = new AbortController();
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
    let cancelled = false;

    const connect = () => {
      if (cancelled) return;
      void streamIngestionJobsSSE({
        workspaceId,
        lastEventId: lastEventIdRef.current,
        signal: controller.signal,
        idleTimeoutMs: 45000,
        onJob: (incoming, eventId) => {
          if (cancelled) return;
          if (eventId) lastEventIdRef.current = eventId;
          const prevStatus = prevStatusMapRef.current.get(incoming.id);
          prevStatusMapRef.current.set(incoming.id, incoming.status);
          setJobs((prev) => mergeJobSnapshot(prev, incoming));
          if (
            prevStatus &&
            ACTIVE_UNIFIED_STATUSES_LOCAL.has(prevStatus) &&
            !ACTIVE_UNIFIED_STATUSES_LOCAL.has(incoming.status)
          ) {
            void onJobCompletedRef.current?.(incoming);
          }
        },
        onError: () => {
          if (!cancelled && !controller.signal.aborted) {
            reconnectTimer = setTimeout(connect, 2500);
          }
        },
      });
    };

    connect();
    return () => {
      cancelled = true;
      if (reconnectTimer !== null) clearTimeout(reconnectTimer);
      controller.abort();
    };
  }, [workspaceId]);

  const visibleJobs = useMemo(() => {
    const now = Date.now();
    return jobs.filter((j) => {
      if (isJobActive(j)) return true;
      if (dismissedIds.has(j.id)) return false;
      if (j.status === "completed" && j.completed_at) {
        const ageMs = now - new Date(j.completed_at).getTime();
        if (Number.isFinite(ageMs) && ageMs > 30 * 60 * 1000) return false;
      }
      return true;
    });
  }, [jobs, dismissedIds]);

  const dismissJob = useCallback(
    (id: string) => {
      setDismissedIds((prev) => {
        const next = new Set(prev);
        next.add(id);
        saveDismissedIds(workspaceId, next);
        return next;
      });
    },
    [workspaceId]
  );

  const dismissJobs = useCallback(
    (ids: string[]) => {
      if (ids.length === 0) return;
      setDismissedIds((prev) => {
        const next = new Set(prev);
        for (const id of ids) next.add(id);
        saveDismissedIds(workspaceId, next);
        return next;
      });
    },
    [workspaceId]
  );

  const cancelJob = useCallback(async (id: string) => {
    const updated = await cancelIngestionJob(id);
    setJobs((prev) => mergeJobSnapshot(prev, updated));
  }, []);

  const retryJob = useCallback(
    async (id: string) => {
      const updated = await retryIngestionJob(id);
      setJobs((prev) => mergeJobSnapshot(prev, updated));
      setDismissedIds((prev) => {
        if (!prev.has(updated.id)) return prev;
        const next = new Set(prev);
        next.delete(updated.id);
        saveDismissedIds(workspaceId, next);
        return next;
      });
    },
    [workspaceId]
  );

  return {
    jobs: visibleJobs,
    dismissJob,
    dismissJobs,
    cancelJob,
    retryJob,
  };
}

function SourceIcon({ sourceType }: { sourceType: string }) {
  if (sourceType === "google_drive") {
    return <GoogleDriveIcon className="w-4 h-4 shrink-0" />;
  }
  if (sourceType === "github") {
    return <GitHubMark className="w-4 h-4 text-ink shrink-0" />;
  }
  if (sourceType === "notion") {
    return <NotionMark className="w-4 h-4 text-ink shrink-0" />;
  }
  if (sourceType === "web" || sourceType === "sitemap" || sourceType === "crawl") {
    return <GlobeMark className="w-4 h-4 text-ink shrink-0" />;
  }
  return <FileText className="w-4 h-4 text-secondary shrink-0" />;
}

function StatusBadge({ status }: { status: string }) {
  if (status === "completed") {
    return (
      <span className="px-2 py-0.5 rounded-full text-[11px] font-medium border bg-emerald-500/12 text-emerald-700 dark:text-emerald-400 border-emerald-500/25">
        Indexed
      </span>
    );
  }
  if (status === "partially_completed") {
    return (
      <span className="px-2 py-0.5 rounded-full text-[11px] font-medium border bg-amber-500/12 text-amber-700 dark:text-amber-400 border-amber-500/25">
        Partial
      </span>
    );
  }
  if (status === "failed") {
    return (
      <span className="px-2 py-0.5 rounded-full text-[11px] font-medium border bg-red-500/12 text-red-600 dark:text-red-400 border-red-500/25">
        Failed
      </span>
    );
  }
  if (status === "cancelled") {
    return (
      <span className="px-2 py-0.5 rounded-full text-[11px] font-medium border bg-[var(--surface-stone)] text-muted border-[var(--border-subtle)]">
        Cancelled
      </span>
    );
  }
  return (
    <span className="px-2 py-0.5 rounded-full text-[11px] font-medium border bg-blue-500/12 text-blue-600 dark:text-blue-400 border-blue-500/25">
      {status === "queued" ? "Queued" : "Processing"}
    </span>
  );
}

function UnifiedJobCard({
  job,
  onCancel,
  onRetry,
  onDismiss,
}: {
  job: UnifiedIngestionJob;
  onCancel: (id: string) => Promise<void>;
  onRetry: (id: string) => Promise<void>;
  onDismiss: (id: string) => void;
}) {
  const active = isJobActive(job);
  const [expanded, setExpanded] = useState(active || job.status === "failed");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (job.status === "failed") setExpanded(true);
  }, [job.status]);

  const stages = useMemo(() => deriveUnifiedStageRows(job), [job]);
  const pct = job.status === "completed" ? 100 : Math.max(0, Math.min(99, Math.round(job.progress_pct || 0)));

  const barClass =
    job.status === "completed"
      ? "bg-emerald-500"
      : job.status === "partially_completed"
      ? "bg-amber-500"
      : job.status === "failed"
      ? "bg-red-500"
      : job.status === "cancelled"
      ? "bg-neutral-500"
      : "bg-[var(--accent-primary)]";

  const showBytes =
    typeof job.loaded_bytes === "number" &&
    typeof job.total_bytes === "number" &&
    job.total_bytes > 0 &&
    job.current_stage === "receiving";

  return (
    <div className="ragvion-section-reveal rounded-xl border border-[var(--border-subtle)] bg-paper px-3.5 sm:px-4 py-3 space-y-2.5 min-w-0">
      {/* Header Row */}
      <div className="flex items-start justify-between gap-2.5">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="w-7 h-7 rounded-lg bg-[var(--surface-stone)]/70 border border-[var(--border-subtle)] flex items-center justify-center shrink-0">
            <SourceIcon sourceType={job.source_type} />
          </div>
          <div className="min-w-0">
            <div className="text-[13px] font-semibold text-ink truncate" title={job.source_name}>
              {job.source_name}
            </div>
            <div className="text-[11px] text-muted flex flex-wrap items-center gap-x-1.5 tabular-nums">
              <span>{formatSourceTypeLabel(job.source_type)}</span>
              {job.chunking_strategy && (
                <>
                  <span aria-hidden="true">&middot;</span>
                  <span className="capitalize">{job.chunking_strategy}</span>
                </>
              )}
              {job.duration_ms > 0 && (
                <>
                  <span aria-hidden="true">&middot;</span>
                  <span>{formatJobDuration(job.duration_ms)}</span>
                </>
              )}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <StatusBadge status={job.status} />
          {job.can_cancel && (
            <button
              type="button"
              disabled={busy}
              onClick={async () => {
                setBusy(true);
                try {
                  await onCancel(job.id);
                } finally {
                  setBusy(false);
                }
              }}
              aria-label={`Cancel ${job.source_name}`}
              title="Cancel"
              className="h-6 px-2 rounded-md border border-[var(--border-subtle)] text-[11px] text-muted hover:text-ink hover:bg-[var(--surface-hover)] inline-flex items-center gap-1 cursor-pointer disabled:opacity-50"
            >
              <Square className="w-2.5 h-2.5" />
              <span className="hidden sm:inline">Cancel</span>
            </button>
          )}
          {job.can_retry && (
            <button
              type="button"
              disabled={busy}
              onClick={async () => {
                setBusy(true);
                try {
                  await onRetry(job.id);
                } finally {
                  setBusy(false);
                }
              }}
              aria-label={`Retry ${job.source_name}`}
              className="h-6 px-2 rounded-md border border-[var(--border-subtle)] text-[11px] font-medium text-ink hover:bg-[var(--surface-hover)] inline-flex items-center gap-1 cursor-pointer disabled:opacity-50"
            >
              <RotateCcw className="w-3 h-3" />
              <span>Retry</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            aria-label={expanded ? "Collapse details" : "Expand details"}
            aria-expanded={expanded}
            className="w-6 h-6 rounded-md text-muted hover:text-ink hover:bg-[var(--surface-hover)] flex items-center justify-center cursor-pointer"
          >
            {expanded ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          </button>
          {!active && (
            <button
              type="button"
              onClick={() => onDismiss(job.id)}
              aria-label={`Dismiss ${job.source_name}`}
              title="Dismiss"
              className="w-6 h-6 rounded-md text-muted hover:text-ink hover:bg-[var(--surface-hover)] flex items-center justify-center cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Live message + percentage */}
      <div className="flex items-center justify-between gap-2 text-[12px]">
        <span
          className={`truncate ${
            job.status === "failed" ? "text-red-600 dark:text-red-400 font-medium" : "text-secondary"
          }`}
          title={job.error_message || job.message || ""}
        >
          {job.error_message || job.message || "Processing..."}
        </span>
        <span className="tabular-nums font-medium text-ink shrink-0">
          {job.is_indeterminate && active ? "In progress" : `${pct}%`}
        </span>
      </div>

      {/* Progress Bar */}
      <div className="h-1.5 w-full rounded-full bg-[var(--surface-stone)] overflow-hidden">
        {job.is_indeterminate && active ? (
          <div className="h-full w-2/5 rounded-full bg-[var(--accent-primary)] animate-pulse" />
        ) : (
          <div
            className={`h-full rounded-full transition-[width] duration-300 ease-out ${barClass}`}
            style={{ width: `${Math.max(active ? 4 : job.status === "completed" ? 100 : 4, pct)}%` }}
          />
        )}
      </div>

      {/* Compact Real Stats Row */}
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-muted tabular-nums">
        {showBytes && (
          <span>
            {formatUploadBytes(job.loaded_bytes || 0)} / {formatUploadBytes(job.total_bytes || 0)}
          </span>
        )}
        {job.files_total > 1 && (
          <span>
            Files: <span className="text-ink font-medium">{job.files_processed} / {job.files_total}</span>
            {job.files_failed > 0 && (
              <span className="text-red-600 dark:text-red-400"> ({job.files_failed} failed)</span>
            )}
          </span>
        )}
        {typeof job.total_pages === "number" && job.total_pages > 0 && (
          <span>
            Pages: <span className="text-ink font-medium">{Math.min(job.pages_processed, job.total_pages)} / {job.total_pages}</span>
          </span>
        )}
        {job.total_chunks > 0 && (
          <span>
            Chunks: <span className="text-ink font-medium">{job.total_chunks}</span>
          </span>
        )}
        {job.total_chunks > 0 && (
          <span>
            Embeddings: <span className="text-ink font-medium">{job.embeddings_generated} / {job.total_chunks}</span>
            {job.total_embedding_batches > 1 && active && job.current_stage === "embedding"
              ? ` (batch ${job.embedding_batch}/${job.total_embedding_batches})`
              : ""}
          </span>
        )}
        {job.total_vectors > 0 && (
          <span>
            Vectors: <span className="text-ink font-medium">{job.indexed_vectors} / {job.total_vectors}</span>
          </span>
        )}
      </div>

      {/* Expandable 7-Stage Pipeline + Item Breakdown */}
      {expanded && (
        <div className="pt-2 border-t border-[var(--border-subtle)]/70 space-y-2.5">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-4 gap-y-1.5">
            {stages.map((st) => (
              <div key={st.key} className="flex items-center gap-2 text-[11.5px]">
                {st.status === "completed" ? (
                  <span className="w-4 h-4 rounded-full bg-emerald-500/20 text-emerald-600 dark:text-emerald-400 flex items-center justify-center shrink-0">
                    <Check className="w-2.5 h-2.5" />
                  </span>
                ) : st.status === "active" ? (
                  <span className="w-4 h-4 flex items-center justify-center text-blue-600 dark:text-blue-400 shrink-0">
                    <Loader2 className="w-3 h-3 animate-spin" />
                  </span>
                ) : st.status === "failed" ? (
                  <span className="w-4 h-4 rounded-full bg-red-500/20 text-red-600 dark:text-red-400 flex items-center justify-center shrink-0">
                    <AlertCircle className="w-3 h-3" />
                  </span>
                ) : (
                  <span className="w-4 h-4 rounded-full border border-[var(--border-subtle)] shrink-0" />
                )}
                <span
                  className={
                    st.status === "completed"
                      ? "text-emerald-700 dark:text-emerald-400"
                      : st.status === "active"
                      ? "text-ink font-medium"
                      : st.status === "failed"
                      ? "text-red-600 dark:text-red-400 font-medium"
                      : "text-muted"
                  }
                >
                  {st.label}
                </span>
              </div>
            ))}
          </div>

          {job.items && job.items.length > 0 && (
            <div className="max-h-36 overflow-y-auto rounded-lg border border-[var(--border-subtle)]/70 bg-alabaster/40 divide-y divide-[var(--border-subtle)]/50">
              {job.items.map((it) => (
                <div key={it.key} className="px-2.5 py-1.5 flex items-center justify-between gap-2 text-[11px] min-w-0">
                  <span className="truncate text-ink" title={it.error || it.name}>
                    {it.name}
                  </span>
                  <div className="flex items-center gap-2 shrink-0 tabular-nums">
                    {it.chunks > 0 && <span className="text-muted">{it.chunks} ch</span>}
                    <span
                      className={`capitalize ${
                        it.status === "completed"
                          ? "text-emerald-700 dark:text-emerald-400"
                          : it.status === "failed"
                          ? "text-red-600 dark:text-red-400"
                          : it.status === "processing"
                          ? "text-blue-600 dark:text-blue-400"
                          : "text-muted"
                      }`}
                    >
                      {it.status}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

interface UnifiedIngestionMonitorProps {
  workspaceId?: string;
  refreshSignal?: number;
  onJobCompleted?: (job: UnifiedIngestionJob) => void | Promise<void>;
  /** Controlled mode: pass pre-filtered jobs from `useUnifiedIngestionJobs()` so one SSE stream feeds all source cards. */
  jobs?: UnifiedIngestionJob[];
  onCancelJob?: (id: string) => Promise<void>;
  onRetryJob?: (id: string) => Promise<void>;
  onDismissJob?: (id: string) => void;
  onDismissJobs?: (ids: string[]) => void;
  title?: string;
  embedded?: boolean;
}

function StandaloneIngestionMonitor({
  workspaceId = "",
  refreshSignal = 0,
  onJobCompleted,
  title,
  embedded,
}: UnifiedIngestionMonitorProps) {
  const state = useUnifiedIngestionJobs({ workspaceId, refreshSignal, onJobCompleted });
  return (
    <IngestionActivityList
      jobs={state.jobs}
      onCancelJob={state.cancelJob}
      onRetryJob={state.retryJob}
      onDismissJob={state.dismissJob}
      onDismissJobs={state.dismissJobs}
      title={title}
      embedded={embedded}
    />
  );
}

function IngestionActivityList({
  jobs,
  onCancelJob,
  onRetryJob,
  onDismissJob,
  onDismissJobs,
  title = "Ingestion Activity",
  embedded = false,
}: {
  jobs: UnifiedIngestionJob[];
  onCancelJob: (id: string) => Promise<void>;
  onRetryJob: (id: string) => Promise<void>;
  onDismissJob: (id: string) => void;
  onDismissJobs?: (ids: string[]) => void;
  title?: string;
  embedded?: boolean;
}) {
  const [collapsed, setCollapsed] = useState(false);

  const activeCount = useMemo(() => jobs.filter(isJobActive).length, [jobs]);
  const finishedIds = useMemo(() => jobs.filter((j) => !isJobActive(j)).map((j) => j.id), [jobs]);

  if (jobs.length === 0) return null;

  const containerClass = embedded
    ? "bg-alabaster/35 border-b border-[var(--border-subtle)] overflow-hidden"
    : "rounded-2xl border border-[var(--border-subtle)] bg-alabaster/40 overflow-hidden";

  return (
    <section aria-label={title} className={containerClass}>
      <div className="px-3.5 sm:px-4 py-2 flex items-center justify-between gap-2 border-b border-[var(--border-subtle)]/70">
        <button
          type="button"
          onClick={() => setCollapsed((v) => !v)}
          className="flex items-center gap-2 min-w-0 text-left cursor-pointer"
          aria-expanded={!collapsed}
        >
          {activeCount > 0 ? (
            <Loader2 className="w-3.5 h-3.5 animate-spin text-blue-500 shrink-0" />
          ) : (
            <Check className="w-3.5 h-3.5 text-emerald-500 shrink-0" />
          )}
          <span className="text-[12px] font-semibold text-ink truncate">{title}</span>
          <span className="text-[11px] text-muted tabular-nums shrink-0">
            {activeCount > 0 ? `${activeCount} active` : `${finishedIds.length} finished`}
          </span>
        </button>

        <div className="flex items-center gap-2 shrink-0">
          {finishedIds.length > 0 && (
            <button
              type="button"
              onClick={() => {
                if (onDismissJobs) onDismissJobs(finishedIds);
                else finishedIds.forEach(onDismissJob);
              }}
              className="text-[11px] font-medium text-muted hover:text-ink transition-colors cursor-pointer"
            >
              Clear finished
            </button>
          )}
          <button
            type="button"
            onClick={() => setCollapsed((v) => !v)}
            aria-label={collapsed ? "Show ingestion jobs" : "Hide ingestion jobs"}
            className="w-6 h-6 rounded-md text-muted hover:text-ink hover:bg-[var(--surface-hover)] flex items-center justify-center cursor-pointer"
          >
            {collapsed ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronUp className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>

      {!collapsed && (
        <div className="p-3 space-y-2">
          {jobs.map((job) => (
            <UnifiedJobCard
              key={job.id}
              job={job}
              onCancel={onCancelJob}
              onRetry={onRetryJob}
              onDismiss={onDismissJob}
            />
          ))}
        </div>
      )}
    </section>
  );
}

export function UnifiedIngestionMonitor(props: UnifiedIngestionMonitorProps) {
  if (props.jobs !== undefined) {
    return (
      <IngestionActivityList
        jobs={props.jobs}
        onCancelJob={props.onCancelJob ?? (async () => {})}
        onRetryJob={props.onRetryJob ?? (async () => {})}
        onDismissJob={props.onDismissJob ?? (() => {})}
        onDismissJobs={props.onDismissJobs}
        title={props.title}
        embedded={props.embedded}
      />
    );
  }
  return <StandaloneIngestionMonitor {...props} />;
}
