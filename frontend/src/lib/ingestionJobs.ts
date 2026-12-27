/**
 * Unified Real-Time Ingestion Jobs Client & SSE Protocol Parser.
 *
 * Connects to `/api/v1/ingestion` — single source of truth shared across
 * local uploads, Google Drive, GitHub, Web URL, Sitemap, Website Crawl,
 * and future connectors.
 */

export type UnifiedSourceType =
  | "local"
  | "google_drive"
  | "github"
  | "notion"
  | "web"
  | "sitemap"
  | "crawl"
  | string;

export type UnifiedJobStatus =
  | "queued"
  | "running"
  | "completed"
  | "partially_completed"
  | "failed"
  | "cancelled";

export type CanonicalStageKey =
  | "receiving"
  | "extraction"
  | "cleaning"
  | "chunking"
  | "embedding"
  | "indexing"
  | "finalizing";

export interface UnifiedIngestionJobItem {
  key: string;
  name: string;
  status: string;
  stage?: string | null;
  document_id?: string | null;
  chunks: number;
  error?: string | null;
}

export interface UnifiedIngestionJob {
  id: string;
  event_id: string;
  seq: number;
  owner_id: string;
  workspace_id: string;
  source_type: UnifiedSourceType;
  source_name: string;
  source_ref_id?: string | null;
  document_id?: string | null;
  parent_job_id?: string | null;
  status: UnifiedJobStatus | string;
  current_stage: string;
  progress_pct: number;
  is_indeterminate: boolean;
  message?: string | null;
  chunking_strategy?: string | null;
  embedding_model?: string | null;
  loaded_bytes?: number | null;
  total_bytes?: number | null;
  pages_processed: number;
  total_pages?: number | null;
  files_total: number;
  files_processed: number;
  files_succeeded: number;
  files_skipped: number;
  files_failed: number;
  total_chunks: number;
  embeddings_generated: number;
  embedding_batch: number;
  total_embedding_batches: number;
  indexed_vectors: number;
  total_vectors: number;
  duration_ms: number;
  items: UnifiedIngestionJobItem[];
  error_stage?: string | null;
  error_message?: string | null;
  cancel_requested: boolean;
  can_cancel: boolean;
  can_retry: boolean;
  created_at: string;
  started_at?: string | null;
  completed_at?: string | null;
  updated_at: string;
}

export interface UnifiedIngestionJobListResponse {
  jobs: UnifiedIngestionJob[];
  active_count: number;
}

export interface UnifiedStageRow {
  key: CanonicalStageKey;
  label: string;
  status: "pending" | "active" | "completed" | "failed";
}

export const ACTIVE_UNIFIED_STATUSES = new Set(["queued", "running"]);
export const TERMINAL_UNIFIED_STATUSES = new Set([
  "completed",
  "partially_completed",
  "failed",
  "cancelled",
]);

export const CANONICAL_STAGE_DEFS: ReadonlyArray<{
  key: CanonicalStageKey;
  label: string;
}> = [
  { key: "receiving", label: "Receiving content" },
  { key: "extraction", label: "Extracting content" },
  { key: "cleaning", label: "Text cleaning" },
  { key: "chunking", label: "Chunking" },
  { key: "embedding", label: "Generating embeddings" },
  { key: "indexing", label: "Qdrant indexing" },
  { key: "finalizing", label: "Finalization" },
];

const STAGE_ORDER: Record<string, number> = {
  receiving: 0,
  extraction: 1,
  cleaning: 2,
  chunking: 3,
  embedding: 4,
  indexing: 5,
  finalizing: 6,
  completed: 7,
};

export function isJobActive(job: Pick<UnifiedIngestionJob, "status">): boolean {
  return ACTIVE_UNIFIED_STATUSES.has(job.status);
}

export function deriveUnifiedStageRows(job: UnifiedIngestionJob): UnifiedStageRow[] {
  const isCompleted = job.status === "completed" || job.status === "partially_completed";
  const isFailed = job.status === "failed";
  const isCancelled = job.status === "cancelled";

  const currentIdx =
    job.current_stage in STAGE_ORDER ? STAGE_ORDER[job.current_stage] : 0;
  const failKey = job.error_stage && job.error_stage in STAGE_ORDER ? job.error_stage : job.current_stage;
  const failIdx = failKey in STAGE_ORDER ? STAGE_ORDER[failKey] : currentIdx;

  return CANONICAL_STAGE_DEFS.map((def, idx) => {
    let status: UnifiedStageRow["status"] = "pending";
    if (isCompleted) {
      status = "completed";
    } else if (isFailed || isCancelled) {
      if (idx < failIdx) status = "completed";
      else if (idx === failIdx) status = "failed";
      else status = "pending";
    } else if (idx < currentIdx) {
      status = "completed";
    } else if (idx === currentIdx) {
      status = "active";
    }
    return { key: def.key, label: def.label, status };
  });
}

export function formatSourceTypeLabel(sourceType: string): string {
  switch (sourceType) {
    case "local":
      return "Local Upload";
    case "google_drive":
      return "Google Drive";
    case "github":
      return "GitHub";
    case "notion":
      return "Notion";
    case "web":
      return "Web URL";
    case "sitemap":
      return "Sitemap";
    case "crawl":
      return "Website Crawl";
    default:
      return sourceType.replace(/_/g, " ");
  }
}

export function formatJobDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return "0s";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  const sec = ms / 1000;
  if (sec < 60) return `${sec.toFixed(sec < 10 ? 1 : 0)}s`;
  const min = Math.floor(sec / 60);
  return `${min}m ${Math.round(sec % 60)}s`;
}

/**
 * Merge a freshly received job snapshot into an existing map while enforcing
 * strict per-job monotonic `seq` deduplication so duplicate/replayed SSE frames
 * can never regress UI state.
 */
export function mergeJobSnapshot(
  prev: UnifiedIngestionJob[],
  incoming: UnifiedIngestionJob
): UnifiedIngestionJob[] {
  const idx = prev.findIndex((j) => j.id === incoming.id);
  if (idx === -1) {
    return [incoming, ...prev];
  }
  const existing = prev[idx];
  if ((incoming.seq ?? 0) < (existing.seq ?? 0)) {
    return prev;
  }
  if ((incoming.seq ?? 0) === (existing.seq ?? 0) && incoming.updated_at <= existing.updated_at) {
    return prev;
  }
  const next = prev.slice();
  next[idx] = {
    ...incoming,
    // Never visually regress progress during normal active updates
    progress_pct:
      isJobActive(incoming) && isJobActive(existing)
        ? Math.max(existing.progress_pct, incoming.progress_pct)
        : incoming.progress_pct,
  };
  return next;
}

export interface ParsedJobSseFrame {
  id?: string;
  job: UnifiedIngestionJob;
}

export function parseUnifiedJobSseChunk(buffer: string): {
  frames: ParsedJobSseFrame[];
  remainder: string;
} {
  const frames: ParsedJobSseFrame[] = [];
  const normalized = buffer.replace(/\r\n/g, "\n");
  const blocks = normalized.split("\n\n");
  const remainder = blocks.pop() ?? "";

  for (const block of blocks) {
    if (!block || block.trim().startsWith(":")) continue;
    let eventId: string | undefined;
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("id:")) {
        eventId = line.slice(3).trim();
      } else if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (!dataLines.length || (eventName !== "job" && eventName !== "message")) continue;
    try {
      const parsed = JSON.parse(dataLines.join("\n")) as UnifiedIngestionJob;
      if (parsed && typeof parsed.id === "string") {
        frames.push({ id: eventId || parsed.event_id, job: parsed });
      }
    } catch {
      // Ignore malformed SSE payload
    }
  }
  return { frames, remainder };
}

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8001/api/v1";

export async function listIngestionJobs(params: {
  workspaceId?: string;
  activeOnly?: boolean;
  limit?: number;
} = {}): Promise<UnifiedIngestionJobListResponse> {
  const qs = new URLSearchParams();
  if (params.workspaceId) qs.set("workspace_id", params.workspaceId);
  if (params.activeOnly) qs.set("active_only", "true");
  if (params.limit) qs.set("limit", String(params.limit));
  const query = qs.toString();
  const res = await fetch(`${API_BASE}/ingestion/jobs${query ? `?${query}` : ""}`, {
    method: "GET",
    credentials: "include",
    cache: "no-store",
  });
  if (!res.ok) {
    throw new Error(`Failed to fetch ingestion jobs (HTTP ${res.status})`);
  }
  return (await res.json()) as UnifiedIngestionJobListResponse;
}

export async function getIngestionJob(jobId: string): Promise<UnifiedIngestionJob> {
  const res = await fetch(`${API_BASE}/ingestion/jobs/${encodeURIComponent(jobId)}`, {
    method: "GET",
    credentials: "include",
    cache: "no-store",
  });
  if (!res.ok) {
    throw new Error(`Failed to fetch ingestion job (HTTP ${res.status})`);
  }
  return (await res.json()) as UnifiedIngestionJob;
}

export async function cancelIngestionJob(jobId: string): Promise<UnifiedIngestionJob> {
  const res = await fetch(`${API_BASE}/ingestion/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: "POST",
    credentials: "include",
  });
  if (!res.ok) {
    const detail = await res.text().catch(() => "");
    throw new Error(detail || `Failed to cancel job (HTTP ${res.status})`);
  }
  return (await res.json()) as UnifiedIngestionJob;
}

export async function retryIngestionJob(jobId: string): Promise<UnifiedIngestionJob> {
  const res = await fetch(`${API_BASE}/ingestion/jobs/${encodeURIComponent(jobId)}/retry`, {
    method: "POST",
    credentials: "include",
  });
  if (!res.ok) {
    const detail = await res.text().catch(() => "");
    throw new Error(detail || `Failed to retry job (HTTP ${res.status})`);
  }
  return (await res.json()) as UnifiedIngestionJob;
}

export async function streamIngestionJobsSSE(options: {
  workspaceId?: string;
  jobId?: string;
  lastEventId?: string;
  signal?: AbortSignal;
  idleTimeoutMs?: number;
  onJob: (job: UnifiedIngestionJob, eventId?: string) => void;
  onError?: (err: Error) => void;
}): Promise<void> {
  const idleTimeoutMs = options.idleTimeoutMs ?? 45000;
  const localController = new AbortController();
  const externalSignal = options.signal;
  const abortFromExternal = () => localController.abort();
  if (externalSignal) {
    if (externalSignal.aborted) return;
    externalSignal.addEventListener("abort", abortFromExternal, { once: true });
  }

  const qs = new URLSearchParams();
  if (!options.jobId && options.workspaceId) qs.set("workspace_id", options.workspaceId);
  const query = qs.toString();
  const url = options.jobId
    ? `${API_BASE}/ingestion/jobs/${encodeURIComponent(options.jobId)}/stream`
    : `${API_BASE}/ingestion/stream${query ? `?${query}` : ""}`;

  const headers: Record<string, string> = { Accept: "text/event-stream" };
  if (options.lastEventId) {
    headers["Last-Event-ID"] = options.lastEventId;
  }

  let reader: ReadableStreamDefaultReader<Uint8Array> | null = null;
  let idleTimer: ReturnType<typeof setTimeout> | null = null;
  const resetIdle = () => {
    if (idleTimer !== null) clearTimeout(idleTimer);
    idleTimer = setTimeout(() => localController.abort(), idleTimeoutMs);
  };

  try {
    resetIdle();
    const res = await fetch(url, {
      method: "GET",
      credentials: "include",
      headers,
      signal: localController.signal,
    });
    if (!res.ok || !res.body) {
      throw new Error(`Ingestion event stream unavailable (HTTP ${res.status})`);
    }
    reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (!localController.signal.aborted) {
      resetIdle();
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const { frames, remainder } = parseUnifiedJobSseChunk(buffer);
      buffer = remainder;
      for (const frame of frames) {
        options.onJob(frame.job, frame.id);
      }
    }
  } catch (err) {
    if (!externalSignal?.aborted) {
      options.onError?.(err instanceof Error ? err : new Error(String(err)));
    }
  } finally {
    if (idleTimer !== null) clearTimeout(idleTimer);
    if (externalSignal) {
      externalSignal.removeEventListener("abort", abortFromExternal);
    }
    if (reader) {
      await reader.cancel().catch(() => {});
    }
  }
}
