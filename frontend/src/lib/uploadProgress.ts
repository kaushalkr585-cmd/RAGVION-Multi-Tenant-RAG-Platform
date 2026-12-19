import type { ChunkingStrategy, ManagedDocument, UploadTransferItem } from "./types";

export const TERMINAL_DOCUMENT_STATUSES = new Set([
  "completed",
  "failed",
  "cancelled",
  "deleted",
]);

export interface IngestionProgressEvent {
  document_id: string;
  filename: string;
  user_id?: string;
  workspace_id?: string;
  phase: "upload" | "ingestion" | string;
  status: string;
  stage: string;
  progress: number | null;
  loaded_bytes?: number | null;
  total_bytes?: number | null;
  total_chunks?: number | null;
  processed_chunks?: number | null;
  message?: string | null;
  error_details?: string | null;
  timestamp?: string | null;
}

export interface BatchProgressSummary {
  total: number;
  completed: number;
  processing: number;
  uploading: number;
  pending: number;
  failed: number;
  cancelled: number;
  overallPct: number;
  hasIndeterminate: boolean;
}

export const ACTIVE_PROCESSING_STATUSES = new Set([
  "uploaded",
  "validating",
  "queued",
  "processing",
  "downloading",
  "document_received",
  "extracting",
  "cleaning",
  "chunking",
  "embedding",
  "indexing",
  "finalizing",
]);

export type PipelineStepState = "completed" | "active" | "pending" | "failed";

export interface DerivedPipelineStep {
  key: string;
  stepNumber: number;
  label: string;
  detail?: string;
  state: PipelineStepState;
}

export interface DerivedDocumentPipelineView {
  headline: string;
  badgeLabel: string;
  badgeTone: "blue" | "emerald" | "red" | "neutral";
  progressPct: number;
  progressIndeterminate: boolean;
  steps: DerivedPipelineStep[];
  isTerminal: boolean;
}

export function isDocumentTerminalStatus(status?: string | null): boolean {
  return Boolean(status && TERMINAL_DOCUMENT_STATUSES.has(status));
}

export function isDocumentActivelyProcessing(status?: string | null): boolean {
  return Boolean(status && ACTIVE_PROCESSING_STATUSES.has(status));
}

export function formatUploadBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(1)} KB`;
  const mb = kb / 1024;
  return `${mb >= 10 || Number.isInteger(mb) ? mb.toFixed(1).replace(/\.0$/, "") : mb.toFixed(1)} MB`;
}

export function formatDocumentTypeLabel(filename: string, fileType?: string | null): string {
  const match = (filename || "").match(/\.([a-z0-9]+)$/i);
  if (match) return match[1].toUpperCase();
  if (fileType) return String(fileType).replace(/^\./, "").toUpperCase();
  return "FILE";
}

export function computeUploadPercentage(loadedBytes: number, totalBytes: number): number {
  if (!Number.isFinite(totalBytes) || totalBytes <= 0) return 0;
  const raw = Math.round((Math.max(0, loadedBytes) / totalBytes) * 100);
  return Math.max(0, Math.min(100, raw));
}

export function createUploadTransferItem(params: {
  localId: string;
  workspaceId: string;
  filename: string;
  fileType?: string;
  fileSizeBytes: number;
  strategy: ChunkingStrategy;
  idempotencyKey: string;
}): UploadTransferItem {
  return {
    localId: params.localId,
    workspaceId: params.workspaceId,
    filename: params.filename,
    fileType: params.fileType || formatDocumentTypeLabel(params.filename),
    fileSizeBytes: params.fileSizeBytes,
    strategy: params.strategy,
    phase: "uploading",
    loadedBytes: 0,
    totalBytes: params.fileSizeBytes,
    uploadPercentage: 0,
    idempotencyKey: params.idempotencyKey,
    errorMessage: null,
  };
}

export function applyUploadTransferProgress(
  item: UploadTransferItem,
  loadedBytes: number,
  totalBytes: number
): UploadTransferItem {
  const safeTotal = totalBytes > 0 ? totalBytes : item.fileSizeBytes;
  const clampedLoaded = Math.max(0, Math.min(safeTotal || loadedBytes, loadedBytes));
  return {
    ...item,
    loadedBytes: clampedLoaded,
    totalBytes: safeTotal,
    uploadPercentage: computeUploadPercentage(clampedLoaded, safeTotal),
  };
}

const CANONICAL_STAGE_INDEX: Record<string, number> = {
  downloading: 0,
  document_received: 0,
  uploaded: 0,
  queued: 0,
  validating: 0,
  pdf_extraction: 0,
  document_extraction: 0,
  extracting: 0,
  text_cleaning: 1,
  cleaning: 1,
  chunk_generation: 2,
  chunking: 2,
  embedding_generation: 3,
  embedding: 3,
  qdrant_indexing: 4,
  indexing: 4,
  finalizing: 5,
  ready: 5,
  completed: 5,
};

function inferStageKey(doc: Pick<ManagedDocument, "status" | "currentStage" | "progressPct">): string {
  if (doc.status === "completed") return "ready";
  if (doc.currentStage && doc.currentStage in CANONICAL_STAGE_INDEX) {
    return doc.currentStage;
  }
  if (doc.status in CANONICAL_STAGE_INDEX) {
    return doc.status;
  }
  const pct = Number(doc.progressPct || 0);
  if (pct >= 100) return "ready";
  if (pct >= 95) return "finalizing";
  if (pct >= 80) return "qdrant_indexing";
  if (pct >= 35) return "embedding_generation";
  if (pct >= 30) return "chunk_generation";
  if (pct >= 25) return "text_cleaning";
  return doc.status === "processing" ? "pdf_extraction" : "queued";
}

export function derivePipelineView(doc: ManagedDocument): DerivedDocumentPipelineView {
  const isPdf = formatDocumentTypeLabel(doc.filename, doc.fileType) === "PDF";
  const extractLabel = isPdf ? "PDF extracted" : "Document extracted";
  const totalChunks = Math.max(0, Number(doc.totalChunks || 0));
  const processedChunks = Math.max(0, Number(doc.processedChunks || 0));
  const clampedPct = Math.max(0, Math.min(100, Math.round(Number(doc.progressPct || 0))));
  const isIndeterminate = Boolean(doc.progressIndeterminate) && doc.status !== "completed" && doc.status !== "failed" && doc.status !== "cancelled";

  const stageKey = inferStageKey(doc);
  const stageIdx = CANONICAL_STAGE_INDEX[stageKey] ?? 0;

  const isFailed = doc.status === "failed";
  const isCancelled = doc.status === "cancelled";
  const isCompleted = doc.status === "completed";
  const isQueued = doc.status === "queued" || doc.status === "uploaded";

  // Infer failure step index from progressPct if currentStage wasn't preserved before failure
  const failedAtIdx = isFailed
    ? doc.currentStage && doc.currentStage in CANONICAL_STAGE_INDEX
      ? CANONICAL_STAGE_INDEX[doc.currentStage]
      : clampedPct >= 95
      ? 5
      : clampedPct >= 80
      ? 4
      : clampedPct >= 35
      ? 3
      : clampedPct >= 30
      ? 2
      : clampedPct >= 25
      ? 1
      : 0
    : stageIdx;

  const baseDefs = [
    { key: "extracting", label: extractLabel },
    { key: "cleaning", label: "Text cleaned" },
    {
      key: "chunking",
      label: totalChunks > 0 ? `Chunks generated · ${totalChunks}` : "Chunks generated",
    },
    { key: "embedding", label: "Generating embeddings" },
    { key: "indexing", label: "Qdrant indexing" },
    { key: "ready", label: stageKey === "finalizing" && !isCompleted ? "Finalizing metadata" : "Ready for RAG" },
  ];

  const steps: DerivedPipelineStep[] = baseDefs.map((def, idx) => {
    let state: PipelineStepState = "pending";
    if (isCompleted) {
      state = "completed";
    } else if (isFailed || isCancelled) {
      if (idx < failedAtIdx) state = "completed";
      else if (idx === failedAtIdx) state = "failed";
      else state = "pending";
    } else if (isQueued) {
      state = idx === 0 ? "active" : "pending";
    } else {
      if (idx < stageIdx) state = "completed";
      else if (idx === stageIdx) state = "active";
      else state = "pending";
    }

    let detail: string | undefined;
    if (idx === 3 && totalChunks > 0 && (state === "active" || state === "completed" || state === "failed")) {
      const done = isCompleted ? totalChunks : Math.min(totalChunks, processedChunks);
      detail = `${done} / ${totalChunks} chunks`;
    }

    return {
      key: def.key,
      stepNumber: idx + 1,
      label: def.label,
      detail,
      state,
    };
  });

  if (isCompleted) {
    return {
      headline: "Document ready",
      badgeLabel: "Ready",
      badgeTone: "emerald",
      progressPct: 100,
      progressIndeterminate: false,
      steps,
      isTerminal: true,
    };
  }
  if (isFailed) {
    return {
      headline: doc.errorDetails || doc.statusMessage || "Processing failed",
      badgeLabel: "Failed",
      badgeTone: "red",
      progressPct: clampedPct,
      progressIndeterminate: false,
      steps,
      isTerminal: true,
    };
  }
  if (isCancelled) {
    return {
      headline: "Processing cancelled",
      badgeLabel: "Cancelled",
      badgeTone: "neutral",
      progressPct: clampedPct,
      progressIndeterminate: false,
      steps,
      isTerminal: true,
    };
  }
  if (isQueued) {
    return {
      headline:
        doc.statusMessage ||
        (doc.retryCount && doc.retryCount > 0
          ? `Retrying (attempt ${doc.retryCount})...`
          : "Queued for processing"),
      badgeLabel: "Queued",
      badgeTone: "neutral",
      progressPct: isIndeterminate ? 0 : Math.max(5, clampedPct),
      progressIndeterminate: isIndeterminate,
      steps,
      isTerminal: false,
    };
  }

  const headlineMap: Record<number, string> = {
    0:
      stageKey === "downloading"
        ? "Downloading from Google Drive..."
        : stageKey === "document_received"
        ? "Document received on server"
        : isPdf
        ? "Extracting PDF text"
        : "Extracting document text",
    1: "Cleaning extracted text",
    2: "Generating chunks",
    3: "Generating embeddings",
    4: "Qdrant indexing",
    5: stageKey === "finalizing" ? "Finalizing document metadata..." : "Ready for RAG",
  };

  return {
    headline: doc.statusMessage || headlineMap[stageIdx] || "Processing document",
    badgeLabel: stageKey === "downloading" ? "Downloading" : "Processing",
    badgeTone: "blue",
    progressPct: isIndeterminate ? 0 : clampedPct,
    progressIndeterminate: isIndeterminate,
    steps,
    isTerminal: false,
  };
}

export interface BackendDocumentStatusPayload {
  document_id: string;
  job_id?: string | null;
  filename: string;
  status: ManagedDocument["status"];
  current_stage?: string | null;
  progress_pct: number;
  progress_percentage?: number;
  chunk_count: number;
  total_chunks?: number;
  processed_chunks?: number;
  retry_count?: number;
  chunking_strategy?: ChunkingStrategy;
  error_details?: string | null;
  error_message?: string | null;
  started_at?: string | null;
  completed_at?: string | null;
}

export function mergeDocumentStatusUpdate(
  doc: ManagedDocument,
  st: BackendDocumentStatusPayload
): ManagedDocument {
  const nextProgress =
    typeof st.progress_percentage === "number" ? st.progress_percentage : st.progress_pct;
  const nextTotalChunks =
    typeof st.total_chunks === "number" && st.total_chunks > 0
      ? st.total_chunks
      : st.chunk_count ?? doc.totalChunks;
  return {
    ...doc,
    status: st.status,
    currentStage: st.current_stage ?? doc.currentStage,
    progressPct: nextProgress,
    totalChunks: nextTotalChunks,
    processedChunks:
      typeof st.processed_chunks === "number" ? st.processed_chunks : doc.processedChunks,
    retryCount: typeof st.retry_count === "number" ? st.retry_count : doc.retryCount,
    jobId: st.job_id ?? doc.jobId,
    strategy: st.chunking_strategy || doc.strategy,
    errorDetails: st.error_message ?? st.error_details ?? null,
    startedAt: st.started_at ?? doc.startedAt,
    completedAt: st.completed_at ?? doc.completedAt,
    selected: st.status === "completed" ? true : doc.selected,
  };
}

export function applyIngestionProgressEvent(
  doc: ManagedDocument,
  evt: IngestionProgressEvent
): ManagedDocument {
  if (!evt || evt.document_id !== doc.id) return doc;
  // Never regress a completed document back to a non-terminal state
  if (doc.status === "completed" && evt.status !== "completed") {
    return doc;
  }
  const normalizedStatus = (evt.status || doc.status) as ManagedDocument["status"];
  const isCompleted = normalizedStatus === "completed";
  const isTerminal = isDocumentTerminalStatus(normalizedStatus);
  const nextPct =
    typeof evt.progress === "number" && Number.isFinite(evt.progress)
      ? Math.max(0, Math.min(isCompleted ? 100 : 99, Math.round(evt.progress)))
      : isCompleted
      ? 100
      : doc.progressPct;
  const nextTotalChunks =
    typeof evt.total_chunks === "number" && evt.total_chunks >= 0
      ? evt.total_chunks
      : doc.totalChunks;
  const nextProcessedChunks =
    typeof evt.processed_chunks === "number" && evt.processed_chunks >= 0
      ? evt.processed_chunks
      : doc.processedChunks;

  return {
    ...doc,
    status: normalizedStatus,
    currentStage: evt.stage || doc.currentStage,
    progressPct: nextPct,
    progressIndeterminate: !isTerminal && evt.progress === null,
    statusMessage: evt.message ?? doc.statusMessage ?? null,
    uploadCompleted: evt.phase === "ingestion" ? true : evt.phase === "upload" && evt.status === "upload_completed" ? true : doc.uploadCompleted,
    totalChunks: nextTotalChunks,
    processedChunks: nextProcessedChunks,
    errorDetails: evt.error_details ?? (normalizedStatus === "failed" ? evt.message ?? doc.errorDetails : null),
    selected: isCompleted ? true : doc.selected,
  };
}

export function parseSseProgressChunk(buffer: string): {
  events: IngestionProgressEvent[];
  remainder: string;
} {
  const events: IngestionProgressEvent[] = [];
  const normalized = buffer.replace(/\r\n/g, "\n");
  const blocks = normalized.split("\n\n");
  const remainder = blocks.pop() ?? "";

  for (const block of blocks) {
    if (!block || block.trim().startsWith(":")) continue;
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (dataLines.length === 0) continue;
    if (eventName !== "progress" && eventName !== "message") continue;
    try {
      const parsed = JSON.parse(dataLines.join("\n")) as IngestionProgressEvent;
      if (parsed && typeof parsed.document_id === "string") {
        events.push(parsed);
      }
    } catch {
      // Ignore malformed SSE payload frames
    }
  }
  return { events, remainder };
}

/**
 * Size-weighted two-phase batch progress.
 * Phase 1 (transfer) accounts for 35% of an item's total weight;
 * Phase 2 (backend ingestion) accounts for 65%.
 */
export function computeWeightedBatchProgress(
  transfers: UploadTransferItem[],
  docs: ManagedDocument[]
): BatchProgressSummary {
  const visibleTransfers = transfers.filter((t) => !t.dismissed);
  let completed = 0;
  let processing = 0;
  let uploading = 0;
  let pending = 0;
  let failed = 0;
  let cancelled = 0;
  let hasIndeterminate = false;

  let weightedSum = 0;
  let totalWeight = 0;

  const weightForSize = (sizeBytes?: number | null) =>
    Math.max(1, Math.min(200 * 1024 * 1024, Number(sizeBytes) || 256 * 1024));

  for (const t of visibleTransfers) {
    const w = weightForSize(t.totalBytes || t.fileSizeBytes);
    if (t.phase === "upload_failed") {
      failed += 1;
      continue;
    }
    if (t.phase === "cancelled") {
      cancelled += 1;
      continue;
    }
    uploading += 1;
    totalWeight += w;
    const pct = Math.max(0, Math.min(100, Number(t.uploadPercentage || 0)));
    weightedSum += w * (0.35 * (pct / 100));
  }

  for (const d of docs) {
    const w = weightForSize(d.fileSizeBytes);
    if (d.status === "completed") {
      completed += 1;
      totalWeight += w;
      weightedSum += w;
    } else if (d.status === "failed") {
      failed += 1;
    } else if (d.status === "cancelled") {
      cancelled += 1;
    } else if (d.status === "queued" || d.status === "uploaded") {
      pending += 1;
      totalWeight += w;
      weightedSum += w * 0.35;
    } else {
      processing += 1;
      totalWeight += w;
      if (d.progressIndeterminate) {
        hasIndeterminate = true;
        weightedSum += w * 0.35;
      } else {
        const pct = Math.max(0, Math.min(99, Number(d.progressPct || 0)));
        weightedSum += w * (0.35 + 0.65 * (pct / 100));
      }
    }
  }

  const total = visibleTransfers.length + docs.length;
  const overallPct =
    totalWeight > 0
      ? Math.max(0, Math.min(completed === total && total > 0 ? 100 : 99, Math.round((weightedSum / totalWeight) * 100)))
      : 0;

  return {
    total,
    completed,
    processing,
    uploading,
    pending,
    failed,
    cancelled,
    overallPct,
    hasIndeterminate,
  };
}
