import type { ChunkingStrategy, ManagedDocument, UploadTransferItem } from "./types";

export const TERMINAL_DOCUMENT_STATUSES = new Set([
  "completed",
  "failed",
  "cancelled",
  "deleted",
]);

export const ACTIVE_PROCESSING_STATUSES = new Set([
  "uploaded",
  "validating",
  "queued",
  "processing",
  "extracting",
  "cleaning",
  "chunking",
  "embedding",
  "indexing",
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
    { key: "ready", label: "Ready for RAG" },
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
      steps,
      isTerminal: true,
    };
  }
  if (isFailed) {
    return {
      headline: doc.errorDetails || "Processing failed",
      badgeLabel: "Failed",
      badgeTone: "red",
      progressPct: clampedPct,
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
      steps,
      isTerminal: true,
    };
  }
  if (isQueued) {
    return {
      headline: doc.retryCount && doc.retryCount > 0 ? `Retrying (attempt ${doc.retryCount})...` : "Queued for processing",
      badgeLabel: "Queued",
      badgeTone: "neutral",
      progressPct: Math.max(5, clampedPct),
      steps,
      isTerminal: false,
    };
  }

  const headlineMap: Record<number, string> = {
    0: isPdf ? "Extracting PDF text" : "Extracting document text",
    1: "Cleaning extracted text",
    2: "Generating chunks",
    3: "Generating embeddings",
    4: "Qdrant indexing",
    5: "Ready for RAG",
  };

  return {
    headline: headlineMap[stageIdx] || "Processing document",
    badgeLabel: "Processing",
    badgeTone: "blue",
    progressPct: clampedPct,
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
