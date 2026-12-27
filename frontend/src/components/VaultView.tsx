"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  ArrowLeftRight,
  Check,
  ChevronRight,
  ExternalLink,
  FileText,
  Folder,
  FolderSync,
  Loader2,
  LogOut,
  Plus,
  RefreshCw,
  RotateCcw,
  Search,
  SlidersHorizontal,
  Trash2,
  Upload,
  X,
} from "@/components/icons";
import {
  ChunkingStrategy,
  DriveTestReport,
  GoogleDriveBreadcrumb,
  GoogleDriveConnectorStatus,
  GoogleDriveFile,
  ManagedDocument,
  UploadTransferItem,
  WorkspaceItem,
} from "@/lib/types";
import {
  isDocumentActivelyProcessing,
} from "@/lib/uploadProgress";
import {
  UploadTransferCard,
} from "./DocumentUploadProgressCard";
import { GoogleDriveIcon } from "./GoogleDriveIcon";
import { GitHubConnectorCard, GitHubMark } from "./GitHubConnectorCard";
import { NotionConnectorCard, NotionMark } from "./NotionConnectorCard";
import { GlobeMark, WebKnowledgeImportCard } from "./WebKnowledgeImportCard";
import { UnifiedIngestionMonitor, useUnifiedIngestionJobs } from "./UnifiedIngestionMonitor";
import { UserAvatar } from "./shared/UserAvatar";

interface VaultViewProps {
  workspaces: WorkspaceItem[];
  activeWorkspaceId: string;
  onSelectWorkspace: (wsId: string) => void;
  onCreateWorkspace: (name: string) => Promise<void>;
  onDeleteWorkspace?: (wsId: string) => Promise<void>;
  documents: ManagedDocument[];
  onToggleDocument: (id: string) => void;
  onUploadFiles: (files: FileList | File[], strategy: ChunkingStrategy) => Promise<void>;
  onRetryDocument: (docId: string) => Promise<void>;
  onCancelDocumentProcessing?: (docId: string) => Promise<void>;
  onRechunkDocuments?: (docIds: string[], strategy: ChunkingStrategy) => Promise<void>;
  onDeleteDocument: (docId: string) => Promise<void>;
  activeUploads?: UploadTransferItem[];
  trackedProcessingDocIds?: string[];
  dismissedProcessingIds?: string[];
  onCancelUpload?: (localId: string) => void;
  onRetryUpload?: (localId: string) => void;
  onDismissUpload?: (localId: string) => void;
  onDismissProcessedCard?: (docId: string) => void;
  defaultChunkStrategy?: ChunkingStrategy;
  driveStatus: GoogleDriveConnectorStatus | null;
  driveFiles: GoogleDriveFile[];
  driveBreadcrumbs: GoogleDriveBreadcrumb[];
  driveNextPageToken?: string | null;
  driveCurrentFolderId: string;
  driveSearchQuery: string;
  driveTestReport: DriveTestReport | null;
  onConnectDrive: (switchAccount?: boolean) => Promise<void>;
  onDisconnectDrive: () => Promise<void>;
  onOpenGooglePicker: (strategy: ChunkingStrategy) => Promise<void>;
  onBrowseDriveFolder: (folderId: string) => Promise<void>;
  onSearchDrive: (q: string) => Promise<void>;
  onLoadMoreDriveFiles: () => Promise<void>;
  onBatchImportDriveFiles: (fileIds: string[], strategy: ChunkingStrategy) => Promise<void>;
  onTestDrive: (folderId?: string) => Promise<void>;
  onUpdateDriveFolder: (folderId: string) => Promise<void>;
  onSyncDrive: (strategy: ChunkingStrategy) => Promise<void>;
  onRefreshDrive: () => Promise<void>;
  onImportDriveFile: (fileId: string, strategy: ChunkingStrategy) => Promise<void>;
  onDocumentsChanged?: () => void | Promise<void>;
  driveLoading: boolean;
  importingId: string | null;
}

const MAX_LOCAL_UPLOAD_BYTES = 50 * 1024 * 1024; // 50 MB
const SUPPORTED_EXTENSIONS = new Set([".pdf", ".docx", ".txt", ".md", ".markdown", ".csv", ".xlsx"]);

const CHUNKING_STRATEGIES: Array<{ id: ChunkingStrategy; label: string; desc: string }> = [
  { id: "recursive", label: "Recursive", desc: "Balanced hierarchical paragraph and sentence boundaries." },
  { id: "semantic", label: "Semantic", desc: "Splits at embedding cosine-similarity topic shifts." },
  { id: "agentic", label: "Agentic LLM", desc: "Groups passages using LLM topic-boundary reasoning." },
  { id: "fixed", label: "Fixed Window", desc: "Uniform character windows with configurable overlap." },
];

type DocumentStatusMeta = {
  label: "Ready" | "Processing" | "Failed" | "Pending";
  detail?: string;
  dotClass: string;
  textClass: string;
};

function getDocumentStatusMeta(doc: ManagedDocument): DocumentStatusMeta {
  const { status, progressPct, currentStage, processedChunks, totalChunks } = doc;
  if (status === "completed") {
    return {
      label: "Ready",
      dotClass: "bg-emerald-500/80",
      textClass: "text-emerald-700 dark:text-emerald-400",
    };
  }
  if (status === "failed") {
    return {
      label: "Failed",
      dotClass: "bg-red-500/80",
      textClass: "text-red-600 dark:text-red-400",
    };
  }
  if (status === "cancelled") {
    return {
      label: "Failed",
      detail: "Cancelled",
      dotClass: "bg-neutral-400 dark:bg-neutral-500",
      textClass: "text-muted",
    };
  }
  if (status === "uploaded" || status === "queued") {
    return {
      label: "Pending",
      detail: status === "queued" ? "Queued" : "Uploaded",
      dotClass: "bg-neutral-400 dark:bg-neutral-500",
      textClass: "text-muted",
    };
  }
  const stageMap: Record<string, string> = {
    validating: "Validating",
    pdf_extraction: "Extracting PDF",
    document_extraction: "Extracting",
    extracting: "Extracting",
    text_cleaning: "Cleaning",
    cleaning: "Cleaning",
    chunk_generation: "Chunking",
    chunking: "Chunking",
    embedding_generation:
      totalChunks > 0 && typeof processedChunks === "number"
        ? `Embedding ${processedChunks}/${totalChunks}`
        : "Embedding",
    embedding: "Embedding",
    qdrant_indexing: "Indexing",
    indexing: "Indexing",
    deleting: "Removing",
  };
  const stage = stageMap[currentStage || status] || currentStage || status;
  return {
    label: "Processing",
    detail: `${stage}${progressPct > 0 ? ` · ${progressPct}%` : ""}`,
    dotClass: "bg-blue-500/85",
    textClass: "text-blue-600 dark:text-blue-400",
  };
}

function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "—";
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(1)} KB`;
  return `${(kb / 1024).toFixed(1)} MB`;
}

function formatDocumentFormat(filename: string, fileType?: string): string {
  const extMatch = filename.match(/\.([a-z0-9]+)$/i);
  if (extMatch) return extMatch[1].toUpperCase();
  if (fileType) return fileType.replace(/^\./, "").toUpperCase();
  return "FILE";
}

function formatDriveFormat(df: GoogleDriveFile): string {
  const mime = (df.mime_type || "").toLowerCase();
  if (mime.includes("google-apps.document")) return "Google Doc";
  if (mime.includes("google-apps.spreadsheet")) return "Google Sheet";
  if (mime.includes("google-apps.presentation")) return "Google Slides";
  const extMatch = df.name.match(/\.([a-z0-9]+)$/i);
  if (extMatch) return extMatch[1].toUpperCase();
  if (mime.includes("pdf")) return "PDF";
  return "File";
}

function formatShortDate(iso?: string | null): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "—";
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
}

interface WorkspaceDocumentRowProps {
  doc: ManagedDocument;
  chunkStrategy: ChunkingStrategy;
  targetStrategyLabel: string;
  canRechunk: boolean;
  onToggle: (id: string) => void;
  onRetry: (id: string) => Promise<void>;
  onDelete: (id: string) => Promise<void>;
  onRechunk?: (docIds: string[], strategy: ChunkingStrategy) => Promise<void>;
}

const WorkspaceDocumentRow = React.memo(function WorkspaceDocumentRow({
  doc,
  chunkStrategy,
  targetStrategyLabel,
  canRechunk,
  onToggle,
  onRetry,
  onDelete,
  onRechunk,
}: WorkspaceDocumentRowProps) {
  const isProcessing = isDocumentActivelyProcessing(doc.status);
  const statusMeta = getDocumentStatusMeta(doc);
  const formatLabel = formatDocumentFormat(doc.filename, doc.fileType);
  const sizeLabel = formatBytes(doc.fileSizeBytes);
  const showRechunk = canRechunk && doc.status === "completed" && doc.strategy !== chunkStrategy;

  return (
    <div
      className={`ragvion-section-reveal px-3 sm:px-4 py-2.5 sm:py-3 min-h-[54px] transition-colors duration-[200ms] ease-[var(--motion-ease-out)] ${
        doc.selected ? "bg-[var(--surface-stone)]/45" : "hover:bg-[var(--surface-hover)]/50"
      }`}
    >
      <div className="flex items-center justify-between gap-2.5 sm:gap-3">
        {/* Selection + Icon + Title */}
        <div className="flex items-center gap-2.5 sm:gap-3 flex-1 min-w-0">
          <button
            type="button"
            disabled={doc.status !== "completed"}
            onClick={() => onToggle(doc.id)}
            aria-label={doc.selected ? `Deselect ${doc.filename}` : `Select ${doc.filename}`}
            aria-pressed={doc.selected}
            className={`ragvion-btn w-[18px] h-[18px] rounded-[5px] flex items-center justify-center shrink-0 cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed ${
              doc.selected
                ? "bg-[var(--accent-primary)] text-[var(--accent-foreground)]"
                : "border border-[var(--border-subtle)] bg-alabaster hover:border-[var(--accent-border)]"
            }`}
          >
            {doc.selected && <Check className="w-3 h-3 ragvion-success-pop" />}
          </button>

          {doc.source === "google_drive" ? (
            <GoogleDriveIcon className="w-4 h-4 shrink-0" />
          ) : doc.source === "github" ? (
            <GitHubMark className="w-4 h-4 text-ink shrink-0" />
          ) : doc.source === "notion" ? (
            <NotionMark className="w-4 h-4 text-ink shrink-0" />
          ) : doc.source === "web" ? (
            <GlobeMark className="w-4 h-4 text-ink shrink-0" />
          ) : (
            <FileText className="w-4 h-4 text-muted shrink-0" />
          )}

          <div className="min-w-0 flex-1">
            <div className="text-[13.5px] font-medium text-ink truncate">{doc.filename}</div>
            {/* Compact metadata line below filename on <1280px viewports */}
            <div className="xl:hidden mt-0.5 space-y-0.5 text-[11.5px] text-muted tabular-nums">
              <div className="flex min-w-0 items-center gap-1.5 overflow-hidden whitespace-nowrap">
                <span className="shrink-0">{formatLabel}</span>
                <span aria-hidden="true">&middot;</span>
                <span className="shrink-0">{sizeLabel}</span>
                <span aria-hidden="true">&middot;</span>
                <span className={`shrink-0 ${statusMeta.textClass}`}>
                  {statusMeta.detail || statusMeta.label}
                </span>
              </div>
              {doc.status === "completed" && (
                <div className="truncate">
                  {doc.totalChunks} chunks{doc.strategy ? ` · ${doc.strategy}` : ""}
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Fixed Desktop Aligned Metadata Columns + Fixed-Width Actions Slot */}
        <div className="flex items-center gap-4 shrink-0">
          <div className="hidden xl:grid xl:grid-cols-[44px_64px_156px_96px] items-center gap-4 text-[12px] text-muted tabular-nums">
            <span className="block text-left font-mono text-[11px] truncate">{formatLabel}</span>
            <span className="block text-right truncate">{sizeLabel}</span>
            <span className="block text-right truncate">
              {doc.status === "completed"
                ? `${doc.totalChunks} chunks${doc.strategy ? ` · ${doc.strategy}` : ""}`
                : "—"}
            </span>
            <span className="flex items-center gap-1.5 min-w-0 overflow-hidden">
              <span className={`w-1.5 h-1.5 rounded-full shrink-0 ${statusMeta.dotClass}`} />
              <span className={`block truncate ${statusMeta.textClass}`}>
                {statusMeta.detail || statusMeta.label}
              </span>
            </span>
          </div>

          <div className="w-auto sm:w-[112px] flex items-center justify-end gap-1.5 shrink-0">
            {showRechunk ? (
              <button
                type="button"
                onClick={() => onRechunk?.([doc.id], chunkStrategy)}
                title={`Re-chunk with ${targetStrategyLabel}`}
                className="ragvion-btn h-7 px-2.5 sm:w-[78px] rounded-md border border-[var(--border-subtle)] text-[11.5px] font-medium text-secondary hover:text-ink hover:bg-[var(--surface-hover)] inline-flex items-center justify-center whitespace-nowrap cursor-pointer shrink-0"
              >
                Re-chunk
              </button>
            ) : doc.status === "failed" ? (
              <button
                type="button"
                onClick={() => onRetry(doc.id)}
                className="ragvion-btn h-7 px-2.5 sm:w-[78px] rounded-md border border-[var(--border-subtle)] text-[11.5px] font-medium text-ink hover:bg-[var(--surface-hover)] inline-flex items-center justify-center gap-1 whitespace-nowrap cursor-pointer shrink-0"
              >
                <RotateCcw className="w-3 h-3 shrink-0" />
                <span>Retry</span>
              </button>
            ) : null}

            <button
              type="button"
              onClick={() => onDelete(doc.id)}
              aria-label={`Remove ${doc.filename}`}
              title="Remove document"
              className="ragvion-btn w-7 h-7 rounded-md text-muted hover:text-red-500 hover:bg-red-500/10 flex items-center justify-center cursor-pointer shrink-0"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </div>

      {isProcessing && (
        <div className="mt-2 pl-[34px] pr-2">
          <div className="h-1 w-full rounded-full bg-[var(--surface-stone)] overflow-hidden">
            <div
              className="h-full bg-ink/70 transition-[width] duration-300 ease-[var(--motion-ease-out)]"
              style={{ width: `${Math.max(4, doc.progressPct)}%` }}
            />
          </div>
        </div>
      )}

      {doc.errorDetails && (
        <div className="mt-1.5 pl-[34px] text-[12px] text-red-600 dark:text-red-400 break-words">
          {doc.errorDetails}
        </div>
      )}
    </div>
  );
});

export function VaultView({
  workspaces,
  activeWorkspaceId,
  onSelectWorkspace,
  onCreateWorkspace,
  onDeleteWorkspace,
  documents,
  onToggleDocument,
  onUploadFiles,
  onRetryDocument,
  onCancelDocumentProcessing,
  onRechunkDocuments,
  onDeleteDocument,
  activeUploads = [],
  trackedProcessingDocIds = [],
  dismissedProcessingIds = [],
  onCancelUpload,
  onRetryUpload,
  onDismissUpload,
  onDismissProcessedCard,
  defaultChunkStrategy = "recursive",
  driveStatus,
  driveFiles,
  driveBreadcrumbs,
  driveNextPageToken,
  driveCurrentFolderId,
  driveSearchQuery,
  driveTestReport,
  onConnectDrive,
  onDisconnectDrive,
  onOpenGooglePicker,
  onBrowseDriveFolder,
  onSearchDrive,
  onLoadMoreDriveFiles,
  onBatchImportDriveFiles,
  onTestDrive,
  onUpdateDriveFolder,
  onSyncDrive,
  onRefreshDrive,
  onImportDriveFile,
  onDocumentsChanged,
  driveLoading,
  importingId,
}: VaultViewProps) {
  const [chunkStrategy, setChunkStrategy] = useState<ChunkingStrategy>(defaultChunkStrategy);
  const [rechunkingAll, setRechunkingAll] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState<{
    kind: "idle" | "uploading" | "success" | "error";
    message?: string;
  }>({ kind: "idle" });
  const [isDragging, setIsDragging] = useState(false);

  const [creatingWorkspaceOpen, setCreatingWorkspaceOpen] = useState(false);
  const [newWsName, setNewWsName] = useState("");
  const [creatingWs, setCreatingWs] = useState(false);
  const [confirmDeleteWs, setConfirmDeleteWs] = useState(false);
  const [deletingWs, setDeletingWs] = useState(false);
  const [ingestionRefreshTick, setIngestionRefreshTick] = useState(0);
  const bumpIngestionMonitor = useCallback(() => {
    setIngestionRefreshTick((n) => n + 1);
  }, []);
  const handleIngestionCompleted = useCallback(() => {
    void onDocumentsChanged?.();
  }, [onDocumentsChanged]);

  // Single SSE connection for the active workspace, partitioned into each source's own card
  const ingestion = useUnifiedIngestionJobs({
    workspaceId: activeWorkspaceId,
    refreshSignal: ingestionRefreshTick,
    onJobCompleted: handleIngestionCompleted,
  });
  const localIngestionJobs = useMemo(
    () => ingestion.jobs.filter((j) => j.source_type === "local"),
    [ingestion.jobs]
  );
  const driveIngestionJobs = useMemo(
    () => ingestion.jobs.filter((j) => j.source_type === "google_drive"),
    [ingestion.jobs]
  );
  const githubIngestionJobs = useMemo(
    () => ingestion.jobs.filter((j) => j.source_type === "github"),
    [ingestion.jobs]
  );
  const notionIngestionJobs = useMemo(
    () => ingestion.jobs.filter((j) => j.source_type === "notion"),
    [ingestion.jobs]
  );
  const webIngestionJobs = useMemo(
    () =>
      ingestion.jobs.filter(
        (j) => j.source_type === "web" || j.source_type === "sitemap" || j.source_type === "crawl"
      ),
    [ingestion.jobs]
  );

  const [searchInput, setSearchInput] = useState(driveSearchQuery);
  const [selectedDriveIds, setSelectedDriveIds] = useState<string[]>([]);
  const [batchImporting, setBatchImporting] = useState(false);
  const [syncingDrive, setSyncingDrive] = useState(false);
  const [pickerLoading, setPickerLoading] = useState(false);
  const [showAdvancedFolder, setShowAdvancedFolder] = useState(false);
  const [advancedFolderInput, setAdvancedFolderInput] = useState(
    driveStatus?.default_folder_id || ""
  );

  const fileInputRef = useRef<HTMLInputElement>(null);
  const newWsInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    setChunkStrategy(defaultChunkStrategy);
  }, [defaultChunkStrategy]);

  useEffect(() => {
    setSearchInput(driveSearchQuery);
  }, [driveSearchQuery]);

  useEffect(() => {
    setAdvancedFolderInput(driveStatus?.default_folder_id || "");
  }, [driveStatus?.default_folder_id]);

  useEffect(() => {
    if (creatingWorkspaceOpen) {
      setTimeout(() => newWsInputRef.current?.focus(), 10);
    }
  }, [creatingWorkspaceOpen]);

  const activeStrategyInfo =
    CHUNKING_STRATEGIES.find((s) => s.id === chunkStrategy) || CHUNKING_STRATEGIES[0];

  const selectedCount = useMemo(() => documents.filter((d) => d.selected).length, [documents]);
  const readyDocuments = useMemo(
    () => documents.filter((d) => d.status === "completed"),
    [documents]
  );
  const selectedReadyDocs = useMemo(
    () => readyDocuments.filter((d) => d.selected),
    [readyDocuments]
  );
  const selectedOutOfSyncIds = useMemo(
    () => selectedReadyDocs.filter((d) => d.strategy !== chunkStrategy).map((d) => d.id),
    [selectedReadyDocs, chunkStrategy]
  );

  const handleToggleRow = useCallback((id: string) => onToggleDocument(id), [onToggleDocument]);
  const handleRetryRow = useCallback((id: string) => onRetryDocument(id), [onRetryDocument]);
  const handleDeleteRow = useCallback((id: string) => onDeleteDocument(id), [onDeleteDocument]);

  const handleFiles = async (files: FileList | File[] | null) => {
    if (!files || files.length === 0) return;

    // Snapshot into an immutable File[] BEFORE clearing input.value because input.value = "" clears live FileLists
    const selectedFiles = Array.from(files);
    if (fileInputRef.current) fileInputRef.current.value = "";
    if (selectedFiles.length === 0) return;

    for (const file of selectedFiles) {
      const extMatch = file.name.toLowerCase().match(/(\.[a-z0-9]+)$/);
      const ext = extMatch ? extMatch[1] : "";
      if (!SUPPORTED_EXTENSIONS.has(ext)) {
        setUploadStatus({
          kind: "error",
          message: `"${file.name}" is not a supported format (PDF, DOCX, TXT, MD, CSV, XLSX).`,
        });
        return;
      }
      if (file.size === 0) {
        setUploadStatus({
          kind: "error",
          message: `"${file.name}" is empty (0 bytes).`,
        });
        return;
      }
      if (file.size > MAX_LOCAL_UPLOAD_BYTES) {
        setUploadStatus({
          kind: "error",
          message: `"${file.name}" exceeds the 50 MB file size limit.`,
        });
        return;
      }
    }

    setUploading(true);
    setUploadStatus({ kind: "uploading" });

    try {
      await onUploadFiles(selectedFiles, chunkStrategy);
      bumpIngestionMonitor();
      setUploadStatus({ kind: "idle" });
    } catch (err: any) {
      setUploadStatus({
        kind: "error",
        message: err?.message || "Upload failed. Please try again.",
      });
    } finally {
      setUploading(false);
    }
  };

  const visibleTransferCards = useMemo(
    () =>
      activeUploads.filter(
        (u) => !u.dismissed && (u.workspaceId || "") === (activeWorkspaceId || "")
      ),
    [activeUploads, activeWorkspaceId]
  );

  const handleCreateWorkspace = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newWsName.trim()) return;
    setCreatingWs(true);
    try {
      await onCreateWorkspace(newWsName.trim());
      setNewWsName("");
      setCreatingWorkspaceOpen(false);
    } finally {
      setCreatingWs(false);
    }
  };

  const handleSync = async () => {
    setSyncingDrive(true);
    try {
      await onSyncDrive(chunkStrategy);
      bumpIngestionMonitor();
    } finally {
      setSyncingDrive(false);
    }
  };

  const handlePicker = async () => {
    setPickerLoading(true);
    try {
      await onOpenGooglePicker(chunkStrategy);
    } finally {
      setPickerLoading(false);
    }
  };

  const handleSearchSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    await onSearchDrive(searchInput.trim());
  };

  const selectableDriveFiles = driveFiles.filter((f) => !f.is_folder && f.is_supported);
  const allSelectableChecked =
    selectableDriveFiles.length > 0 &&
    selectableDriveFiles.every((f) => selectedDriveIds.includes(f.id));

  const toggleSelectDriveId = (fid: string) => {
    setSelectedDriveIds((prev) =>
      prev.includes(fid) ? prev.filter((x) => x !== fid) : [...prev, fid]
    );
  };

  const toggleSelectAllDrive = () => {
    if (allSelectableChecked) {
      setSelectedDriveIds([]);
    } else {
      setSelectedDriveIds(selectableDriveFiles.map((f) => f.id));
    }
  };

  const handleBatchImport = async () => {
    if (selectedDriveIds.length === 0) return;
    setBatchImporting(true);
    try {
      await onBatchImportDriveFiles(selectedDriveIds, chunkStrategy);
      bumpIngestionMonitor();
      setSelectedDriveIds([]);
    } finally {
      setBatchImporting(false);
    }
  };

  const isConnected = Boolean(driveStatus?.connected);

  return (
    <div className="max-w-5xl w-full mx-auto px-3.5 sm:px-8 py-5 sm:py-7 md:py-10 space-y-7 sm:space-y-10 font-sans">
      {/* SECTION 1: KNOWLEDGE WORKSPACE HEADER */}
      <header className="pb-5 sm:pb-6 border-b border-[var(--border-subtle)] flex flex-col md:flex-row md:items-center justify-between gap-3.5 sm:gap-4">
        <div className="min-w-0">
          <h1 className="font-sans text-xl md:text-2xl font-semibold tracking-[-0.015em] text-ink m-0">
            Knowledge Workspace
          </h1>
          <p className="text-[13px] sm:text-[13.5px] text-secondary mt-1 m-0">
            Manage your documents and connected knowledge sources.
          </p>
        </div>

        <div className="w-full md:w-auto flex flex-wrap items-center gap-2 shrink-0">
          <select
            aria-label="Select workspace"
            value={activeWorkspaceId}
            onChange={(e) => {
              setConfirmDeleteWs(false);
              onSelectWorkspace(e.target.value);
            }}
            className="h-9 flex-1 min-w-0 sm:flex-none sm:max-w-[260px] px-3 rounded-lg bg-paper border border-[var(--border-subtle)] text-[13px] font-medium text-ink outline-none cursor-pointer"
          >
            {workspaces.map((ws) => (
              <option key={ws.id} value={ws.id}>
                {ws.name} ({ws.document_count})
              </option>
            ))}
          </select>

          {onDeleteWorkspace && workspaces.length > 1 && !creatingWorkspaceOpen && (
            confirmDeleteWs ? (
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  disabled={deletingWs}
                  onClick={async () => {
                    if (!activeWorkspaceId) return;
                    setDeletingWs(true);
                    try {
                      await onDeleteWorkspace(activeWorkspaceId);
                      setConfirmDeleteWs(false);
                    } finally {
                      setDeletingWs(false);
                    }
                  }}
                  className="h-9 px-3 rounded-lg bg-red-600 hover:bg-red-700 text-white text-[12.5px] font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50 shrink-0"
                >
                  {deletingWs && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                  <span>Delete</span>
                </button>
                <button
                  type="button"
                  disabled={deletingWs}
                  onClick={() => setConfirmDeleteWs(false)}
                  aria-label="Cancel delete workspace"
                  className="h-9 w-9 rounded-lg border border-[var(--border-subtle)] text-muted hover:text-ink hover:bg-[var(--surface-hover)] flex items-center justify-center cursor-pointer shrink-0"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => setConfirmDeleteWs(true)}
                aria-label="Delete selected workspace"
                title="Delete workspace"
                className="h-9 w-9 rounded-lg border border-[var(--border-subtle)] text-muted hover:text-red-500 hover:bg-red-500/10 flex items-center justify-center transition-colors cursor-pointer shrink-0"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            )
          )}

          {creatingWorkspaceOpen ? (
            <form onSubmit={handleCreateWorkspace} className="flex items-center gap-1.5">
              <input
                ref={newWsInputRef}
                type="text"
                value={newWsName}
                onChange={(e) => setNewWsName(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Escape") {
                    setCreatingWorkspaceOpen(false);
                    setNewWsName("");
                  }
                }}
                placeholder="Workspace name..."
                className="h-9 px-3 rounded-lg bg-paper border border-[var(--border-subtle)] focus:border-ink/30 text-[13px] text-ink w-40 outline-none"
              />
              <button
                type="submit"
                disabled={creatingWs || !newWsName.trim()}
                className="ragvion-accent-btn h-9 px-3 rounded-lg text-[13px] font-medium cursor-pointer disabled:opacity-45 shrink-0"
              >
                {creatingWs ? "Creating..." : "Create"}
              </button>
              <button
                type="button"
                onClick={() => {
                  setCreatingWorkspaceOpen(false);
                  setNewWsName("");
                }}
                aria-label="Cancel new workspace"
                className="h-9 w-9 rounded-lg border border-[var(--border-subtle)] text-muted hover:text-ink hover:bg-[var(--surface-hover)] flex items-center justify-center cursor-pointer shrink-0"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </form>
          ) : !confirmDeleteWs ? (
            <button
              type="button"
              onClick={() => {
                setConfirmDeleteWs(false);
                setCreatingWorkspaceOpen(true);
              }}
              className="ragvion-accent-btn h-9 px-3.5 rounded-lg text-[13px] font-medium inline-flex items-center gap-1.5 transition cursor-pointer shrink-0"
            >
              <Plus className="w-3.5 h-3.5" />
              <span>New Workspace</span>
            </button>
          ) : null}
        </div>
      </header>

      {/* SECTION 2: WORKSPACE DOCUMENTS */}
      <section aria-labelledby="workspace-docs-heading" className="space-y-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <div>
            <h2 id="workspace-docs-heading" className="text-[15px] font-semibold text-ink m-0">
              Workspace Documents
            </h2>
            <p className="text-[12.5px] text-muted mt-0.5 m-0">
              {documents.length} {documents.length === 1 ? "document" : "documents"} &middot;{" "}
              {selectedCount} selected for prompt context
            </p>
          </div>
          {readyDocuments.length > 0 && (
            <button
              type="button"
              onClick={() => {
                const allSelected = readyDocuments.every((d) => d.selected);
                readyDocuments.forEach((d) => {
                  if (allSelected ? d.selected : !d.selected) {
                    onToggleDocument(d.id);
                  }
                });
              }}
              className="text-[12px] font-medium text-secondary hover:text-ink transition-colors cursor-pointer"
            >
              {readyDocuments.every((d) => d.selected) ? "Deselect all" : "Select all ready"}
            </button>
          )}
        </div>

        {/* Clean Document Table / List */}
        <div className="rounded-2xl bg-paper border border-[var(--border-subtle)] overflow-hidden">
          {documents.length === 0 ? (
            <div className="ragvion-section-reveal py-10 px-6 text-center text-[13px] text-muted">
              No documents in this workspace yet. Drop files below or connect Google Drive to add knowledge sources.
            </div>
          ) : (
            <div className="divide-y divide-[var(--border-subtle)]">
              {documents.map((doc) => (
                <WorkspaceDocumentRow
                  key={doc.id}
                  doc={doc}
                  chunkStrategy={chunkStrategy}
                  targetStrategyLabel={activeStrategyInfo.label}
                  canRechunk={Boolean(onRechunkDocuments)}
                  onToggle={handleToggleRow}
                  onRetry={handleRetryRow}
                  onDelete={handleDeleteRow}
                  onRechunk={onRechunkDocuments}
                />
              ))}
            </div>
          )}
        </div>

        {/* Section 2A: Dedicated Chunking Strategy Section */}
        <div className="rounded-2xl bg-paper border border-[var(--border-subtle)] p-4 sm:p-5 space-y-4">
          <div>
            <h3 className="text-[14px] font-semibold text-ink m-0">Chunking Strategy</h3>
            <p className="text-[12.5px] text-muted mt-0.5 m-0">
              Choose how new uploads and selected workspace documents are segmented into searchable chunks.
            </p>
          </div>

          <div
            role="radiogroup"
            aria-label="Chunking strategy"
            className="grid grid-cols-1 sm:grid-cols-2 gap-2.5"
          >
            {CHUNKING_STRATEGIES.map((st) => {
              const active = chunkStrategy === st.id;
              return (
                <button
                  key={st.id}
                  type="button"
                  role="radio"
                  aria-checked={active}
                  onClick={() => setChunkStrategy(st.id)}
                  className={`ragvion-card-interactive p-3.5 rounded-xl border text-left cursor-pointer flex items-start justify-between gap-3 ${
                    active
                      ? "bg-[var(--surface-stone)]/75 border-ink/40 text-ink"
                      : "bg-alabaster/45 border-[var(--border-subtle)] text-ink hover:bg-[var(--surface-hover)]/50 hover:border-ink/20"
                  }`}
                >
                  <div className="min-w-0">
                    <div className="text-[13px] font-medium text-ink leading-5">{st.label}</div>
                    <div className="text-[12px] text-muted mt-0.5 leading-[18px]">{st.desc}</div>
                  </div>
                  <span
                    aria-hidden="true"
                    className={`w-4 h-4 rounded-full mt-0.5 shrink-0 flex items-center justify-center border transition-colors duration-150 ${
                      active
                        ? "bg-[var(--accent-primary)] border-[var(--accent-primary)] text-[var(--accent-foreground)]"
                        : "border-[var(--border-subtle)] bg-paper"
                    }`}
                  >
                    {active && <Check className="w-2.5 h-2.5" />}
                  </span>
                </button>
              );
            })}
          </div>

          {onRechunkDocuments && (
            <div className="flex justify-end pt-1">
              <button
                type="button"
                disabled={
                  rechunkingAll ||
                  selectedReadyDocs.length === 0 ||
                  selectedOutOfSyncIds.length === 0
                }
                onClick={async () => {
                  if (selectedOutOfSyncIds.length === 0) return;
                  setRechunkingAll(true);
                  try {
                    await onRechunkDocuments(selectedOutOfSyncIds, chunkStrategy);
                  } finally {
                    setRechunkingAll(false);
                  }
                }}
                className={`ragvion-btn h-9 w-full sm:w-[236px] px-3.5 rounded-lg text-[12.5px] font-medium inline-flex items-center justify-center gap-1.5 shrink-0 whitespace-nowrap ${
                  selectedOutOfSyncIds.length > 0
                    ? "ragvion-accent-btn cursor-pointer"
                    : "border border-[var(--border-subtle)] bg-alabaster/60 text-muted cursor-default"
                } disabled:opacity-55`}
              >
                {rechunkingAll && <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />}
                <span className="truncate">
                  {selectedReadyDocs.length === 0
                    ? "Apply Strategy (0 selected)"
                    : selectedOutOfSyncIds.length > 0
                    ? `Apply Strategy (${selectedOutOfSyncIds.length} selected)`
                    : `Synced (${selectedReadyDocs.length} selected)`}
                </span>
              </button>
            </div>
          )}
        </div>

        {/* Section 2B: Separate Upload Documents Section */}
        <div className="rounded-2xl bg-paper border border-[var(--border-subtle)] p-4 sm:p-5 space-y-3.5">
          <div>
            <h3 className="text-[14px] font-semibold text-ink m-0">Upload Documents</h3>
            <p className="text-[12.5px] text-muted mt-0.5 m-0">
              Add PDF, DOCX, TXT, Markdown, CSV, or XLSX files up to 50 MB each.
            </p>
          </div>

          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".pdf,.docx,.txt,.md,.markdown,.csv,.xlsx"
            onChange={(e) => handleFiles(e.target.files)}
            className="hidden"
          />

          <div
            role="button"
            tabIndex={0}
            aria-label="Upload local documents"
            onClick={() => {
              fileInputRef.current?.click();
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
            onDragOver={(e) => {
              e.preventDefault();
              if (!isDragging) setIsDragging(true);
            }}
            onDragLeave={(e) => {
              e.preventDefault();
              setIsDragging(false);
            }}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragging(false);
              if (e.dataTransfer.files?.length) {
                handleFiles(e.dataTransfer.files);
              }
            }}
            className={`rounded-xl border border-dashed px-4 py-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3 transition-colors duration-[200ms] ease-[var(--motion-ease-out)] cursor-pointer outline-none focus-visible:ring-1 focus-visible:ring-ink/30 ${
              isDragging
                ? "border-ink/40 bg-[var(--surface-stone)]/60"
                : "border-[var(--border-subtle)] bg-alabaster/45 hover:bg-alabaster hover:border-ink/25"
            }`}
          >
            <div className="flex items-center gap-3 min-w-0">
              <div className="w-9 h-9 rounded-lg bg-paper border border-[var(--border-subtle)] flex items-center justify-center shrink-0">
                {uploading ? (
                  <Loader2 className="w-4 h-4 animate-spin text-blue-500" />
                ) : (
                  <Upload className="w-4 h-4 text-secondary" />
                )}
              </div>
              <div className="min-w-0">
                <div className="text-[13px] font-medium text-ink">
                  {visibleTransferCards.length > 0
                    ? `Uploading ${visibleTransferCards.length} ${visibleTransferCards.length === 1 ? "file" : "files"} — drop more files anytime`
                    : "Drop files here or click to upload"}
                </div>
                <div className="text-[12px] text-muted mt-0.5">
                  PDF, DOCX, TXT, Markdown, CSV, XLSX &middot; Up to 50 MB per file &middot; Multiple files supported
                </div>
              </div>
            </div>

            <span className="h-8 px-3 rounded-lg border border-[var(--border-subtle)] bg-paper text-[12px] font-medium text-ink inline-flex items-center justify-center shrink-0 self-start sm:self-center">
              Browse files
            </span>
          </div>

          <div className="space-y-2.5 pt-1">
            {visibleTransferCards.length > 0 && (
              <div className="space-y-2.5">
                {visibleTransferCards.map((item) => (
                  <UploadTransferCard
                    key={item.localId}
                    item={item}
                    onCancel={onCancelUpload}
                    onRetry={onRetryUpload}
                    onDismiss={onDismissUpload}
                  />
                ))}
              </div>
            )}
          </div>

          {uploadStatus.kind === "error" && uploadStatus.message && (
            <div className="text-[12px] text-red-600 dark:text-red-400 flex items-center gap-1.5">
              <AlertCircle className="w-3.5 h-3.5 shrink-0" />
              <span>{uploadStatus.message}</span>
            </div>
          )}

          {/* Local Upload Ingestion Activity (inline inside Upload Documents card) */}
          <UnifiedIngestionMonitor
            jobs={localIngestionJobs}
            onCancelJob={ingestion.cancelJob}
            onRetryJob={ingestion.retryJob}
            onDismissJob={ingestion.dismissJob}
            onDismissJobs={ingestion.dismissJobs}
            title="Upload Activity"
          />
        </div>
      </section>

      {/* SECTION 3: CONNECTED SOURCES (GOOGLE DRIVE) */}
      <section aria-labelledby="connected-sources-heading" className="space-y-3 sm:space-y-4">
        <div>
          <h2 id="connected-sources-heading" className="text-[15px] font-semibold text-ink m-0">
            Connected Sources
          </h2>
          <p className="hidden sm:block text-[12.5px] text-muted mt-0.5 m-0">
            Browse, search, and sync cloud folders directly into your workspace index.
          </p>
        </div>

        <div id="google-drive-connector" className="scroll-mt-6 rounded-2xl bg-paper border border-[var(--border-subtle)] overflow-hidden">
          {/* Connection Header */}
          <div className="px-3.5 sm:px-5 py-3 sm:py-4 flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 sm:gap-3 border-b border-[var(--border-subtle)]">
            <div className="flex items-center gap-3 min-w-0">
              <GoogleDriveIcon className="w-7 h-7 shrink-0" />
              {isConnected && (driveStatus?.avatar_url || driveStatus?.account_email) && (
                <UserAvatar
                  className="hidden sm:flex"
                  name={driveStatus.account_name || driveStatus.account_email || "Google Drive"}
                  avatarUrl={driveStatus.avatar_url}
                  size="sm"
                />
              )}
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <span className="text-[14px] font-semibold text-ink">Google Drive</span>
                  <span className="text-[11px] sm:text-[11.5px] text-muted">
                    &middot;{" "}
                    {isConnected
                      ? "Connected"
                      : driveStatus?.needs_reauth
                      ? "Needs reconnect"
                      : "Not connected"}
                  </span>
                </div>
                <div className="text-[11.5px] sm:text-[12px] text-muted truncate">
                  {isConnected
                    ? driveStatus?.account_email || "Connected Google account"
                    : "Connect your Google Drive account to browse and import documents"}
                </div>
              </div>
            </div>

            {isConnected ? (
              <div className="w-full sm:w-auto flex flex-wrap items-center justify-between sm:justify-end gap-2 pt-2.5 sm:pt-0 border-t border-[var(--border-subtle)]/50 sm:border-t-0 shrink-0">
                {driveStatus?.picker_configured && (
                  <button
                    type="button"
                    onClick={handlePicker}
                    disabled={pickerLoading}
                    className="h-8 px-3 rounded-lg border border-[var(--border-subtle)] bg-alabaster hover:bg-[var(--surface-hover)] text-[12.5px] font-medium text-ink inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                  >
                    {pickerLoading && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                    Picker
                  </button>
                )}
                <button
                  type="button"
                  onClick={handleSync}
                  disabled={syncingDrive}
                  className="ragvion-accent-btn h-8 flex-1 justify-center px-3 rounded-lg text-[12.5px] font-medium inline-flex items-center gap-1.5 transition cursor-pointer disabled:opacity-50 sm:flex-none"
                >
                  {syncingDrive ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <FolderSync className="w-3.5 h-3.5" />
                  )}
                  Sync Now
                </button>
                <button
                  type="button"
                  onClick={onRefreshDrive}
                  aria-label="Refresh Google Drive files"
                  title="Refresh"
                  className="h-8 w-8 rounded-lg border border-[var(--border-subtle)] hover:bg-[var(--surface-hover)] flex items-center justify-center text-muted hover:text-ink transition cursor-pointer"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${driveLoading ? "animate-spin" : ""}`} />
                </button>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => onConnectDrive(false)}
                className="ragvion-accent-btn h-9 px-3.5 rounded-lg text-[13px] font-medium inline-flex items-center gap-2 transition cursor-pointer shrink-0 self-start sm:self-center"
              >
                <GoogleDriveIcon className="w-4 h-4" />
                {driveStatus?.needs_reauth ? "Reconnect Google Drive" : "Connect Google Drive"}
              </button>
            )}
          </div>

          {/* Google Drive Ingestion Activity (inline inside Google Drive card) */}
          <UnifiedIngestionMonitor
            jobs={driveIngestionJobs}
            onCancelJob={ingestion.cancelJob}
            onRetryJob={ingestion.retryJob}
            onDismissJob={ingestion.dismissJob}
            onDismissJobs={ingestion.dismissJobs}
            title="Drive Ingestion Activity"
            embedded
          />

          {!isConnected ? (
            <div className="px-4 sm:px-5 py-6 text-[13px] text-secondary space-y-1.5">
              <p className="m-0 leading-relaxed">
                Authorize Google Drive with OAuth2 to search files, navigate folders, and import Google Docs, Google Sheets, PDFs, DOCX, CSV, XLSX, TXT, and Markdown directly into this workspace.
              </p>
              {driveStatus?.last_error && (
                <div className="text-[12px] text-red-600 dark:text-red-400">{driveStatus.last_error}</div>
              )}
            </div>
          ) : (
            <div className="divide-y divide-[var(--border-subtle)]">
              {/* Quiet Connection Management Row */}
              <div className="px-3.5 sm:px-5 py-2 bg-alabaster/45 flex flex-col sm:flex-row sm:items-center justify-between gap-1.5 sm:gap-2 text-[11px] sm:text-[12px]">
                <div className="text-muted flex flex-wrap items-center gap-x-2 gap-y-0.5 tabular-nums">
                  {driveStatus?.sync_status && !["connected", "completed", "success", "idle"].includes(driveStatus.sync_status.toLowerCase()) && (
                    <span className="capitalize text-ink font-medium">{driveStatus.sync_status}</span>
                  )}
                  {driveStatus?.last_sync_at && (
                    <span>Synced {new Date(driveStatus.last_sync_at).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}</span>
                  )}
                  {driveStatus && driveStatus.discovered_count > 0 && (
                    <span>
                      {driveStatus.indexed_count} indexed
                      {driveStatus.skipped_count > 0 ? ` · ${driveStatus.skipped_count} skipped` : ""}
                      {driveStatus.failed_count > 0 ? ` · ${driveStatus.failed_count} failed` : ""}
                    </span>
                  )}
                </div>

                <div className="grid grid-cols-3 gap-2 border-t border-[var(--border-subtle)]/40 pt-2 text-[10.5px] sm:flex sm:flex-wrap sm:items-center sm:gap-x-4 sm:gap-y-1.5 sm:border-t-0 sm:pt-0 sm:text-[12px]">
                  <button
                    type="button"
                    onClick={() => setShowAdvancedFolder((v) => !v)}
                    className={`h-10 w-full justify-center whitespace-nowrap rounded-lg border border-[var(--border-subtle)] bg-paper px-1 inline-flex items-center gap-1.5 transition-colors cursor-pointer hover:bg-[var(--surface-hover)] sm:h-auto sm:w-auto sm:justify-start sm:rounded-none sm:border-0 sm:bg-transparent sm:px-0 sm:hover:bg-transparent ${
                      showAdvancedFolder ? "text-ink font-medium" : "text-secondary hover:text-ink"
                    }`}
                  >
                    <SlidersHorizontal className="w-3.5 h-3.5 shrink-0" />
                    <span className="sm:hidden">Folder pin</span>
                    <span className="hidden sm:inline">Folder Pin</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => onConnectDrive(true)}
                    className="h-10 w-full justify-center whitespace-nowrap rounded-lg border border-[var(--border-subtle)] bg-paper px-1 text-secondary hover:text-ink inline-flex items-center gap-1.5 transition-colors cursor-pointer hover:bg-[var(--surface-hover)] sm:h-auto sm:w-auto sm:justify-start sm:rounded-none sm:border-0 sm:bg-transparent sm:px-0 sm:hover:bg-transparent"
                  >
                    <ArrowLeftRight className="w-3.5 h-3.5 shrink-0 sm:hidden" />
                    <span className="sm:hidden">Switch</span>
                    <span className="hidden sm:inline">Switch Account</span>
                  </button>
                  <button
                    type="button"
                    onClick={onDisconnectDrive}
                    className="h-10 w-full justify-center whitespace-nowrap rounded-lg border border-[var(--border-subtle)] bg-paper px-1 text-secondary hover:text-red-500 inline-flex items-center gap-1.5 transition-colors cursor-pointer hover:bg-[var(--surface-hover)] sm:h-auto sm:w-auto sm:justify-start sm:rounded-none sm:border-0 sm:bg-transparent sm:px-0 sm:hover:bg-transparent"
                  >
                    <LogOut className="w-3.5 h-3.5 shrink-0" />
                    Disconnect
                  </button>
                </div>
              </div>

              {/* Optional Folder Pin & Diagnostics */}
              {(showAdvancedFolder || driveTestReport) && (
                <div className="px-4 sm:px-5 py-4 bg-alabaster/30 space-y-2.5">
                  {showAdvancedFolder && (
                    <div className="flex min-w-0 flex-col gap-3">
                      <input
                        type="text"
                        value={advancedFolderInput}
                        onChange={(e) => setAdvancedFolderInput(e.target.value)}
                        placeholder="Optional default Folder ID or URL (leave blank for My Drive)"
                        className="!h-11 w-full min-w-0 px-3.5 rounded-lg bg-paper border border-[var(--border-subtle)] font-mono text-[12px] text-ink outline-none focus:border-ink/30"
                      />
                      <div className="flex items-center justify-start sm:justify-end gap-2">
                        <button
                          type="button"
                          onClick={() => onUpdateDriveFolder(advancedFolderInput)}
                          className="h-10 sm:h-9 px-3.5 rounded-lg border border-[var(--border-subtle)] bg-paper hover:bg-[var(--surface-hover)] text-[12px] font-medium text-ink cursor-pointer"
                        >
                          Save Pin
                        </button>
                        <button
                          type="button"
                          onClick={() => onTestDrive(advancedFolderInput || driveCurrentFolderId)}
                          className="h-10 sm:h-9 px-3.5 rounded-lg bg-[var(--surface-stone)] hover:bg-[var(--surface-hover)] text-[12px] font-medium text-ink cursor-pointer"
                        >
                          Test Access
                        </button>
                      </div>
                    </div>
                  )}

                  {driveTestReport && (
                    <div
                      className={`text-[12px] flex items-start gap-2 ${
                        driveTestReport.connected
                          ? "text-emerald-700 dark:text-emerald-400"
                          : "text-red-600 dark:text-red-400"
                      }`}
                    >
                      <AlertCircle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                      <span>
                        {driveTestReport.connected
                          ? `Verified (${driveTestReport.mode}): ${driveTestReport.folder_name || "My Drive"} · ${driveTestReport.reachable_files} reachable files`
                          : driveTestReport.error || "Drive connection check failed"}
                      </span>
                    </div>
                  )}
                </div>
              )}

              {/* Search & Folder Navigation */}
              <div className="px-3.5 sm:px-5 py-3.5 space-y-3">
                <form onSubmit={handleSearchSubmit} className="flex items-center gap-2">
                  <div className="relative flex-1 min-w-0">
                    <Search className="w-4 h-4 text-muted absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
                    <input
                      type="text"
                      value={searchInput}
                      onChange={(e) => setSearchInput(e.target.value)}
                      placeholder="Search Drive files or paste URL..."
                      aria-label="Search Google Drive"
                      className="w-full h-9 pl-9 pr-3 rounded-lg bg-alabaster border border-[var(--border-subtle)] focus:border-ink/30 text-[13px] text-ink placeholder:text-muted outline-none"
                    />
                  </div>
                  <div className="flex items-center gap-1.5 shrink-0">
                    <button
                      type="submit"
                      className="h-9 px-3 sm:px-4 rounded-lg bg-[var(--surface-stone)] hover:bg-[var(--surface-hover)] text-[13px] font-medium text-ink cursor-pointer"
                    >
                      Search
                    </button>
                    {driveSearchQuery && (
                      <button
                        type="button"
                        onClick={() => {
                          setSearchInput("");
                          onSearchDrive("");
                        }}
                        className="h-9 px-3 rounded-lg border border-[var(--border-subtle)] text-[12.5px] text-secondary hover:text-ink cursor-pointer"
                      >
                        Clear
                      </button>
                    )}
                  </div>
                </form>

                {/* Folder Breadcrumbs + Select All / Batch Import */}
                <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5 text-[12.5px]">
                  <nav aria-label="Google Drive folders" className="flex flex-wrap items-center gap-1 min-w-0">
                    {driveBreadcrumbs.map((bc, idx) => {
                      const isLast = idx === driveBreadcrumbs.length - 1;
                      return (
                        <React.Fragment key={bc.id}>
                          {idx > 0 && <ChevronRight className="w-3.5 h-3.5 text-muted shrink-0" />}
                          <button
                            type="button"
                            onClick={() => onBrowseDriveFolder(bc.id)}
                            className={`px-1.5 py-0.5 rounded-md transition-colors cursor-pointer truncate max-w-[200px] ${
                              isLast
                                ? "font-semibold text-ink bg-alabaster"
                                : "text-secondary hover:text-ink hover:bg-[var(--surface-hover)]"
                            }`}
                          >
                            {bc.name}
                          </button>
                        </React.Fragment>
                      );
                    })}
                  </nav>

                  {selectableDriveFiles.length > 0 && (
                    <div className="flex items-center gap-3 shrink-0">
                      <button
                        type="button"
                        onClick={toggleSelectAllDrive}
                        className="text-[12px] font-medium text-secondary hover:text-ink cursor-pointer"
                      >
                        {allSelectableChecked
                          ? "Deselect All"
                          : `Select All (${selectableDriveFiles.length})`}
                      </button>
                      {selectedDriveIds.length > 0 && (
                        <button
                          type="button"
                          disabled={batchImporting}
                          onClick={handleBatchImport}
                          className="ragvion-accent-btn h-7 px-3 rounded-lg text-[12px] font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                        >
                          {batchImporting && <Loader2 className="w-3 h-3 animate-spin" />}
                          Import Selected ({selectedDriveIds.length})
                        </button>
                      )}
                    </div>
                  )}
                </div>
              </div>

              {/* Scrollable Drive File List */}
              <div className="max-h-[380px] overflow-y-auto overscroll-contain divide-y divide-[var(--border-subtle)] ragvion-scrollbar">
                {driveLoading ? (
                  <div className="py-10 flex items-center justify-center gap-2 text-[13px] text-muted">
                    <Loader2 className="w-4 h-4 animate-spin" />
                    <span>Loading Google Drive items...</span>
                  </div>
                ) : driveFiles.length === 0 ? (
                  <div className="py-10 px-6 text-center text-[13px] text-muted">
                    No files found in this location. Search by filename, paste a Drive URL, or use Switch Account.
                  </div>
                ) : (
                  driveFiles.map((df) => {
                    if (df.is_folder) {
                      return (
                        <button
                          key={df.id}
                          type="button"
                          onClick={() => onBrowseDriveFolder(df.id)}
                          className="w-full h-[46px] px-4 sm:px-5 bg-alabaster/40 hover:bg-[var(--surface-hover)] transition-colors flex items-center justify-between gap-3 text-left cursor-pointer"
                        >
                          <span className="flex items-center gap-3 flex-1 min-w-0">
                            <Folder className="w-4 h-4 text-amber-500 shrink-0" />
                            <span className="text-[13.5px] font-medium text-ink truncate min-w-0">
                              {df.name}
                            </span>
                          </span>
                          <span className="text-[12px] text-muted shrink-0">Open &rarr;</span>
                        </button>
                      );
                    }

                    const alreadyImported =
                      df.ingested_status === "completed" ||
                      documents.some((d) => d.filename === df.name && d.status === "completed");
                    const isImporting = importingId === df.id;
                    const checked = selectedDriveIds.includes(df.id);
                    const driveFormat = formatDriveFormat(df);
                    const driveSize = formatBytes(df.size_bytes);
                    const driveDate = formatShortDate(df.modified_time);

                    return (
                      <div
                        key={df.id}
                        className={`px-3.5 sm:px-5 py-2.5 min-h-[48px] flex items-center justify-between gap-2.5 sm:gap-3 transition-colors hover:bg-[var(--surface-hover)]/45 ${
                          !df.is_supported ? "opacity-55" : ""
                        }`}
                      >
                        <div className="flex items-center gap-2.5 sm:gap-3 flex-1 min-w-0">
                          {df.is_supported ? (
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={() => toggleSelectDriveId(df.id)}
                              aria-label={`Select ${df.name}`}
                              className="w-4 h-4 rounded accent-obsidian cursor-pointer shrink-0"
                            />
                          ) : (
                            <span className="w-4 h-4 shrink-0" />
                          )}

                          <div className="min-w-0 flex-1">
                            <div className="flex items-center gap-1.5 min-w-0">
                              <span className="text-[13.5px] font-medium text-ink truncate">
                                {df.name}
                              </span>
                              {df.web_view_link && (
                                <a
                                  href={df.web_view_link}
                                  target="_blank"
                                  rel="noopener noreferrer"
                                  aria-label={`Open ${df.name} in Google Drive`}
                                  className="text-muted hover:text-ink shrink-0"
                                >
                                  <ExternalLink className="w-3 h-3" />
                                </a>
                              )}
                            </div>
                            {/* Mobile compact metadata */}
                            <div className="sm:hidden flex flex-wrap items-center gap-x-2 text-[11.5px] text-muted mt-0.5 tabular-nums">
                              <span>{driveFormat}</span>
                              <span>&middot;</span>
                              <span>{driveSize}</span>
                              {df.modified_time && (
                                <>
                                  <span>&middot;</span>
                                  <span>{driveDate}</span>
                                </>
                              )}
                            </div>
                          </div>
                        </div>

                        {/* Desktop Aligned Columns + Uniform Action Slot */}
                        <div className="flex items-center gap-4 shrink-0">
                          <div className="hidden sm:flex items-center gap-5 text-[12px] text-muted tabular-nums">
                            <span className="w-20 text-left font-mono text-[11px] truncate">
                              {driveFormat}
                            </span>
                            <span className="w-16 text-right">{driveSize}</span>
                            <span className="w-24 text-right">{driveDate}</span>
                          </div>

                          <div className="w-auto sm:w-[84px] flex justify-end shrink-0">
                            {!df.is_supported ? (
                              <span className="text-[12px] text-muted">Unsupported</span>
                            ) : alreadyImported ? (
                              <span className="text-[12px] font-medium text-emerald-700 dark:text-emerald-400">
                                Indexed
                              </span>
                            ) : (
                              <button
                                type="button"
                                disabled={isImporting}
                                onClick={() => onImportDriveFile(df.id, chunkStrategy)}
                                className="ragvion-accent-btn h-7 px-3 sm:w-[76px] rounded-lg text-[12px] font-medium inline-flex items-center justify-center cursor-pointer disabled:opacity-50"
                              >
                                {isImporting ? (
                                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                                ) : (
                                  "Import"
                                )}
                              </button>
                            )}
                          </div>
                        </div>
                      </div>
                    );
                  })
                )}

                {driveNextPageToken && (
                  <div className="p-3 bg-paper">
                    <button
                      type="button"
                      onClick={onLoadMoreDriveFiles}
                      disabled={driveLoading}
                      className="w-full h-8 rounded-lg border border-[var(--border-subtle)] text-[12.5px] font-medium text-ink hover:bg-[var(--surface-hover)] transition-colors cursor-pointer disabled:opacity-50"
                    >
                      {driveLoading ? "Loading..." : "Load More Files"}
                    </button>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>

        <div id="github-connector" className="scroll-mt-6">
          <GitHubConnectorCard
            workspaceId={activeWorkspaceId}
            chunkStrategy={chunkStrategy}
            onDocumentsChanged={() => {
              bumpIngestionMonitor();
              return onDocumentsChanged?.();
            }}
            ingestionActivity={
              <UnifiedIngestionMonitor
                jobs={githubIngestionJobs}
                onCancelJob={ingestion.cancelJob}
                onRetryJob={ingestion.retryJob}
                onDismissJob={ingestion.dismissJob}
                onDismissJobs={ingestion.dismissJobs}
                title="GitHub Ingestion Activity"
                embedded
              />
            }
          />
        </div>

        <div id="notion-connector" className="scroll-mt-6">
          <NotionConnectorCard
            workspaceId={activeWorkspaceId}
            chunkStrategy={chunkStrategy}
            onDocumentsChanged={() => {
              bumpIngestionMonitor();
              return onDocumentsChanged?.();
            }}
            ingestionActivity={
              <UnifiedIngestionMonitor
                jobs={notionIngestionJobs}
                onCancelJob={ingestion.cancelJob}
                onRetryJob={ingestion.retryJob}
                onDismissJob={ingestion.dismissJob}
                onDismissJobs={ingestion.dismissJobs}
                title="Notion Ingestion Activity"
                embedded
              />
            }
          />
        </div>

        <WebKnowledgeImportCard
          workspaceId={activeWorkspaceId}
          chunkStrategy={chunkStrategy}
          onDocumentsChanged={() => {
            bumpIngestionMonitor();
            return onDocumentsChanged?.();
          }}
          ingestionActivity={
            <UnifiedIngestionMonitor
              jobs={webIngestionJobs}
              onCancelJob={ingestion.cancelJob}
              onRetryJob={ingestion.retryJob}
              onDismissJob={ingestion.dismissJob}
              onDismissJobs={ingestion.dismissJobs}
              title="Web Ingestion Activity"
              embedded
            />
          }
        />
      </section>
    </div>
  );
}
