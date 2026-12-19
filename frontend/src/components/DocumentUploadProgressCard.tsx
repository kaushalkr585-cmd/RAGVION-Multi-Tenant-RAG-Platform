"use client";

import React, { useState } from "react";
import {
  AlertCircle,
  Check,
  ChevronDown,
  ChevronUp,
  File,
  FileCode2,
  FileSpreadsheet,
  FileText,
  Loader2,
  RotateCcw,
  X,
} from "@/components/icons";
import { ManagedDocument, UploadTransferItem } from "@/lib/types";
import {
  BatchProgressSummary,
  derivePipelineView,
  formatDocumentTypeLabel,
  formatUploadBytes,
} from "@/lib/uploadProgress";

function DocumentFormatBadge({ filename, fileType }: { filename: string; fileType?: string }) {
  const label = formatDocumentTypeLabel(filename, fileType);
  if (label === "PDF") {
    return (
      <div className="w-7 h-7 rounded-md bg-red-500/15 border border-red-500/25 flex items-center justify-center shrink-0">
        <span className="text-[9px] font-bold tracking-tight text-red-500 dark:text-red-400">
          PDF
        </span>
      </div>
    );
  }
  if (label === "DOCX") {
    return (
      <div className="w-7 h-7 rounded-md bg-blue-500/15 border border-blue-500/25 flex items-center justify-center shrink-0">
        <FileText className="w-3.5 h-3.5 text-blue-500 dark:text-blue-400" />
      </div>
    );
  }
  if (label === "CSV" || label === "XLSX") {
    return (
      <div className="w-7 h-7 rounded-md bg-emerald-500/15 border border-emerald-500/25 flex items-center justify-center shrink-0">
        <FileSpreadsheet className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400" />
      </div>
    );
  }
  if (label === "MD" || label === "MARKDOWN") {
    return (
      <div className="w-7 h-7 rounded-md bg-[var(--surface-stone)] border border-[var(--border-subtle)] flex items-center justify-center shrink-0">
        <FileCode2 className="w-3.5 h-3.5 text-secondary" />
      </div>
    );
  }
  return (
    <div className="w-7 h-7 rounded-md bg-[var(--surface-stone)] border border-[var(--border-subtle)] flex items-center justify-center shrink-0">
      <File className="w-3.5 h-3.5 text-secondary" />
    </div>
  );
}

export function UploadTransferCard({
  item,
  onCancel,
  onRetry,
  onDismiss,
}: {
  item: UploadTransferItem;
  onCancel?: (localId: string) => void;
  onRetry?: (localId: string) => void;
  onDismiss?: (localId: string) => void;
}) {
  const formatLabel = formatDocumentTypeLabel(item.filename, item.fileType);
  const totalLabel = formatUploadBytes(item.totalBytes || item.fileSizeBytes);
  const loadedLabel = formatUploadBytes(item.loadedBytes);
  const isError = item.phase === "upload_failed";
  const isCancelled = item.phase === "cancelled";

  return (
    <div className="ragvion-section-reveal rounded-xl border border-[var(--border-subtle)] bg-paper px-4 py-3.5 space-y-2.5">
      {/* Header Row */}
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-center gap-2.5 min-w-0">
          <DocumentFormatBadge filename={item.filename} fileType={item.fileType} />
          <div className="min-w-0">
            <div className="text-[13px] font-semibold text-ink truncate" title={item.filename}>
              {item.filename}
            </div>
            <div className="text-[11.5px] text-muted tabular-nums">
              {totalLabel} &middot; {formatLabel}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <span
            className={`px-2.5 py-0.5 rounded-full text-[11px] font-medium border ${
              isError
                ? "bg-red-500/12 text-red-600 dark:text-red-400 border-red-500/25"
                : isCancelled
                ? "bg-[var(--surface-stone)] text-muted border-[var(--border-subtle)]"
                : "bg-blue-500/12 text-blue-600 dark:text-blue-400 border-blue-500/25"
            }`}
          >
            {isError ? "Upload failed" : isCancelled ? "Cancelled" : "Uploading"}
          </span>

          {item.phase === "uploading" && onCancel && (
            <button
              type="button"
              onClick={() => onCancel(item.localId)}
              aria-label={`Cancel upload for ${item.filename}`}
              title="Cancel upload"
              className="w-6 h-6 rounded-md text-muted hover:text-ink hover:bg-[var(--surface-hover)] flex items-center justify-center transition-colors cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
          {isError && onRetry && (
            <button
              type="button"
              onClick={() => onRetry(item.localId)}
              aria-label={`Retry upload for ${item.filename}`}
              title="Retry upload"
              className="h-6 px-2 rounded-md border border-[var(--border-subtle)] text-[11px] font-medium text-ink hover:bg-[var(--surface-hover)] inline-flex items-center gap-1 cursor-pointer"
            >
              <RotateCcw className="w-3 h-3" />
              <span>Retry</span>
            </button>
          )}
          {(isError || isCancelled) && onDismiss && (
            <button
              type="button"
              onClick={() => onDismiss(item.localId)}
              aria-label={`Dismiss ${item.filename}`}
              title="Dismiss"
              className="w-6 h-6 rounded-md text-muted hover:text-ink hover:bg-[var(--surface-hover)] flex items-center justify-center transition-colors cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Transfer Status & Percentage */}
      <div className="flex items-center justify-between gap-2 text-[12px]">
        <span className={isError ? "text-red-600 dark:text-red-400 truncate" : "text-ink font-medium"}>
          {isError
            ? item.errorMessage || "Network error during upload."
            : isCancelled
            ? "Upload cancelled before queueing"
            : item.uploadPercentage === 100
            ? "Finalizing file transfer..."
            : "Uploading document"}
        </span>
        {!isError && !isCancelled && (
          <span className="tabular-nums font-medium text-blue-600 dark:text-blue-400 shrink-0">
            {item.uploadPercentage}%
          </span>
        )}
      </div>

      {/* Progress Bar */}
      <div className="h-1.5 w-full rounded-full bg-[var(--surface-stone)] overflow-hidden">
        <div
          className={`h-full rounded-full transition-[width] duration-150 ease-out ${
            isError ? "bg-red-500" : isCancelled ? "bg-neutral-500" : "bg-[var(--accent-primary)]"
          }`}
          style={{ width: `${Math.max(item.phase === "uploading" ? 2 : 100, item.uploadPercentage)}%` }}
        />
      </div>

      {/* Real Bytes Counter */}
      {!isError && !isCancelled && (
        <div className="text-[11.5px] text-muted tabular-nums">
          {loadedLabel} of {totalLabel} uploaded
        </div>
      )}
    </div>
  );
}

export function DocumentProcessingCard({
  doc,
  onCancel,
  onRetry,
  onDismiss,
}: {
  doc: ManagedDocument;
  onCancel?: (docId: string) => Promise<void>;
  onRetry?: (docId: string) => Promise<void>;
  onDismiss?: (docId: string) => void;
}) {
  const view = derivePipelineView(doc);
  const formatLabel = formatDocumentTypeLabel(doc.filename, doc.fileType);
  const sizeLabel = formatUploadBytes(doc.fileSizeBytes);

  const badgeClass =
    view.badgeTone === "emerald"
      ? "bg-emerald-500/12 text-emerald-700 dark:text-emerald-400 border-emerald-500/25"
      : view.badgeTone === "red"
      ? "bg-red-500/12 text-red-600 dark:text-red-400 border-red-500/25"
      : view.badgeTone === "blue"
      ? "bg-blue-500/12 text-blue-600 dark:text-blue-400 border-blue-500/25"
      : "bg-[var(--surface-stone)] text-muted border-[var(--border-subtle)]";

  const barClass =
    doc.status === "completed"
      ? "bg-emerald-500"
      : doc.status === "failed"
      ? "bg-red-500"
      : doc.status === "cancelled"
      ? "bg-neutral-500"
      : "bg-[var(--accent-primary)]";

  const pctTextClass =
    doc.status === "completed"
      ? "text-emerald-700 dark:text-emerald-400"
      : doc.status === "failed"
      ? "text-red-600 dark:text-red-400"
      : doc.status === "cancelled"
      ? "text-muted"
      : "text-blue-600 dark:text-blue-400";

  return (
    <div className="ragvion-section-reveal rounded-xl border border-[var(--border-subtle)] bg-paper px-4 py-3.5 space-y-2.5">
      {/* Header Row */}
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-center gap-2.5 min-w-0">
          <DocumentFormatBadge filename={doc.filename} fileType={doc.fileType} />
          <div className="min-w-0">
            <div className="text-[13px] font-semibold text-ink truncate" title={doc.filename}>
              {doc.filename}
            </div>
            <div className="text-[11.5px] text-muted tabular-nums">
              {sizeLabel} &middot; {formatLabel}
              {doc.strategy ? ` · ${doc.strategy}` : ""}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <span className={`px-2.5 py-0.5 rounded-full text-[11px] font-medium border ${badgeClass}`}>
            {view.badgeLabel}
          </span>

          {!view.isTerminal && onCancel && (
            <button
              type="button"
              onClick={() => void onCancel(doc.id)}
              aria-label={`Cancel processing for ${doc.filename}`}
              title="Cancel processing"
              className="h-6 px-2 rounded-md border border-[var(--border-subtle)] text-[11px] font-medium text-muted hover:text-ink hover:bg-[var(--surface-hover)] cursor-pointer"
            >
              Cancel
            </button>
          )}
          {(doc.status === "failed" || doc.status === "cancelled") && onRetry && (
            <button
              type="button"
              onClick={() => void onRetry(doc.id)}
              className="h-6 px-2 rounded-md border border-[var(--border-subtle)] text-[11px] font-medium text-ink hover:bg-[var(--surface-hover)] inline-flex items-center gap-1 cursor-pointer"
            >
              <RotateCcw className="w-3 h-3" />
              <span>Retry</span>
            </button>
          )}
          {view.isTerminal && onDismiss && (
            <button
              type="button"
              onClick={() => onDismiss(doc.id)}
              aria-label={`Dismiss card for ${doc.filename}`}
              title="Dismiss"
              className="w-6 h-6 rounded-md text-muted hover:text-ink hover:bg-[var(--surface-hover)] flex items-center justify-center transition-colors cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Optional Phase 1 -> Phase 2 Transition Indicator */}
      {doc.uploadCompleted && !view.isTerminal && doc.currentStage !== "downloading" && (
        <div className="space-y-1 pb-1.5 border-b border-[var(--border-subtle)]">
          <div className="flex items-center justify-between gap-2 text-[11px] text-emerald-700 dark:text-emerald-400 font-medium">
            <span className="inline-flex items-center gap-1">
              <Check className="w-3 h-3" />
              Upload completed
            </span>
            <span className="tabular-nums">100%</span>
          </div>
          <div className="h-1 w-full rounded-full bg-emerald-500/20 overflow-hidden">
            <div className="h-full w-full rounded-full bg-emerald-500" />
          </div>
        </div>
      )}

      {/* Stage Headline & Percentage */}
      <div className="flex items-center justify-between gap-2 text-[12px]">
        <span
          className={`font-medium truncate ${
            doc.status === "failed" ? "text-red-600 dark:text-red-400" : "text-ink"
          }`}
          title={view.headline}
        >
          {view.headline}
        </span>
        <span className={`tabular-nums font-medium shrink-0 ${pctTextClass}`}>
          {view.progressIndeterminate ? "In progress" : `${view.progressPct}%`}
        </span>
      </div>

      {/* Progress Bar */}
      <div className="h-1.5 w-full rounded-full bg-[var(--surface-stone)] overflow-hidden">
        {view.progressIndeterminate ? (
          <div className="h-full w-2/5 rounded-full bg-[var(--accent-primary)] animate-pulse" />
        ) : (
          <div
            className={`h-full rounded-full transition-[width] duration-300 ease-out ${barClass}`}
            style={{ width: `${Math.max(doc.status === "queued" ? 5 : 4, view.progressPct)}%` }}
          />
        )}
      </div>

      {/* Real Backend Pipeline Timeline */}
      <div className="pt-1 space-y-1.5">
        {view.steps.map((step, idx) => {
          const isLast = idx === view.steps.length - 1;
          return (
            <div key={step.key} className="flex items-start gap-2.5 text-[12px]">
              <div className="flex flex-col items-center shrink-0 w-4 pt-0.5">
                {step.state === "completed" ? (
                  <span className="w-4 h-4 rounded-full bg-emerald-500/20 text-emerald-600 dark:text-emerald-400 flex items-center justify-center">
                    <Check className="w-2.5 h-2.5" />
                  </span>
                ) : step.state === "active" ? (
                  <span className="w-4 h-4 flex items-center justify-center text-blue-600 dark:text-blue-400">
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  </span>
                ) : step.state === "failed" ? (
                  <span className="w-4 h-4 rounded-full bg-red-500/20 text-red-600 dark:text-red-400 flex items-center justify-center">
                    <AlertCircle className="w-3 h-3" />
                  </span>
                ) : (
                  <span className="w-4 h-4 flex items-center justify-center text-[11px] font-medium text-muted tabular-nums">
                    {step.stepNumber}
                  </span>
                )}
                {!isLast && (
                  <span
                    aria-hidden="true"
                    className="w-px h-2.5 mt-0.5 bg-[var(--border-subtle)]"
                  />
                )}
              </div>

              <div className="min-w-0 flex-1 pb-0.5">
                <div
                  className={
                    step.state === "completed"
                      ? "text-emerald-700 dark:text-emerald-400 font-medium leading-4"
                      : step.state === "active"
                      ? "text-ink font-semibold leading-4"
                      : step.state === "failed"
                      ? "text-red-600 dark:text-red-400 font-medium leading-4"
                      : "text-muted leading-4"
                  }
                >
                  {step.label}
                </div>
                {step.detail && (
                  <div className="mt-1 pl-2 border-l border-[var(--border-subtle)] text-[11.5px] text-secondary tabular-nums">
                    {step.detail}
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function UploadBatchSummary({
  summary,
  title = "Upload & Ingestion Progress",
  onDismissCompleted,
  defaultExpanded = true,
  children,
}: {
  summary: BatchProgressSummary;
  title?: string;
  onDismissCompleted?: () => void;
  defaultExpanded?: boolean;
  children?: React.ReactNode;
}) {
  const [expanded, setExpanded] = useState(defaultExpanded);
  const activeCount = summary.uploading + summary.processing + summary.pending;
  const allDone = summary.total > 0 && activeCount === 0;

  return (
    <div className="rounded-xl border border-[var(--border-subtle)] bg-paper/80 overflow-hidden">
      <div className="px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] bg-[var(--surface-stone)]/40">
        <button
          type="button"
          onClick={() => setExpanded((prev) => !prev)}
          className="flex items-center gap-2 min-w-0 text-left cursor-pointer"
          aria-expanded={expanded}
        >
          {expanded ? (
            <ChevronUp className="w-3.5 h-3.5 text-muted shrink-0" />
          ) : (
            <ChevronDown className="w-3.5 h-3.5 text-muted shrink-0" />
          )}
          <span className="text-[12.5px] font-semibold text-ink truncate">{title}</span>
          <span className="text-[11px] text-muted tabular-nums shrink-0">
            {summary.completed}/{summary.total} ready
            {activeCount > 0 ? ` · ${activeCount} active` : ""}
            {summary.failed > 0 ? ` · ${summary.failed} failed` : ""}
          </span>
        </button>

        <div className="flex items-center gap-2.5 shrink-0">
          <span
            className={`text-[11.5px] font-medium tabular-nums ${
              allDone && summary.failed === 0
                ? "text-emerald-700 dark:text-emerald-400"
                : summary.failed > 0 && activeCount === 0
                ? "text-red-600 dark:text-red-400"
                : "text-blue-600 dark:text-blue-400"
            }`}
          >
            {summary.hasIndeterminate && activeCount > 0 ? "In progress" : `${summary.overallPct}%`}
          </span>
          {summary.completed > 0 && onDismissCompleted && (
            <button
              type="button"
              onClick={onDismissCompleted}
              className="text-[11px] font-medium text-muted hover:text-ink transition-colors cursor-pointer"
            >
              Clear done
            </button>
          )}
        </div>
      </div>

      <div className="h-1 w-full bg-[var(--surface-stone)] overflow-hidden">
        {summary.hasIndeterminate && activeCount > 0 ? (
          <div className="h-full w-1/2 rounded-full bg-[var(--accent-primary)] animate-pulse" />
        ) : (
          <div
            className={`h-full transition-[width] duration-300 ease-out ${
              allDone && summary.failed === 0
                ? "bg-emerald-500"
                : summary.failed > 0 && activeCount === 0
                ? "bg-red-500"
                : "bg-[var(--accent-primary)]"
            }`}
            style={{ width: `${Math.max(activeCount > 0 ? 4 : 0, summary.overallPct)}%` }}
          />
        )}
      </div>

      {expanded && children && <div className="p-3 space-y-2.5">{children}</div>}
    </div>
  );
}
