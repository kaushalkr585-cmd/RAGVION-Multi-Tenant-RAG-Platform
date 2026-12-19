"use client";

import React from "react";
import { X, Eye } from "@/components/icons";
import { ManagedDocument } from "@/lib/types";

interface FannedDocumentCardsProps {
  selectedFiles: ManagedDocument[];
  compact?: boolean;
  onClick?: () => void;
  onSelectDocument?: (doc: ManagedDocument) => void;
  onRemoveFile?: (id: string) => void;
}

/**
 * Tactile Claude-inspired fanned document cards emerging from behind the message composer.
 * Dynamically displays physical-looking paper sheets with realistic document skeletons,
 * file-type pills, filenames, interactive preview triggers, and quick-remove buttons.
 */
export function FannedDocumentCards({
  selectedFiles,
  compact = false,
  onClick,
  onSelectDocument,
  onRemoveFile,
}: FannedDocumentCardsProps) {
  // If no files are attached, restore the clean empty-composer appearance
  if (!selectedFiles || selectedFiles.length === 0) {
    return null;
  }

  const visible = selectedFiles.slice(0, 3);
  const overflowCount = selectedFiles.length - visible.length;

  // Responsive sheet sizing
  const sheetW = compact ? "w-[96px] sm:w-[116px]" : "w-[118px] sm:w-[144px]";
  const sheetH = compact ? "h-[58px] sm:h-[66px]" : "h-[68px] sm:h-[82px]";

  // Rotation and stacking offsets for 1, 2, or 3 visible physical sheets
  const activeConfigs =
    visible.length === 1
      ? [{ rot: "-rotate-[2deg]", shift: "", z: "z-[1]" }]
      : visible.length === 2
      ? [
          { rot: "-rotate-[6deg]", shift: "", z: "z-[1]" },
          { rot: "rotate-[4deg]", shift: "-ml-7 sm:-ml-8", z: "z-[2]" },
        ]
      : [
          { rot: "-rotate-[8deg]", shift: "", z: "z-[1]" },
          { rot: "-rotate-[1deg]", shift: "-ml-7 sm:-ml-8", z: "z-[2]" },
          { rot: "rotate-[7deg]", shift: "-ml-7 sm:-ml-8", z: "z-[3]" },
        ];

  const getDocMeta = (filename: string) => {
    const ext = filename.split(".").pop()?.toLowerCase() || "doc";
    if (ext === "pdf") {
      return {
        label: "PDF",
        badgeClass: "text-rose-600 dark:text-rose-400 bg-rose-500/10 border-rose-500/20",
        isSpreadsheet: false,
      };
    }
    if (ext === "docx" || ext === "doc") {
      return {
        label: "DOCX",
        badgeClass: "text-sky-600 dark:text-sky-400 bg-sky-500/10 border-sky-500/20",
        isSpreadsheet: false,
      };
    }
    if (ext === "csv" || ext === "xlsx" || ext === "xls") {
      return {
        label: ext.toUpperCase(),
        badgeClass: "text-emerald-600 dark:text-emerald-400 bg-emerald-500/10 border-emerald-500/20",
        isSpreadsheet: true,
      };
    }
    if (ext === "md" || ext === "markdown") {
      return {
        label: "MD",
        badgeClass: "text-amber-600 dark:text-amber-400 bg-amber-500/10 border-amber-500/20",
        isSpreadsheet: false,
      };
    }
    return {
      label: ext.toUpperCase(),
      badgeClass: "text-muted bg-stone dark:bg-white/[0.08] border-black/[0.06] dark:border-white/[0.08]",
      isSpreadsheet: false,
    };
  };

  return (
    <div
      aria-label="Attached documents preview stack"
      className="doc-fan-group ragvion-section-reveal flex items-end select-none relative z-0 origin-bottom pointer-events-auto"
    >
      {visible.map((doc, idx) => {
        const cfg = activeConfigs[idx];
        const meta = getDocMeta(doc.filename);

        return (
          <div
            key={doc.id}
            role="button"
            tabIndex={0}
            aria-label={`Preview ${doc.filename}`}
            onClick={() => (onSelectDocument ? onSelectDocument(doc) : onClick?.())}
            onKeyDown={(e) => {
              if (e.target !== e.currentTarget) return;
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                if (onSelectDocument) onSelectDocument(doc);
                else onClick?.();
              }
            }}
            title={doc.filename}
            className={`doc-sheet group relative ${cfg.z} ${cfg.rot} ${cfg.shift} ${sheetW} ${sheetH} rounded-t-xl p-2 sm:p-2.5 origin-bottom flex flex-col justify-between overflow-hidden cursor-pointer shadow-sm hover:shadow-md hover:-translate-y-1.5 hover:z-[5] hover:bg-alabaster dark:hover:bg-[#242422] hover:border-ink/30 dark:hover:border-white/30 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ink/40 transition-all duration-200`}
          >
            {/* Top Sheet Header: File Type Badge, Truncated Filename, and Remove Button */}
            <div className="flex items-center justify-between gap-1 w-full">
              <span
                className={`text-[7px] sm:text-[8px] font-mono font-bold uppercase tracking-wider px-1 py-0.5 rounded border leading-none ${meta.badgeClass}`}
              >
                {meta.label}
              </span>

              <span className="text-[8.5px] sm:text-[9.5px] font-medium text-ink truncate leading-tight flex-1 ml-1 text-left">
                {doc.filename}
              </span>

              {onRemoveFile && (
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    onRemoveFile(doc.id);
                  }}
                  title={`Remove ${doc.filename}`}
                  aria-label={`Remove ${doc.filename}`}
                  className="ragvion-btn inline-flex h-5 w-5 items-center justify-center opacity-60 hover:opacity-100 rounded-full hover:bg-black/10 dark:hover:bg-white/15 text-muted hover:text-ink shrink-0 cursor-pointer"
                >
                  <X className="w-2.5 h-2.5" />
                </button>
              )}
            </div>

            {/* Document Content Skeleton Preview (mimicking physical printed sheets) */}
            {meta.isSpreadsheet ? (
              // Miniature spreadsheet grid representation
              <div className="space-y-1 my-0.5 opacity-60">
                <div className="grid grid-cols-3 gap-0.5">
                  <div className="h-1 bg-black/25 dark:bg-white/25 rounded-xs" />
                  <div className="h-1 bg-black/25 dark:bg-white/25 rounded-xs" />
                  <div className="h-1 bg-black/25 dark:bg-white/25 rounded-xs" />
                </div>
                <div className="grid grid-cols-3 gap-0.5">
                  <div className="h-1 bg-black/10 dark:bg-white/10 rounded-xs" />
                  <div className="h-1 bg-black/10 dark:bg-white/10 rounded-xs" />
                  <div className="h-1 bg-black/10 dark:bg-white/10 rounded-xs" />
                </div>
                <div className="grid grid-cols-3 gap-0.5">
                  <div className="h-1 bg-black/10 dark:bg-white/10 rounded-xs" />
                  <div className="h-1 bg-black/10 dark:bg-white/10 rounded-xs" />
                  <div className="h-1 bg-black/10 dark:bg-white/10 rounded-xs" />
                </div>
              </div>
            ) : (
              // Miniature text document paragraph lines
              <div className="space-y-1 sm:space-y-1.5 my-0.5 opacity-60">
                <div className="h-[2px] w-full bg-black/20 dark:bg-white/20 rounded-full" />
                <div className="h-[2px] w-4/5 bg-black/15 dark:bg-white/15 rounded-full" />
                <div className="h-[2px] w-11/12 bg-black/15 dark:bg-white/15 rounded-full" />
                <div className="h-[2px] w-2/3 bg-black/10 dark:bg-white/10 rounded-full" />
              </div>
            )}

            {/* Subtle bottom page curl / preview indicator */}
            <div className="flex items-center justify-between text-[7px] text-muted font-mono leading-none pt-0.5">
              <span>p.1</span>
              <span className="flex items-center gap-1">
                <Eye
                  className="w-2.5 h-2.5 text-ink/70 opacity-0 group-hover:opacity-100 group-focus-visible:opacity-100 transition-opacity"
                  aria-hidden="true"
                />
                {doc.source === "google_drive" && (
                  <span className="w-1.5 h-1.5 rounded-full bg-[#00ac47]" title="Google Drive Synced" />
                )}
              </span>
            </div>
          </div>
        );
      })}

      {/* Overflow Badge if >3 files are active */}
      {overflowCount > 0 && (
        <button
          type="button"
          onClick={onClick}
          title={`+${overflowCount} more files attached`}
          className="relative z-[4] -ml-3 mb-2 px-1.5 py-0.5 rounded-full bg-obsidian text-alabaster font-mono text-[8.5px] font-semibold border border-black/10 dark:border-white/20 shadow-sm hover:scale-105 transition cursor-pointer"
        >
          +{overflowCount}
        </button>
      )}
    </div>
  );
}
