"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  ChevronLeft,
  ChevronRight,
  Download,
  File,
  FileCode2,
  FileSpreadsheet,
  FileText,
  Loader2,
  Minus,
  Plus,
  RotateCcw,
  X,
} from "@/components/icons";
import type { PDFDocumentProxy, PDFPageProxy, RenderTask } from "pdfjs-dist";
import { downloadDocumentFile, fetchDocumentBinary, fetchDocumentPreview } from "@/lib/api";
import { useAnimatedPresence } from "@/lib/motion";
import {
  DocumentPreviewResponse,
  DocxPreviewBlock,
  DocxTextRun,
  ManagedDocument,
  PreviewTableSheet,
} from "@/lib/types";
import { MarkdownRenderer } from "./MarkdownRenderer";

interface DocumentPreviewModalProps {
  document: ManagedDocument | null;
  onClose: () => void;
  isGuest?: boolean;
  guestSessionId?: string;
}

function formatFileSize(bytes?: number | null): string {
  if (!bytes || bytes <= 0) return "";
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(1)} KB`;
  return `${(kb / 1024).toFixed(2)} MB`;
}

function getFormatMeta(filename: string, fileType?: string) {
  const ext = (filename.split(".").pop() || fileType || "file").toLowerCase();
  if (ext === "pdf") {
    return {
      label: "PDF",
      Icon: FileText,
      badgeClass: "text-rose-400 bg-rose-500/10 border-rose-500/20",
    };
  }
  if (ext === "docx" || ext === "doc") {
    return {
      label: "DOCX",
      Icon: FileText,
      badgeClass: "text-sky-400 bg-sky-500/10 border-sky-500/20",
    };
  }
  if (ext === "csv" || ext === "xlsx" || ext === "xls") {
    return {
      label: ext.toUpperCase(),
      Icon: FileSpreadsheet,
      badgeClass: "text-emerald-400 bg-emerald-500/10 border-emerald-500/20",
    };
  }
  if (ext === "md" || ext === "markdown") {
    return {
      label: "MD",
      Icon: FileCode2,
      badgeClass: "text-amber-400 bg-amber-500/10 border-amber-500/20",
    };
  }
  if (ext === "txt") {
    return {
      label: "TXT",
      Icon: FileText,
      badgeClass: "text-secondary bg-white/[0.06] border-[var(--border-subtle)]",
    };
  }
  return {
    label: ext.toUpperCase(),
    Icon: File,
    badgeClass: "text-muted bg-white/[0.06] border-[var(--border-subtle)]",
  };
}

interface PdfPageCanvasProps {
  pdfDoc: PDFDocumentProxy;
  pageNumber: number;
  containerWidth: number;
  zoom: number;
  scrollRoot: HTMLElement | null;
  registerPageRef: (pageNum: number, el: HTMLDivElement | null) => void;
}

function PdfPageCanvas({
  pdfDoc,
  pageNumber,
  containerWidth,
  zoom,
  scrollRoot,
  registerPageRef,
}: PdfPageCanvasProps) {
  const wrapperRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [isNearViewport, setIsNearViewport] = useState(pageNumber <= 2);
  const [pageSize, setPageSize] = useState<{ width: number; height: number } | null>(null);
  const [renderError, setRenderError] = useState<string | null>(null);

  const setRefs = useCallback(
    (el: HTMLDivElement | null) => {
      wrapperRef.current = el;
      registerPageRef(pageNumber, el);
    },
    [pageNumber, registerPageRef]
  );

  // Lazy visibility tracking for large PDFs
  useEffect(() => {
    const el = wrapperRef.current;
    if (!el) return;
    if (typeof IntersectionObserver === "undefined") {
      setIsNearViewport(true);
      return;
    }
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            setIsNearViewport(true);
          }
        }
      },
      {
        root: scrollRoot,
        rootMargin: "450px 0px",
        threshold: 0.01,
      }
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, [scrollRoot]);

  // Compute exact CSS dimensions even before rendering so scroll height stays accurate
  useEffect(() => {
    let cancelled = false;
    let pageObj: PDFPageProxy | null = null;
    let renderTask: RenderTask | null = null;

    const run = async () => {
      try {
        pageObj = await pdfDoc.getPage(pageNumber);
        if (cancelled) return;

        const baseViewport = pageObj.getViewport({ scale: 1 });
        const targetFitWidth = Math.max(260, Math.min(containerWidth - 32, 820));
        const fitScale = targetFitWidth / baseViewport.width;
        const effectiveScale = Math.max(0.25, fitScale * zoom);
        const viewport = pageObj.getViewport({ scale: effectiveScale });

        setPageSize({
          width: Math.floor(viewport.width),
          height: Math.floor(viewport.height),
        });

        if (!isNearViewport || !canvasRef.current) return;

        const canvas = canvasRef.current;
        const ctx = canvas.getContext("2d");
        if (!ctx) return;

        const dpr = typeof window !== "undefined" ? Math.min(window.devicePixelRatio || 1, 2) : 1;
        canvas.width = Math.floor(viewport.width * dpr);
        canvas.height = Math.floor(viewport.height * dpr);
        canvas.style.width = `${Math.floor(viewport.width)}px`;
        canvas.style.height = `${Math.floor(viewport.height)}px`;

        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, viewport.width, viewport.height);

        renderTask = pageObj.render({
          canvasContext: ctx,
          canvas,
          viewport,
        });
        await renderTask.promise;
        if (!cancelled) setRenderError(null);
      } catch (err: unknown) {
        if (cancelled) return;
        const name = (err as { name?: string })?.name;
        if (name === "RenderingCancelledException") return;
        setRenderError("Could not render this page.");
      }
    };

    void run();

    return () => {
      cancelled = true;
      if (renderTask) {
        try {
          renderTask.cancel();
        } catch {
          // ignore
        }
      }
      if (pageObj) {
        try {
          pageObj.cleanup();
        } catch {
          // ignore
        }
      }
    };
  }, [pdfDoc, pageNumber, containerWidth, zoom, isNearViewport]);

  const widthPx = pageSize?.width ?? Math.max(260, Math.min(containerWidth - 32, 720));
  const heightPx = pageSize?.height ?? Math.round(widthPx * 1.294);

  return (
    <div
      ref={setRefs}
      data-page-number={pageNumber}
      style={{ width: `${widthPx}px`, minHeight: `${heightPx}px` }}
      className="mx-auto relative rounded-md overflow-hidden bg-white shadow-[0_6px_24px_rgba(0,0,0,0.28)] border border-black/10 flex items-center justify-center shrink-0"
    >
      {renderError ? (
        <div className="p-6 text-xs text-neutral-600">{renderError}</div>
      ) : (
        <canvas ref={canvasRef} className="block" />
      )}
      {!isNearViewport && (
        <div className="absolute inset-0 flex items-center justify-center text-xs font-mono text-neutral-400">
          Page {pageNumber}
        </div>
      )}
    </div>
  );
}

function PdfDocumentViewer({ pdfBytes }: { pdfBytes: Uint8Array }) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const pageRefs = useRef<Map<number, HTMLDivElement>>(new Map());
  const [pdfDoc, setPdfDoc] = useState<PDFDocumentProxy | null>(null);
  const [numPages, setNumPages] = useState(0);
  const [currentPage, setCurrentPage] = useState(1);
  const [zoom, setZoom] = useState(1);
  const [containerWidth, setContainerWidth] = useState(760);
  const [loadingPdf, setLoadingPdf] = useState(true);
  const [pdfError, setPdfError] = useState<string | null>(null);

  const registerPageRef = useCallback((pageNum: number, el: HTMLDivElement | null) => {
    if (el) {
      pageRefs.current.set(pageNum, el);
    } else {
      pageRefs.current.delete(pageNum);
    }
  }, []);

  // Measure scroll viewport width so zoom=1 fits cleanly
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const updateWidth = () => {
      if (el.clientWidth > 0) setContainerWidth(el.clientWidth);
    };
    updateWidth();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(updateWidth);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Load PDF document via pdfjs-dist Web Worker
  useEffect(() => {
    let active = true;
    let loadedDoc: PDFDocumentProxy | null = null;
    let loadingTask: ReturnType<typeof import("pdfjs-dist")["getDocument"]> | null = null;
    setLoadingPdf(true);
    setPdfError(null);
    setCurrentPage(1);

    const load = async () => {
      try {
        const pdfjsLib = await import("pdfjs-dist");
        pdfjsLib.GlobalWorkerOptions.workerSrc = "/pdf.worker.min.mjs";
        loadingTask = pdfjsLib.getDocument({ data: pdfBytes.slice() });
        loadedDoc = await loadingTask.promise;
        if (!active) {
          await loadingTask.destroy().catch(() => {});
          return;
        }
        setPdfDoc(loadedDoc);
        setNumPages(loadedDoc.numPages);
        setLoadingPdf(false);
      } catch (err) {
        if (!active) return;
        setPdfError(err instanceof Error ? err.message : "Failed to parse PDF document.");
        setLoadingPdf(false);
      }
    };

    void load();
    return () => {
      active = false;
      if (loadedDoc) {
        void loadedDoc.cleanup().catch(() => {});
      }
      if (loadingTask && !loadingTask.destroyed) {
        void loadingTask.destroy().catch(() => {});
      }
    };
  }, [pdfBytes]);

  // Track currently visible page while scrolling
  const handleScroll = useCallback(() => {
    const root = scrollRef.current;
    if (!root || numPages === 0) return;
    const rootRect = root.getBoundingClientRect();
    const targetY = rootRect.top + rootRect.height * 0.35;

    let closestPage = currentPage;
    let minDistance = Number.POSITIVE_INFINITY;
    pageRefs.current.forEach((el, pNum) => {
      const rect = el.getBoundingClientRect();
      const centerY = rect.top + rect.height / 2;
      const dist = Math.abs(centerY - targetY);
      if (dist < minDistance) {
        minDistance = dist;
        closestPage = pNum;
      }
    });
    if (closestPage !== currentPage) {
      setCurrentPage(closestPage);
    }
  }, [currentPage, numPages]);

  const scrollToPage = useCallback(
    (target: number) => {
      const clamped = Math.max(1, Math.min(numPages, target));
      setCurrentPage(clamped);
      const el = pageRefs.current.get(clamped);
      if (el) {
        el.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    },
    [numPages]
  );

  const pageNumbers = useMemo(
    () => Array.from({ length: numPages }, (_, idx) => idx + 1),
    [numPages]
  );

  return (
    <div className="flex flex-col flex-1 min-h-0">
      {/* Compact PDF Toolbar */}
      <div className="shrink-0 px-3 sm:px-4 py-2 border-b border-[var(--border-subtle)] bg-alabaster/60 dark:bg-[#171716] flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={loadingPdf || currentPage <= 1}
            onClick={() => scrollToPage(currentPage - 1)}
            aria-label="Previous page"
            className="h-7 w-7 rounded-md border border-[var(--border-subtle)] bg-paper hover:bg-[var(--surface-hover)] disabled:opacity-40 flex items-center justify-center text-ink transition cursor-pointer"
          >
            <ChevronLeft className="w-3.5 h-3.5" />
          </button>
          <span className="px-2 font-mono text-[11.5px] text-secondary tabular-nums select-none">
            Page <strong className="text-ink font-medium">{numPages > 0 ? currentPage : "-"}</strong> of{" "}
            {numPages > 0 ? numPages : "-"}
          </span>
          <button
            type="button"
            disabled={loadingPdf || currentPage >= numPages}
            onClick={() => scrollToPage(currentPage + 1)}
            aria-label="Next page"
            className="h-7 w-7 rounded-md border border-[var(--border-subtle)] bg-paper hover:bg-[var(--surface-hover)] disabled:opacity-40 flex items-center justify-center text-ink transition cursor-pointer"
          >
            <ChevronRight className="w-3.5 h-3.5" />
          </button>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={loadingPdf || zoom <= 0.6}
            onClick={() => setZoom((z) => Math.max(0.6, Number((z - 0.2).toFixed(2))))}
            aria-label="Zoom out"
            className="h-7 w-7 rounded-md border border-[var(--border-subtle)] bg-paper hover:bg-[var(--surface-hover)] disabled:opacity-40 flex items-center justify-center text-ink transition cursor-pointer"
          >
            <Minus className="w-3.5 h-3.5" />
          </button>
          <span className="w-12 text-center font-mono text-[11.5px] text-ink tabular-nums select-none">
            {Math.round(zoom * 100)}%
          </span>
          <button
            type="button"
            disabled={loadingPdf || zoom >= 2.2}
            onClick={() => setZoom((z) => Math.min(2.2, Number((z + 0.2).toFixed(2))))}
            aria-label="Zoom in"
            className="h-7 w-7 rounded-md border border-[var(--border-subtle)] bg-paper hover:bg-[var(--surface-hover)] disabled:opacity-40 flex items-center justify-center text-ink transition cursor-pointer"
          >
            <Plus className="w-3.5 h-3.5" />
          </button>
          {zoom !== 1 && (
            <button
              type="button"
              onClick={() => setZoom(1)}
              aria-label="Reset zoom"
              title="Fit width"
              className="h-7 px-2 rounded-md border border-[var(--border-subtle)] bg-paper hover:bg-[var(--surface-hover)] flex items-center gap-1 text-[11px] text-secondary hover:text-ink transition cursor-pointer"
            >
              <RotateCcw className="w-3 h-3" />
              <span>Fit</span>
            </button>
          )}
        </div>
      </div>

      {/* Scrollable PDF Pages */}
      <div
        ref={scrollRef}
        onScroll={handleScroll}
        className="flex-1 min-h-0 overflow-auto overscroll-contain bg-stone/60 dark:bg-[#111110] p-4 sm:p-6 space-y-5"
      >
        {loadingPdf ? (
          <div className="h-full min-h-[260px] flex flex-col items-center justify-center gap-2 text-xs text-muted">
            <Loader2 className="w-5 h-5 animate-spin text-ink" />
            <span>Rendering PDF pages...</span>
          </div>
        ) : pdfError ? (
          <div className="max-w-md mx-auto my-12 p-4 rounded-xl border border-red-500/25 bg-red-500/10 text-xs text-red-400 flex items-start gap-2.5">
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
            <span>{pdfError}</span>
          </div>
        ) : pdfDoc ? (
          pageNumbers.map((pNum) => (
            <PdfPageCanvas
              key={pNum}
              pdfDoc={pdfDoc}
              pageNumber={pNum}
              containerWidth={containerWidth}
              zoom={zoom}
              scrollRoot={scrollRef.current}
              registerPageRef={registerPageRef}
            />
          ))
        ) : null}
      </div>
    </div>
  );
}

function renderDocxRuns(runs: DocxTextRun[]) {
  return runs.map((run, idx) => {
    let node: React.ReactNode = run.text;
    if (run.code) {
      node = (
        <code className="font-mono text-[0.9em] px-1 py-0.5 rounded bg-stone/70 dark:bg-white/[0.08]">
          {node}
        </code>
      );
    }
    if (run.bold) node = <strong>{node}</strong>;
    if (run.italic) node = <em>{node}</em>;
    if (run.underline) node = <span className="underline">{node}</span>;
    return <React.Fragment key={idx}>{node}</React.Fragment>;
  });
}

function DocxDocumentViewer({
  blocks,
  truncated,
}: {
  blocks: DocxPreviewBlock[];
  truncated?: boolean;
}) {
  if (!blocks.length) {
    return (
      <div className="p-8 text-center text-xs text-muted">
        This DOCX document contains no extractable text or table content.
      </div>
    );
  }

  return (
    <div className="max-w-[740px] mx-auto px-5 sm:px-8 py-6 sm:py-8 space-y-4 text-[14.5px] leading-[1.7] text-ink">
      {blocks.map((block, idx) => {
        if (block.type === "heading") {
          const sizeClass =
            block.level <= 1
              ? "text-xl sm:text-2xl font-semibold pt-2"
              : block.level === 2
              ? "text-lg sm:text-xl font-semibold pt-2"
              : block.level === 3
              ? "text-base font-semibold pt-1.5"
              : "text-sm font-semibold pt-1";
          return (
            <h3 key={idx} className={`${sizeClass} tracking-[-0.01em] text-ink m-0`}>
              {renderDocxRuns(block.runs)}
            </h3>
          );
        }

        if (block.type === "list") {
          const ListTag = block.ordered ? "ol" : "ul";
          return (
            <ListTag
              key={idx}
              className={`${
                block.ordered ? "list-decimal" : "list-disc"
              } pl-6 space-y-1.5 text-ink/90 my-2`}
            >
              {block.items.map((itemRuns, itemIdx) => (
                <li key={itemIdx}>{renderDocxRuns(itemRuns)}</li>
              ))}
            </ListTag>
          );
        }

        if (block.type === "table") {
          return (
            <div
              key={idx}
              className="overflow-x-auto rounded-lg border border-[var(--border-subtle)] my-3"
            >
              <table className="w-full text-left border-collapse text-[13px]">
                <tbody>
                  {block.rows.map((row, rIdx) => (
                    <tr
                      key={rIdx}
                      className={`border-b border-[var(--border-subtle)] last:border-b-0 ${
                        rIdx === 0 ? "bg-stone/50 dark:bg-white/[0.04] font-medium" : ""
                      }`}
                    >
                      {row.map((cell, cIdx) => (
                        <td
                          key={cIdx}
                          className="px-3 py-2 border-r border-[var(--border-subtle)] last:border-r-0 align-top whitespace-pre-wrap"
                        >
                          {cell}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
        }

        return (
          <p key={idx} className="text-ink/90 m-0">
            {renderDocxRuns(block.runs)}
          </p>
        );
      })}

      {truncated && (
        <div className="pt-4 border-t border-[var(--border-subtle)] text-xs text-muted">
          Preview truncated for responsiveness. Download the file to view the full document.
        </div>
      )}
    </div>
  );
}

function TableDocumentViewer({ sheets }: { sheets: PreviewTableSheet[] }) {
  const [activeSheetIdx, setActiveSheetIdx] = useState(0);

  useEffect(() => {
    setActiveSheetIdx(0);
  }, [sheets]);

  const activeSheet = sheets[activeSheetIdx] || sheets[0];
  if (!activeSheet) {
    return <div className="p-8 text-center text-xs text-muted">No tabular data found.</div>;
  }

  return (
    <div className="flex flex-col flex-1 min-h-0">
      <div className="shrink-0 px-4 py-2 border-b border-[var(--border-subtle)] bg-alabaster/50 dark:bg-[#171716] flex flex-wrap items-center justify-between gap-2">
        {sheets.length > 1 ? (
          <div className="flex items-center gap-1 overflow-x-auto">
            {sheets.map((s, idx) => (
              <button
                key={`${s.name}-${idx}`}
                type="button"
                onClick={() => setActiveSheetIdx(idx)}
                className={`px-2.5 py-1 rounded-md text-xs font-medium transition cursor-pointer shrink-0 ${
                  idx === activeSheetIdx
                    ? "bg-obsidian text-alabaster"
                    : "text-secondary hover:text-ink hover:bg-[var(--surface-hover)]"
                }`}
              >
                {s.name}
              </button>
            ))}
          </div>
        ) : (
          <span className="text-xs font-medium text-secondary truncate">{activeSheet.name}</span>
        )}

        <span className="text-[11px] font-mono text-muted tabular-nums">
          {activeSheet.columns.length} cols &middot;{" "}
          {activeSheet.truncated
            ? `Showing ${activeSheet.rows.length} of ${activeSheet.total_rows} rows`
            : `${activeSheet.rows.length} rows`}
        </span>
      </div>

      <div className="flex-1 min-h-0 overflow-auto overscroll-contain">
        {activeSheet.columns.length === 0 ? (
          <div className="p-8 text-center text-xs text-muted">This sheet is empty.</div>
        ) : (
          <table className="min-w-full border-collapse text-left text-[12.5px]">
            <thead className="sticky top-0 z-10 bg-stone dark:bg-[#222220] border-b border-[var(--border-subtle)]">
              <tr>
                <th className="px-3 py-2 font-mono text-[11px] font-medium text-muted border-r border-[var(--border-subtle)] w-12 text-right select-none">
                  #
                </th>
                {activeSheet.columns.map((col, idx) => (
                  <th
                    key={idx}
                    className="px-3 py-2 font-medium text-ink border-r border-[var(--border-subtle)] last:border-r-0 whitespace-nowrap"
                  >
                    {col}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {activeSheet.rows.map((row, rIdx) => (
                <tr
                  key={rIdx}
                  className="border-b border-[var(--border-subtle)] hover:bg-stone/35 dark:hover:bg-white/[0.03]"
                >
                  <td className="px-3 py-1.5 font-mono text-[11px] text-muted border-r border-[var(--border-subtle)] text-right tabular-nums select-none">
                    {rIdx + 1}
                  </td>
                  {row.map((val, cIdx) => (
                    <td
                      key={cIdx}
                      className="px-3 py-1.5 text-ink/90 border-r border-[var(--border-subtle)] last:border-r-0 whitespace-nowrap max-w-[360px] truncate"
                      title={val}
                    >
                      {val}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}

function decodeBase64ToBytes(b64: string): Uint8Array {
  const binary = window.atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

export function DocumentPreviewModal({
  document: doc,
  onClose,
  isGuest = false,
  guestSessionId,
}: DocumentPreviewModalProps) {
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [preview, setPreview] = useState<DocumentPreviewResponse | null>(null);
  const [pdfBytes, setPdfBytes] = useState<Uint8Array | null>(null);
  const [downloading, setDownloading] = useState(false);
  const [downloadError, setDownloadError] = useState<string | null>(null);
  const lastDocRef = useRef<ManagedDocument | null>(doc);
  if (doc) lastDocRef.current = doc;
  const { shouldRender, isClosing } = useAnimatedPresence(Boolean(doc), 160);

  useEffect(() => {
    if (doc || shouldRender) return;
    setPreview(null);
    setPdfBytes(null);
    setError(null);
    setDownloadError(null);
  }, [doc, shouldRender]);

  // Lock background scroll, manage focus restore, and bind Escape to close
  useEffect(() => {
    if (!doc) return;

    previousFocusRef.current = window.document.activeElement as HTMLElement | null;
    const prevOverflow = window.document.body.style.overflow;
    window.document.body.style.overflow = "hidden";

    const focusTimer = window.setTimeout(() => {
      dialogRef.current?.focus();
    }, 0);

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);

    return () => {
      window.clearTimeout(focusTimer);
      window.removeEventListener("keydown", handleKeyDown);
      window.document.body.style.overflow = prevOverflow;
      previousFocusRef.current?.focus?.();
    };
  }, [doc, onClose]);

  // Fetch actual document content or structured preview when active document changes
  useEffect(() => {
    if (!doc) {
      return;
    }

    const controller = new AbortController();

    setLoading(true);
    setError(null);
    setDownloadError(null);
    setPreview(null);
    setPdfBytes(null);

    const load = async () => {
      try {
        const data = await fetchDocumentPreview(doc.id, {
          isGuest,
          guestSessionId,
          signal: controller.signal,
        });
        if (controller.signal.aborted) return;
        setPreview(data);
        if (data.kind === "pdf") {
          if (data.pdf_base64) {
            setPdfBytes(decodeBase64ToBytes(data.pdf_base64));
          } else {
            const pdfBlob = await fetchDocumentBinary(doc.id, {
              isGuest,
              guestSessionId,
              signal: controller.signal,
            });
            if (controller.signal.aborted) return;
            const buf = await pdfBlob.arrayBuffer();
            if (!buf.byteLength) {
              throw new Error("PDF stream payload is empty.");
            }
            setPdfBytes(new Uint8Array(buf));
          }
        }
      } catch (err: unknown) {
        if (controller.signal.aborted) return;
        const name = (err as { name?: string })?.name;
        if (name === "AbortError") return;
        setError(err instanceof Error ? err.message : "Failed to load document preview.");
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      }
    };

    void load();
    return () => controller.abort();
  }, [doc, isGuest, guestSessionId]);

  const handleDownload = async () => {
    if (!doc || downloading) return;
    setDownloading(true);
    setDownloadError(null);
    try {
      if (pdfBytes) {
        const blob = new Blob([new Uint8Array(pdfBytes)], { type: "application/pdf" });
        const objectUrl = URL.createObjectURL(blob);
        try {
          const a = window.document.createElement("a");
          a.href = objectUrl;
          a.download = doc.filename || "document.pdf";
          window.document.body.appendChild(a);
          a.click();
          window.document.body.removeChild(a);
        } finally {
          window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
        }
      } else {
        await downloadDocumentFile(doc.id, doc.filename, { isGuest, guestSessionId });
      }
    } catch (err) {
      setDownloadError(err instanceof Error ? err.message : "Download failed.");
    } finally {
      setDownloading(false);
    }
  };

  if (!shouldRender) return null;
  const activeDoc = doc ?? lastDocRef.current;
  if (!activeDoc) return null;

  const meta = getFormatMeta(activeDoc.filename, activeDoc.fileType);
  const FormatIcon = meta.Icon;
  const formattedSize = formatFileSize(preview?.file_size_bytes ?? activeDoc.fileSizeBytes);

  return (
    <div
      role="presentation"
      onClick={onClose}
      className={`fixed inset-0 z-50 bg-black/65 flex items-center justify-center sm:p-4 md:p-6 ${
        isClosing ? "ragvion-backdrop-exit" : "ragvion-backdrop-enter"
      }`}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-label={`Document preview: ${activeDoc.filename}`}
        tabIndex={-1}
        onClick={(e) => e.stopPropagation()}
        className={`w-full h-full sm:h-[88vh] sm:max-h-[840px] sm:max-w-[940px] bg-paper dark:bg-[#191918] border-0 sm:border sm:border-[var(--border-subtle)] rounded-none sm:rounded-2xl shadow-[0_24px_64px_rgba(0,0,0,0.45)] flex flex-col overflow-hidden outline-none ${
          isClosing ? "ragvion-modal-exit" : "ragvion-modal-enter"
        }`}
      >
        {/* Header */}
        <header className="shrink-0 px-4 sm:px-5 py-3.5 border-b border-[var(--border-subtle)] bg-paper dark:bg-[#1D1D1B] flex items-center justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <div className="w-9 h-9 rounded-lg border border-[var(--border-subtle)] bg-alabaster dark:bg-[#242422] flex items-center justify-center shrink-0">
              <FormatIcon className="w-4 h-4 text-ink" />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2 min-w-0">
                <h2
                  className="text-[14px] font-semibold text-ink truncate m-0"
                  title={activeDoc.filename}
                >
                  {activeDoc.filename}
                </h2>
                <span
                  className={`text-[10px] font-mono font-semibold uppercase tracking-wider px-1.5 py-0.5 rounded border shrink-0 leading-none ${meta.badgeClass}`}
                >
                  {meta.label}
                </span>
              </div>
              <div className="text-[11.5px] text-muted mt-0.5 flex items-center gap-1.5 font-mono">
                {formattedSize && <span>{formattedSize}</span>}
                {formattedSize && <span>&middot;</span>}
                <span>
                  {activeDoc.source === "google_drive"
                    ? "Google Drive"
                    : activeDoc.source === "github"
                    ? "GitHub"
                    : activeDoc.source === "web"
                    ? "Web page"
                    : "Uploaded file"}
                </span>
                {activeDoc.sourceUrl &&
                  (activeDoc.sourceUrl.startsWith("https://") ||
                    activeDoc.sourceUrl.startsWith("http://")) && (
                    <a
                      href={activeDoc.sourceUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="ml-2 underline underline-offset-2 hover:text-ink truncate max-w-[260px] inline-block align-bottom"
                      title={activeDoc.sourceUrl}
                    >
                      Source URL
                    </a>
                  )}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={handleDownload}
              disabled={downloading}
              title={`Download ${activeDoc.filename}`}
              className="ragvion-btn h-8 px-2.5 sm:px-3 rounded-lg border border-[var(--border-subtle)] bg-alabaster/70 dark:bg-white/[0.04] hover:bg-[var(--surface-hover)] text-xs font-medium text-ink inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
            >
              {downloading ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Download className="w-3.5 h-3.5" />
              )}
              <span className="hidden sm:inline">Download</span>
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="Close document preview"
              title="Close (Esc)"
              className="ragvion-btn w-8 h-8 rounded-lg hover:bg-[var(--surface-hover)] flex items-center justify-center text-muted hover:text-ink cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </header>

        {downloadError && (
          <div className="shrink-0 px-4 py-2 bg-red-500/10 border-b border-red-500/20 text-xs text-red-400 flex items-center gap-2">
            <AlertCircle className="w-3.5 h-3.5 shrink-0" />
            <span>{downloadError}</span>
          </div>
        )}

        {/* Main Preview Body */}
        <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
          {loading ? (
            <div className="flex-1 flex flex-col items-center justify-center gap-2.5 text-xs text-muted p-6">
              <Loader2 className="w-5 h-5 animate-spin text-ink" />
              <span>Loading document preview...</span>
            </div>
          ) : error ? (
            <div className="flex-1 flex flex-col items-center justify-center p-6 text-center">
              <div className="max-w-md w-full p-5 rounded-xl border border-[var(--border-subtle)] bg-alabaster/50 dark:bg-[#222220] space-y-3">
                <div className="flex items-center justify-center gap-2 text-sm font-medium text-ink">
                  <AlertCircle className="w-4 h-4 text-red-400 shrink-0" />
                  <span>Unable to preview document</span>
                </div>
                <p className="text-xs text-secondary leading-relaxed m-0">{error}</p>
                <button
                  type="button"
                  onClick={handleDownload}
                  disabled={downloading}
                  className="h-8 px-3 rounded-lg border border-[var(--border-subtle)] bg-paper hover:bg-[var(--surface-hover)] text-xs font-medium text-ink inline-flex items-center gap-1.5 transition cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Try downloading file</span>
                </button>
              </div>
            </div>
          ) : pdfBytes ? (
            <PdfDocumentViewer pdfBytes={pdfBytes} />
          ) : preview?.kind === "docx" ? (
            <div className="flex-1 min-h-0 overflow-y-auto overscroll-contain">
              <DocxDocumentViewer blocks={preview.blocks || []} truncated={preview.truncated} />
            </div>
          ) : preview?.kind === "markdown" ? (
            <div className="flex-1 min-h-0 overflow-y-auto overscroll-contain">
              <div className="max-w-[760px] mx-auto px-5 sm:px-8 py-6 sm:py-8">
                <MarkdownRenderer content={preview.content || ""} />
                {preview.truncated && (
                  <div className="mt-6 pt-4 border-t border-[var(--border-subtle)] text-xs text-muted">
                    Preview truncated. Download the file to read the complete Markdown document.
                  </div>
                )}
              </div>
            </div>
          ) : preview?.kind === "text" ? (
            <div className="flex-1 min-h-0 overflow-y-auto overscroll-contain">
              <div className="max-w-[780px] mx-auto px-5 sm:px-8 py-6 sm:py-8">
                <pre className="whitespace-pre-wrap break-words font-mono text-[13px] leading-[1.7] text-ink/90 m-0">
                  {preview.content || ""}
                </pre>
                {preview.truncated && (
                  <div className="mt-6 pt-4 border-t border-[var(--border-subtle)] text-xs text-muted">
                    Preview truncated. Download the file to read the complete text file.
                  </div>
                )}
              </div>
            </div>
          ) : preview?.kind === "table" ? (
            <TableDocumentViewer sheets={preview.sheets || []} />
          ) : preview?.kind === "unsupported" ? (
            <div className="flex-1 flex flex-col items-center justify-center p-6 text-center">
              <div className="max-w-md w-full p-5 rounded-xl border border-[var(--border-subtle)] bg-alabaster/50 dark:bg-[#222220] space-y-3">
                <div className="text-sm font-medium text-ink">Preview unavailable for this file type</div>
                <p className="text-xs text-secondary leading-relaxed m-0">
                  {preview.message || "Download the original file to view its contents."}
                </p>
                <button
                  type="button"
                  onClick={handleDownload}
                  disabled={downloading}
                  className="h-8 px-3 rounded-lg bg-obsidian text-alabaster text-xs font-medium inline-flex items-center gap-1.5 transition cursor-pointer hover:opacity-90"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Download {activeDoc.filename}</span>
                </button>
              </div>
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
