"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  ChevronDown,
  ChevronRight,
  FileText,
  Loader2,
  Pause,
  Play,
  Plus,
  Pencil,
  Shield,
  Trash2,
  Upload,
  XCircle,
} from "@/components/icons";
import {
  normalizeEvaluationCounters,
  normalizeLifecycleStatus,
  normalizeStrategyProgress,
} from "@/lib/evaluationSync";
import {
  TraceFilterOption,
  buildSanitizedTraceMetadataView,
  computeTraceFilterCounts,
  evaluateTraceCompliance,
  extractModeTelemetry,
  filterTraces,
  formatModeDisplayLabel,
  summarizeTraceComplianceMetrics,
} from "@/lib/traceCompliance";
import {
  BenchmarkRunResponse,
  EvaluationDataset,
  EvaluationHistoryStats,
  EvaluationRunSummary,
  EvaluationSample,
  ObservabilityStats,
  TraceRecord,
  TraceSpan,
} from "@/lib/types";

export interface SessionQueryEvaluation {
  id: string;
  query: string;
  strategy: string;
  mode: string;
  groundingScore: number | null;
  isGrounded: boolean | null;
  risk: string;
  citationsCount: number;
  latencyMs: number;
}

interface TelemetryViewProps {
  isGuest?: boolean;
  stats: ObservabilityStats | null;
  traces: TraceRecord[];
  datasets: EvaluationDataset[];
  goldenSamples?: EvaluationSample[];
  runs: EvaluationRunSummary[];
  evaluationHistoryStats?: EvaluationHistoryStats | null;
  sessionEvaluations?: SessionQueryEvaluation[];
  benchmarkReport: BenchmarkRunResponse | null;
  benchmarkProgress?: BenchmarkRunResponse | null;
  pausingBenchmark?: boolean;
  cancellingBenchmark?: boolean;
  onRunBenchmark: (datasetId?: string) => Promise<void>;
  onPauseBenchmark?: () => Promise<void> | void;
  onCancelBenchmark?: () => Promise<void> | void;
  onResumeBenchmark?: (runId: string) => Promise<void>;
  onCreateDataset: (payload: {
    name: string;
    items: { id?: string; question: string; ground_truth: string; domain: string }[];
  }) => Promise<void>;
  onDeleteDataset: (id: string) => Promise<void>;
  onUpdateDataset: (id: string, payload: {
    name: string;
    description?: string;
    items: { id?: string; question: string; ground_truth: string; domain: string }[];
  }) => Promise<void>;
  onDuplicateDataset: (id: string) => Promise<void>;
  benchmarkLoading: boolean;
}

interface ParsedStage {
  title: string;
  description: string;
  status: "completed" | "warning" | "failed" | "running" | "skipped" | "cancelled";
  metaPairs: { key: string; value: string }[];
}

const STAGE_LABEL_MAP: Record<string, string> = {
  "mode:ephemeral_guest": "Guest Session Mode",
  "1.request_received": "Request Received",
  "input_guard": "Input Guardrail",
  "route": "Query Router",
  "query": "Query Transform",
  "query_intelligence": "Query Intelligence",
  "2.query_embedded": "Query Embedding",
  "3.vector_search_completed": "Vector Search",
  "4.retrieved_chunks": "Context Retrieval",
  "5.reranking_completed": "Cross-Encoder Reranking",
  "6.context_assembled": "Context Assembly",
  "7.llm_generation_started": "LLM Stream Started",
  "8.llm_generation_completed": "LLM Synthesis",
  "9.grounding_validated": "Grounding Verification",
  "10.response_delivered": "Response Delivered",
  "retrieval_error": "Retrieval Error",
  "retrieval_empty": "Empty Retrieval",
  "relevance_gate": "Relevance Gate",
  "guardrail_refusal": "Guardrail Refusal",
  "generation": "Response Generation",
};

/**
 * Separate raw backend trace step strings (e.g. "6.context_assembled:chunks=1:chars=431")
 * into structured stage titles, concise descriptions, status, and key/value metadata.
 */
function parseTraceSpan(span: TraceSpan): ParsedStage {
  const raw = (span.name || "").trim();
  const lower = raw.toLowerCase();

  let status: ParsedStage["status"] = "completed";
  if (span.status === "running") {
    status = "running";
  } else if (span.status === "cancelled") {
    status = "cancelled";
  } else if (span.status === "skipped") {
    status = "skipped";
  } else if (span.status === "failed" || span.level === "ERROR" || /error|failed|blocked|refusal/.test(lower)) {
    status = "failed";
  } else if (span.level === "WARNING" || /warning|unsupported|bypassed|empty/.test(lower)) {
    status = "warning";
  }

  // Strip trailing inline latency token (already aligned in duration column)
  const withoutTiming = raw.replace(/:[\d.]+ms$/i, "");
  const parts = withoutTiming.split(":").filter(Boolean);
  const headKey = parts[0] || raw;

  let title = STAGE_LABEL_MAP[withoutTiming] || STAGE_LABEL_MAP[headKey];
  if (!title) {
    title = headKey
      .replace(/^\d+\./, "")
      .replace(/[_-]+/g, " ")
      .replace(/\b\w/g, (ch) => ch.toUpperCase());
  }

  const tailParts = STAGE_LABEL_MAP[withoutTiming] ? [] : parts.slice(1);
  const metaPairs: { key: string; value: string }[] = [];
  const descTokens: string[] = [];

  for (const part of tailParts) {
    const eqIdx = part.indexOf("=");
    if (eqIdx > 0) {
      const k = part.slice(0, eqIdx).trim();
      const v = part.slice(eqIdx + 1).trim();
      metaPairs.push({ key: k, value: v });
      descTokens.push(`${k}: ${v}`);
    } else {
      descTokens.push(part.replace(/_/g, " "));
    }
  }

  return {
    title,
    description: descTokens.join(" · "),
    status,
    metaPairs,
  };
}

function formatDurationMs(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return "—";
  if (ms < 1) return "< 1 ms";
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  return `${ms.toFixed(1)} ms`;
}

function parseCsvRows(source: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let cell = "";
  let quoted = false;
  for (let index = 0; index < source.length; index += 1) {
    const char = source[index];
    if (char === '"' && quoted && source[index + 1] === '"') {
      cell += '"';
      index += 1;
    } else if (char === '"') {
      quoted = !quoted;
    } else if (char === "," && !quoted) {
      row.push(cell.trim());
      cell = "";
    } else if ((char === "\n" || char === "\r") && !quoted) {
      if (char === "\r" && source[index + 1] === "\n") index += 1;
      row.push(cell.trim());
      if (row.some(Boolean)) rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += char;
    }
  }
  row.push(cell.trim());
  if (row.some(Boolean)) rows.push(row);
  return rows;
}

async function readDatasetFile(file: File): Promise<{
  name: string;
  description?: string;
  items: { id?: string; question: string; ground_truth: string; domain: string }[];
}> {
  const text = await file.text();
  let name = file.name.replace(/\.(csv|json)$/i, "").slice(0, 160);
  let description: string | undefined;
  let items: any[] = [];
  if (/\.json$/i.test(file.name)) {
    const parsed = JSON.parse(text);
    if (Array.isArray(parsed)) items = parsed;
    else {
      name = typeof parsed.name === "string" ? parsed.name : name;
      description = typeof parsed.description === "string" ? parsed.description : undefined;
      items = parsed.items;
    }
  } else {
    const rows = parseCsvRows(text);
    if (rows.length < 2) throw new Error("CSV needs a header and at least one sample.");
    const headers = rows[0].map((value) => value.toLowerCase().replace(/[\s-]+/g, "_").trim());
    const questionIndex = headers.indexOf("question");
    const answerIndex = headers.findIndex((header) => ["ground_truth", "reference_answer", "answer"].includes(header));
    const domainIndex = headers.indexOf("domain");
    if (questionIndex < 0 || answerIndex < 0) throw new Error("CSV evaluation files need question and ground_truth (or reference_answer) columns. PDFs are source documents; upload them in Documents.");
    items = rows.slice(1).map((values) => ({
      question: values[questionIndex],
      ground_truth: values[answerIndex],
      domain: domainIndex >= 0 ? values[domainIndex] : "custom",
    }));
  }
  if (!Array.isArray(items) || items.length === 0) throw new Error("Dataset file contains no evaluation samples.");
  const normalized = items.map((item) => ({
    id: typeof item.id === "string" ? item.id : undefined,
    question: String(item.question || "").trim(),
    ground_truth: String(item.ground_truth || item.reference_answer || item.answer || "").trim(),
    domain: String(item.domain || "custom").trim() || "custom",
  }));
  if (normalized.some((item) => item.question.length < 3 || !item.ground_truth)) {
    throw new Error("Each sample needs a question of at least 3 characters and a reference answer.");
  }
  return { name: name.trim() || "Imported evaluation dataset", description, items: normalized };
}

export function TelemetryView({
  isGuest = false,
  stats,
  traces,
  datasets,
  goldenSamples = [],
  runs,
  evaluationHistoryStats = null,
  sessionEvaluations = [],
  benchmarkReport,
  benchmarkProgress,
  pausingBenchmark = false,
  cancellingBenchmark = false,
  onRunBenchmark,
  onPauseBenchmark,
  onCancelBenchmark,
  onResumeBenchmark,
  onCreateDataset,
  onDeleteDataset,
  onUpdateDataset,
  onDuplicateDataset,
  benchmarkLoading,
}: TelemetryViewProps) {
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>("");
  const [selectedRunId, setSelectedRunId] = useState<string>("");
  const [clockNow, setClockNow] = useState(() => Date.now());

  useEffect(() => {
    const isPausedRun = benchmarkProgress?.status === "paused";
    if (!benchmarkLoading && !isPausedRun) return;
    const timer = window.setInterval(() => setClockNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [benchmarkLoading, benchmarkProgress?.status]);
  const [selectedTraceId, setSelectedTraceId] = useState<string>("");
  const [traceFilter, setTraceFilter] = useState<TraceFilterOption>("all");
  const [showTraceDetails, setShowTraceDetails] = useState(false);
  const [expandedSpanId, setExpandedSpanId] = useState<string | null>(null);
  const [expandedQueryId, setExpandedQueryId] = useState<string | null>(null);
  const [showBuilder, setShowBuilder] = useState(false);
  const [dsName, setDsName] = useState("");
  const [dsQuestion, setDsQuestion] = useState("");
  const [dsGroundTruth, setDsGroundTruth] = useState("");
  const [dsDomain, setDsDomain] = useState("custom");
  const [expandedDatasetId, setExpandedDatasetId] = useState<string | null>(null);
  const [editingSample, setEditingSample] = useState<{
    datasetId: string;
    sampleId: string;
    question: string;
    ground_truth: string;
    domain: string;
  } | null>(null);
  const [addingSampleDatasetId, setAddingSampleDatasetId] = useState<string | null>(null);
  const [newSampleQuestion, setNewSampleQuestion] = useState("");
  const [newSampleAnswer, setNewSampleAnswer] = useState("");
  const [newSampleDomain, setNewSampleDomain] = useState("custom");
  const [datasetUploadError, setDatasetUploadError] = useState<string | null>(null);
  const uploadDatasetInputRef = useRef<HTMLInputElement>(null);

  const traceFilterCounts = computeTraceFilterCounts(traces);
  const traceComplianceSummary = summarizeTraceComplianceMetrics(traces);
  const filteredTraces = filterTraces(traces, traceFilter);
  const activeTrace =
    filteredTraces.find((t) => t.trace_id === selectedTraceId) ||
    filteredTraces[filteredTraces.length - 1] ||
    null;
  const activeTelemetry = extractModeTelemetry(activeTrace);
  const activeCompliance = activeTrace ? evaluateTraceCompliance(activeTrace) : null;
  const maxTraceSpanDuration = activeTrace?.spans.reduce(
    (maxDuration, span) => Math.max(maxDuration, span.duration_ms),
    0,
  ) || 1;

  const latestRun = selectedRunId
    ? runs.find((run) => run.id === selectedRunId) || runs[0]
    : runs.find((run) => run.status === "completed" && run.strategy_summaries.length > 0) || runs[0];
  const useCurrentReport = !selectedRunId && !!benchmarkReport;
  const displayedRun = useCurrentReport ? benchmarkReport : null;
  const displayedStatus = displayedRun?.status || latestRun?.status || "";
  const isDisplayedPartial = Boolean(
    (useCurrentReport ? benchmarkReport?.is_partial : latestRun?.is_partial) ||
    ["running", "pausing", "paused", "resuming", "cancelling", "cancellation_requested", "cancelled", "partially_completed"].includes(displayedStatus)
  );
  const recommendedStrategy =
    (useCurrentReport ? benchmarkReport?.recommended_strategy : latestRun?.recommended_strategy) || "";
  const activeSummaryList =
    (useCurrentReport
      ? benchmarkReport?.strategy_summaries?.length
        ? benchmarkReport.strategy_summaries
        : benchmarkProgress?.strategy_summaries
      : latestRun?.strategy_summaries) || [];
  const topStrategySummary =
    activeSummaryList.find((s) => s.strategy_name === recommendedStrategy) ||
    activeSummaryList[0];
  const topScoreDisplay = topStrategySummary?.overall_rag_score?.toFixed(3) || "—";
  const topStrategyDisplay = recommendedStrategy || "Not yet evaluated";
  const displayedRunId = useCurrentReport ? (benchmarkReport?.benchmark_id || benchmarkProgress?.benchmark_id) : latestRun?.id;
  const newestRun = runs[0];
  const recoveryRun = newestRun && ["paused", "partially_completed", "failed"].includes(newestRun.status)
    ? { id: newestRun.id, status: newestRun.status, error: newestRun.error_details, progress: newestRun.progress }
    : !newestRun && benchmarkReport && ["paused", "partially_completed", "failed"].includes(benchmarkReport.status || "")
      ? { id: benchmarkReport.benchmark_id, status: benchmarkReport.status || "failed", error: benchmarkReport.error_details, progress: benchmarkReport.progress }
      : null;

  // Derive live trace KPIs when persisted DB stats are unavailable (e.g. Guest Mode session traces)
  const effectiveTotalTraces =
    stats && stats.total_traces > 0 ? stats.total_traces : traces.length;
  const effectiveMeanLatency =
    stats && stats.total_traces > 0
      ? stats.mean_duration_ms
      : traces.length > 0
      ? traces.reduce((acc, t) => acc + t.total_duration_ms, 0) / traces.length
      : 0;
  const evaluationRunCount = isGuest
    ? benchmarkReport ? 1 : 0
    : evaluationHistoryStats?.total_runs ?? runs.length;
  const completedRunCount = isGuest
    ? benchmarkReport?.status === "completed" ? 1 : 0
    : evaluationHistoryStats?.completed_runs ?? runs.filter((run) => run.status === "completed").length;
  const failedRunCount = isGuest
    ? benchmarkReport?.status === "failed" ? 1 : 0
    : evaluationHistoryStats?.failed_runs ?? runs.filter((run) => run.status === "failed" || run.status === "partially_completed").length;
  const finishedRunCount = completedRunCount + failedRunCount;
  const evaluationSuccessRate = finishedRunCount > 0
    ? `${((completedRunCount / finishedRunCount) * 100).toFixed(0)}%`
    : null;

  const handleCreateDataset = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!dsName.trim() || !dsQuestion.trim() || !dsGroundTruth.trim()) return;
    await onCreateDataset({
      name: dsName.trim(),
      items: [
        {
          question: dsQuestion.trim(),
          ground_truth: dsGroundTruth.trim(),
          domain: dsDomain.trim() || "custom",
        },
      ],
    });
    setDsName("");
    setDsQuestion("");
    setDsGroundTruth("");
    setShowBuilder(false);
  };

  const saveSampleEdit = async () => {
    if (!editingSample) return;
    const dataset = datasets.find((item) => item.id === editingSample.datasetId);
    if (!dataset) return;
    await onUpdateDataset(dataset.id, {
      name: dataset.name,
      description: dataset.description || undefined,
      items: dataset.items.map((item) => item.id === editingSample.sampleId
        ? { ...editingSample, id: item.id }
        : { ...item }),
    });
    setEditingSample(null);
  };

  const deleteDatasetSample = async (dataset: EvaluationDataset, sampleId: string) => {
    if (dataset.items.length <= 1) return;
    await onUpdateDataset(dataset.id, {
      name: dataset.name,
      description: dataset.description || undefined,
      items: dataset.items.filter((item) => item.id !== sampleId).map((item) => ({ ...item })),
    });
    setEditingSample(null);
  };

  const addDatasetSample = async (dataset: EvaluationDataset) => {
    if (newSampleQuestion.trim().length < 3 || !newSampleAnswer.trim()) return;
    await onUpdateDataset(dataset.id, {
      name: dataset.name,
      description: dataset.description || undefined,
      items: [
        ...dataset.items.map((item) => ({ ...item })),
        { question: newSampleQuestion.trim(), ground_truth: newSampleAnswer.trim(), domain: newSampleDomain.trim() || "custom" },
      ],
    });
    setNewSampleQuestion("");
    setNewSampleAnswer("");
    setNewSampleDomain("custom");
    setAddingSampleDatasetId(null);
  };

  const uploadDatasetFile = async (file?: File) => {
    if (!file) return;
    setDatasetUploadError(null);
    try {
      if (!/\.(csv|json)$/i.test(file.name)) {
        throw new Error("Only CSV or JSON evaluation cases can be imported here. Upload PDF source documents in Documents.");
      }
      const payload = await readDatasetFile(file);
      await onCreateDataset(payload);
    } catch (error) {
      setDatasetUploadError(error instanceof Error ? error.message : "Could not import dataset file.");
    } finally {
      if (uploadDatasetInputRef.current) uploadDatasetInputRef.current.value = "";
    }
  };

  const surfaceClass =
    "bg-paper dark:bg-[#161614] border border-black/[0.08] dark:border-white/[0.08] rounded-xl";
  const subHeaderClass =
    "px-4 py-3 border-b border-black/[0.06] dark:border-white/[0.07] flex flex-wrap items-center justify-between gap-3";

  return (
    <div className="max-w-6xl w-full mx-auto px-4 sm:px-6 lg:px-10 py-6 lg:py-8 space-y-6 font-sans">
      {/* Page Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-1">
        <div className="min-w-0">
          <h1 className="font-display text-2xl sm:text-[28px] font-normal tracking-[-0.02em] text-ink m-0 leading-tight">
            Evaluation &amp; Observability
          </h1>
          <p className="text-[13px] text-muted mt-1 m-0 leading-snug">
            {isGuest
              ? "RAGAS tests questions against the public demo sources and measures the generated answers against reference answers."
              : "Run question-and-reference test cases against documents indexed in the active workspace. PDFs are source documents; CSV/JSON imports are evaluation cases."}
          </p>
        </div>

        <div className="grid w-full grid-cols-2 gap-2 md:flex md:w-auto md:items-center md:shrink-0">
          <select
            aria-label="Evaluation dataset"
            value={selectedDatasetId}
            onChange={(e) => setSelectedDatasetId(e.target.value)}
            disabled={isGuest}
            className="col-span-2 h-9 w-full px-3 rounded-lg bg-paper dark:bg-[#161614] border border-black/[0.12] dark:border-white/[0.12] text-xs font-medium text-ink disabled:opacity-70 outline-none md:w-auto"
          >
            <option value="">Built-in Golden Dataset</option>
            {!isGuest &&
              datasets.map((ds) => (
                <option key={ds.id} value={ds.id}>
                  {ds.name} ({ds.items.length})
                </option>
              ))}
          </select>

          {!isGuest && (
            <>
              <input
                ref={uploadDatasetInputRef}
                type="file"
                accept=".csv,.json,text/csv,application/json"
                className="hidden"
                onChange={(event) => void uploadDatasetFile(event.target.files?.[0])}
              />
              <button
                type="button"
                onClick={() => {
                  setDatasetUploadError(null);
                  uploadDatasetInputRef.current?.click();
                }}
                className="ragvion-btn h-9 w-full px-2 rounded-lg border border-black/[0.12] dark:border-white/[0.12] bg-paper dark:bg-[#161614] hover:bg-stone dark:hover:bg-white/[0.05] text-[11px] md:text-xs font-medium text-ink inline-flex items-center justify-center gap-1.5 cursor-pointer md:w-auto md:px-3"
              >
                <Upload className="w-3.5 h-3.5" />
                <span className="md:hidden">Import cases</span>
                <span className="hidden md:inline">Import CSV / JSON Cases</span>
              </button>
            <button
              type="button"
              onClick={() => setShowBuilder((p) => !p)}
              className="ragvion-btn h-9 w-full px-2 rounded-lg border border-black/[0.12] dark:border-white/[0.12] bg-paper dark:bg-[#161614] hover:bg-stone dark:hover:bg-white/[0.05] text-[11px] md:text-xs font-medium text-ink inline-flex items-center justify-center gap-1.5 cursor-pointer md:w-auto md:px-3.5"
            >
              <Plus className="w-3.5 h-3.5" />
              <span>New Dataset</span>
            </button>
            </>
          )}

          <button
            type="button"
            onClick={() => {
              setDatasetUploadError(null);
              void onRunBenchmark(isGuest ? undefined : selectedDatasetId || undefined);
            }}
            disabled={benchmarkLoading}
            className="ragvion-btn col-span-2 h-9 w-full px-4 rounded-lg bg-obsidian hover:opacity-90 text-alabaster text-xs font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50 md:w-auto"
          >
            {benchmarkLoading ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Play className="w-3.5 h-3.5" />
            )}
            <span>Run RAGAS Benchmark</span>
          </button>
        </div>
      </div>

      {(() => {
        const progressSnapshot = benchmarkProgress || (benchmarkLoading ? benchmarkReport : null);
        if (!progressSnapshot) return null;

        const prog = progressSnapshot.progress || {};
        const runStatus = normalizeLifecycleStatus(progressSnapshot.status || (benchmarkLoading ? "running" : "completed"));
        const isPausing = pausingBenchmark || runStatus === "pausing";
        const isPaused = runStatus === "paused";
        const isResuming = runStatus === "resuming";
        const isCancelling =
          cancellingBenchmark ||
          runStatus === "cancelling" ||
          runStatus === "cancellation_requested";
        const isCancelled = runStatus === "cancelled";
        const isCompleted = runStatus === "completed";
        const isFailed = runStatus === "failed";
        const isPartialDone = runStatus === "partially_completed";
        const isActive =
          !isPaused &&
          !isCancelled &&
          !isCompleted &&
          !isFailed &&
          !isPartialDone &&
          (benchmarkLoading ||
            ["created", "queued", "running", "pausing", "resuming", "cancelling", "cancellation_requested"].includes(runStatus));

        const {
          totalCases,
          completedCases,
          runningCases,
          pendingCases,
          failedCases,
          cancelledCases,
          skippedCases,
          progressPercentage: progressPct,
        } = normalizeEvaluationCounters(progressSnapshot);
        const progressPctLabel = `${progressPct.toFixed(1).replace(/\.0$/, "")}%`;

        const formatClock = (seconds: number) => {
          const totalSec = Math.max(0, Math.floor(seconds));
          const hrs = Math.floor(totalSec / 3600);
          const mins = Math.floor((totalSec % 3600) / 60);
          const secs = totalSec % 60;
          if (hrs > 0) return `${hrs}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
          return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
        };

        const startedRef = progressSnapshot.started_at || progressSnapshot.timestamp;
        const backendActiveSec = Math.max(
          0,
          Number(prog.active_execution_seconds ?? progressSnapshot.active_execution_seconds ?? prog.elapsed_seconds ?? 0)
        );
        const accActiveSec =
          typeof progressSnapshot.accumulated_active_ms === "number"
            ? Math.max(0, progressSnapshot.accumulated_active_ms / 1000)
            : null;
        const activeSeconds =
          isActive && progressSnapshot.active_started_at
            ? Math.max(
                backendActiveSec,
                (accActiveSec ?? 0) + Math.max(0, (clockNow - new Date(progressSnapshot.active_started_at).getTime()) / 1000)
              )
            : isActive && startedRef && runStatus !== "queued" && runStatus !== "created" && typeof prog.active_execution_seconds !== "number"
            ? Math.max(backendActiveSec, (clockNow - new Date(startedRef).getTime()) / 1000)
            : backendActiveSec;

        const activeTimeFormatted = formatClock(activeSeconds);

        const etaSeconds =
          typeof prog.estimated_remaining_seconds === "number" && prog.estimated_remaining_seconds >= 0
            ? prog.estimated_remaining_seconds
            : isActive &&
              completedCases >= 2 &&
              activeSeconds > 0.5 &&
              pendingCases + runningCases > 0 &&
              !prog.is_stalled &&
              prog.eta_status !== "stalled" &&
              prog.eta_status !== "insufficient_data"
            ? Math.round((activeSeconds / completedCases) * (pendingCases + runningCases))
            : null;
        const etaFormatted =
          isCancelled || isCompleted || isFailed || isPartialDone
            ? null
            : isPaused
            ? "Paused"
            : prog.is_stalled || prog.eta_status === "stalled"
            ? "Unavailable (stalled)"
            : etaSeconds !== null
            ? formatClock(etaSeconds)
            : "Unavailable";

        const isInitializingWait =
          (runStatus === "queued" || isResuming) && runningCases === 0;
        const initAnchorMs = isInitializingWait
          ? Date.parse(progressSnapshot.resumed_at || progressSnapshot.last_updated || progressSnapshot.timestamp)
          : NaN;
        const initializingWaitSeconds =
          isInitializingWait && Number.isFinite(initAnchorMs)
            ? Math.max(0, (clockNow - initAnchorMs) / 1000)
            : 0;
        const isWorkerClaimDelayed = isInitializingWait && initializingWaitSeconds >= 25;

        const statusHeading = isCancelling
          ? "Cancelling evaluation..."
          : isCancelled
          ? "Evaluation cancelled"
          : isPausing
          ? "Pausing evaluation..."
          : isPaused
          ? "Evaluation paused"
          : isResuming
          ? "Resuming evaluation..."
          : isCompleted
          ? "Evaluation completed successfully"
          : isFailed
          ? "Evaluation failed"
          : isPartialDone
          ? "Evaluation partially completed"
          : runStatus === "queued"
          ? "Evaluation queued"
          : "Evaluation progress";

        const strategyLabels: Record<string, string> = {
          dense: "Dense",
          bm25: "BM25",
          hybrid: "Hybrid",
          hybrid_rerank: "Hybrid + Rerank",
        };
        const strategyEntries = Object.entries(prog.strategy_progress || {});

        return (
          <section className={`${surfaceClass} ragvion-section-reveal px-4 py-3.5 space-y-3`} aria-live="polite" data-eval-status={runStatus}>
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-2">
                  {isActive && <Loader2 className="w-3.5 h-3.5 animate-spin text-ink/80 shrink-0" />}
                  {isPaused && <Pause className="w-3.5 h-3.5 text-amber-400 shrink-0" />}
                  {isCompleted && <Check className="w-3.5 h-3.5 text-emerald-500 shrink-0" />}
                  {isCancelled && <XCircle className="w-3.5 h-3.5 text-amber-400 shrink-0" />}
                  {isFailed && <AlertTriangle className="w-3.5 h-3.5 text-red-400 shrink-0" />}
                  <span className="text-xs font-semibold text-ink uppercase tracking-[0.04em]">
                    {statusHeading}
                  </span>
                  {isPaused && (
                    <span className="px-2 py-0.5 rounded bg-amber-500/15 text-amber-400 text-[10px] font-mono font-semibold uppercase tracking-[0.06em]">
                      PAUSED
                    </span>
                  )}
                  <span className="text-xs font-mono font-semibold tabular-nums text-ink">
                    {progressPctLabel}
                  </span>
                  {prog.current_strategy && isActive && !isCancelling && !isPausing && (
                    <span className="px-2 py-0.5 rounded bg-black/[0.05] dark:bg-white/[0.08] text-[10.5px] font-mono text-secondary">
                      Strategy: {strategyLabels[prog.current_strategy] || prog.current_strategy}
                    </span>
                  )}
                </div>

                <div className="text-[11.5px] text-secondary mt-1.5 font-mono tabular-nums">
                  {completedCases} / {totalCases} cases completed
                  {` · ${runningCases} Running · ${pendingCases} Pending · ${failedCases} Failed`}
                  {cancelledCases > 0 || isCancelled ? ` · ${cancelledCases} Cancelled` : ""}
                  {skippedCases > 0 ? ` · ${skippedCases} Skipped` : ""}
                </div>

                <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-muted mt-1 font-mono tabular-nums">
                  <span>Active: {activeTimeFormatted}{isPaused ? " (frozen)" : ""}</span>
                  {etaFormatted !== null && <span>Estimated remaining: {etaFormatted}</span>}
                </div>
              </div>

              <div className="flex items-center gap-2 shrink-0">
                {isActive && onPauseBenchmark && (
                  <button
                    type="button"
                    onClick={() => void onPauseBenchmark()}
                    disabled={isPausing || isCancelling}
                    className="h-7 px-3 rounded-lg border border-black/[0.14] dark:border-white/[0.16] text-[11px] font-medium text-ink no-underline [text-decoration:none] hover:bg-black/[0.04] dark:hover:bg-white/[0.07] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ink/30 active:scale-[0.99] disabled:opacity-50 disabled:cursor-not-allowed inline-flex items-center gap-1.5 transition cursor-pointer"
                  >
                    {isPausing ? <Loader2 className="w-3 h-3 animate-spin" /> : <Pause className="w-3 h-3" />}
                    <span className="no-underline">{isPausing ? "Pausing..." : "Pause"}</span>
                  </button>
                )}
                {isPaused && onResumeBenchmark && progressSnapshot.benchmark_id && (
                  <button
                    type="button"
                    onClick={() => void onResumeBenchmark(progressSnapshot.benchmark_id)}
                    disabled={benchmarkLoading || isResuming || isCancelling || isPausing}
                    className="h-7 px-3 rounded-lg bg-obsidian hover:opacity-90 text-alabaster text-[11px] font-medium no-underline [text-decoration:none] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ink/30 active:scale-[0.99] disabled:opacity-50 disabled:cursor-not-allowed inline-flex items-center gap-1.5 transition cursor-pointer"
                  >
                    <Play className="w-3 h-3" />
                    <span className="no-underline">Resume</span>
                  </button>
                )}
                {(isActive || isPaused) && onCancelBenchmark && (
                  <button
                    type="button"
                    onClick={() => void onCancelBenchmark()}
                    disabled={isCancelling || isPausing}
                    className="h-7 px-3 rounded-lg border border-black/[0.14] dark:border-white/[0.16] text-[11px] font-medium text-ink no-underline [text-decoration:none] hover:bg-black/[0.04] dark:hover:bg-white/[0.07] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ink/30 active:scale-[0.99] disabled:opacity-50 disabled:cursor-not-allowed inline-flex items-center gap-1.5 transition cursor-pointer"
                  >
                    {isCancelling && <Loader2 className="w-3 h-3 animate-spin" />}
                    <span className="no-underline">{isCancelling ? "Cancelling..." : "Cancel"}</span>
                  </button>
                )}
                {(isFailed || isPartialDone) && onResumeBenchmark && progressSnapshot.benchmark_id && (
                  <button
                    type="button"
                    onClick={() => void onResumeBenchmark(progressSnapshot.benchmark_id)}
                    disabled={benchmarkLoading || isResuming}
                    className="h-7 px-3 rounded-lg border border-black/[0.14] dark:border-white/[0.16] text-[11px] font-medium text-ink no-underline [text-decoration:none] hover:bg-black/[0.04] dark:hover:bg-white/[0.07] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ink/30 active:scale-[0.99] disabled:opacity-50 disabled:cursor-not-allowed transition cursor-pointer"
                  >
                    {isFailed ? "Retry Evaluation" : "Resume Remaining"}
                  </button>
                )}
              </div>
            </div>

            <div className="h-2 rounded-full bg-black/[0.08] dark:bg-white/[0.1] overflow-hidden">
              <div
                className={`h-full rounded-full transition-[width] duration-300 ease-[var(--motion-ease-out)] ${
                  isPaused || isCancelled
                    ? "bg-amber-400"
                    : isFailed
                    ? "bg-red-500"
                    : isCompleted
                    ? "bg-emerald-500"
                    : "bg-ink"
                }`}
                style={{ width: `${progressPct}%` }}
              />
            </div>

            {strategyEntries.length > 0 && (
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2 pt-0.5">
                {strategyEntries.map(([strategy, sp]) => {
                  const normSp = normalizeStrategyProgress(strategy, sp);
                  const st = normSp.status;
                  const doneCount = normSp.completed;
                  const pct = normSp.progressPercentage;
                  const stLabel =
                    st === "running"
                      ? "Running"
                      : st === "pausing"
                      ? "Pausing"
                      : st === "paused"
                      ? "Paused"
                      : st === "resuming"
                      ? "Resuming"
                      : st === "cancelling"
                      ? "Cancelling"
                      : st === "completed"
                      ? "Completed"
                      : st === "failed"
                      ? "Failed"
                      : st === "cancelled"
                      ? "Cancelled"
                      : "Queued";
                  return (
                    <div
                      key={strategy}
                      className="ragvion-card-interactive rounded-lg border border-black/[0.06] dark:border-white/[0.07] bg-black/[0.015] dark:bg-white/[0.02] px-2.5 py-2"
                    >
                      <div className="flex items-center justify-between gap-2 text-[11px]">
                        <span className="font-medium text-ink truncate">
                          {strategyLabels[strategy] || strategy}
                        </span>
                        <span className="font-mono text-[10px] text-muted shrink-0">
                          {doneCount}/{normSp.total} · {stLabel}
                        </span>
                      </div>
                      <div className="mt-1 flex items-center justify-between gap-2 text-[10px] font-mono text-muted tabular-nums">
                        <span>{pct.toFixed(1).replace(/\.0$/, "")}%</span>
                        <span className="truncate">
                          {normSp.running} run · {normSp.failed} fail
                          {normSp.cancelled > 0 ? ` · ${normSp.cancelled} canc` : ""}
                          {normSp.skipped > 0 ? ` · ${normSp.skipped} skip` : ""}
                        </span>
                      </div>
                      <div className="mt-1.5 h-1 rounded-full bg-black/[0.08] dark:bg-white/[0.1] overflow-hidden">
                        <div
                          className={`h-full rounded-full transition-[width] duration-300 ${
                            st === "paused" || st === "cancelled"
                              ? "bg-amber-400"
                              : st === "failed"
                              ? "bg-red-500"
                              : st === "completed"
                              ? "bg-emerald-500"
                              : "bg-ink"
                          }`}
                          style={{ width: `${Math.min(100, pct)}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            {isWorkerClaimDelayed && (
              <p className="text-[11px] text-amber-600 dark:text-amber-300 m-0">
                Waiting for evaluation worker to claim pending cases ({Math.floor(initializingWaitSeconds)}s). Ensure the background evaluation worker is active, or pause/cancel cleanly.
              </p>
            )}
            {isPaused && (
              <p className="text-[11px] text-muted m-0">
                Evaluation paused at checkpoint — {completedCases} completed cases saved. Resume continues from remaining pending cases; active execution timer is frozen.
              </p>
            )}
            {isCancelled && (
              <p className="text-[11px] text-muted m-0">
                Incomplete evaluation — {completedCases} completed results preserved cleanly; unfinished cases marked cancelled.
              </p>
            )}
            {isFailed && progressSnapshot.error_details && (
              <p className="text-[11px] text-red-500 dark:text-red-400 m-0">
                {progressSnapshot.error_details}
              </p>
            )}
          </section>
        );
      })()}

      {(benchmarkProgress?.progress?.performance || latestRun?.progress?.performance) && (() => {
        const performance = benchmarkProgress?.progress?.performance || latestRun?.progress?.performance;
        if (!performance) return null;
        return (
          <div className={`${surfaceClass} px-4 py-3 text-[11px] text-muted`}>
            Case latency · average {Math.round(performance.average_case_latency_ms || 0)} ms
            {` · median ${Math.round(performance.median_case_latency_ms || 0)} ms`}
            {` · p95 ${Math.round(performance.p95_case_latency_ms || 0)} ms`}
            {` · worker execution ${Math.round((performance.execution_duration_ms || 0) / 1000)} s`}
          </div>
        );
      })()}

      {recoveryRun && !benchmarkLoading && benchmarkProgress?.benchmark_id !== recoveryRun.id && (
        <div role="status" className="ragvion-banner-enter px-3.5 py-2.5 rounded-lg border border-amber-500/25 bg-amber-500/[0.04] text-xs text-amber-700 dark:text-amber-300 flex items-center justify-between gap-3">
          <span>{recoveryRun.error || `Benchmark ${recoveryRun.status.replaceAll("_", " ")}. Completed cases and failures are saved.`}</span>
          {onResumeBenchmark && recoveryRun.id && (
            <button type="button" onClick={() => void onResumeBenchmark(recoveryRun.id)} disabled={benchmarkLoading} className="shrink-0 underline underline-offset-2 disabled:opacity-50">{recoveryRun.status === "paused" ? "Resume benchmark" : "Resume failed cases"}</button>
          )}
        </div>
      )}

      {datasetUploadError && (
        <div role="alert" className="ragvion-banner-enter px-3 py-2 rounded-lg border border-red-500/25 bg-red-500/[0.04] text-xs text-red-600 dark:text-red-400 flex items-start justify-between gap-3">
          <span>{datasetUploadError}</span>
          <button
            type="button"
            onClick={() => setDatasetUploadError(null)}
            className="shrink-0 underline underline-offset-2 hover:text-red-500"
            aria-label="Dismiss import error"
          >
            Dismiss
          </button>
        </div>
      )}

      {!isGuest && (
        <p className="text-[11.5px] text-muted -mt-2 mb-0 leading-relaxed">
          To evaluate a PDF, upload and index it in <strong className="font-medium text-ink">Documents</strong> in the active workspace. Then run a test set with a question and its verified reference answer; Ragvion retrieves passages from the indexed files automatically.
        </p>
      )}

      {isGuest && (
        <div className="px-3.5 py-2.5 rounded-lg bg-black/[0.025] dark:bg-white/[0.03] border border-black/[0.06] dark:border-white/[0.07] text-[12px] text-muted leading-snug">
          Public sandbox session — live RAGAS benchmarks and current-session traces are active. Sign in from the header to save custom datasets and retain historical traces.
        </div>
      )}

      {/* Custom Dataset Creation Drawer */}
      {showBuilder && !isGuest && (
        <form onSubmit={handleCreateDataset} className={`${surfaceClass} ragvion-section-reveal p-5 space-y-3`}>
          <div>
            <div className="text-sm font-semibold text-ink">Create Evaluation Test Set</div>
            <p className="text-[11.5px] text-muted mt-1 mb-0">Add a test question and the verified answer RAGAS will compare against. Source PDFs are managed in Documents.</p>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <input
              type="text"
              required
              placeholder="Dataset name (e.g. Policy QA v1)"
              value={dsName}
              onChange={(e) => setDsName(e.target.value)}
              className="h-9 px-3 rounded-lg bg-alabaster border border-black/[0.1] dark:border-white/[0.1] text-xs text-ink outline-none"
            />
            <input
              type="text"
              placeholder="Domain tag"
              value={dsDomain}
              onChange={(e) => setDsDomain(e.target.value)}
              className="h-9 px-3 rounded-lg bg-alabaster border border-black/[0.1] dark:border-white/[0.1] text-xs text-ink outline-none"
            />
          </div>
          <input
            type="text"
            required
            placeholder="Evaluation question..."
            value={dsQuestion}
            onChange={(e) => setDsQuestion(e.target.value)}
            className="w-full h-9 px-3 rounded-lg bg-alabaster border border-black/[0.1] dark:border-white/[0.1] text-xs text-ink outline-none"
          />
          <textarea
            required
            rows={2}
            placeholder="Ground truth reference answer..."
            value={dsGroundTruth}
            onChange={(e) => setDsGroundTruth(e.target.value)}
            className="w-full p-3 rounded-lg bg-alabaster border border-black/[0.1] dark:border-white/[0.1] text-xs text-ink outline-none"
          />
          <div className="flex justify-end gap-2">
            <button
              type="button"
              onClick={() => setShowBuilder(false)}
              className="h-8 px-3 rounded-lg text-xs text-muted hover:text-ink cursor-pointer"
            >
              Cancel
            </button>
            <button
              type="submit"
              className="h-8 px-3.5 rounded-lg bg-obsidian text-alabaster text-xs font-medium cursor-pointer"
            >
              Save Dataset
            </button>
          </div>
        </form>
      )}

      {/* 4 Compact KPI Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <div className={`${surfaceClass} ragvion-card-interactive p-4 flex flex-col justify-between min-w-0`}>
          <div className="text-[11.5px] font-medium text-muted">RAGAS Overall Score</div>
          <div className="text-2xl font-semibold tracking-[-0.02em] tabular-nums text-ink mt-1.5">
            {topScoreDisplay}
          </div>
          <div className="text-[11px] font-mono text-muted mt-1 truncate">
            {topStrategySummary ? `Highest observed · ${topStrategyDisplay}` : "No completed evaluation"}
          </div>
        </div>

        <div className={`${surfaceClass} ragvion-card-interactive p-4 flex flex-col justify-between min-w-0`}>
          <div className="text-[11.5px] font-medium text-muted">Average Pipeline Latency</div>
          <div className="text-2xl font-semibold tracking-[-0.02em] tabular-nums text-ink mt-1.5">
            {effectiveTotalTraces > 0 ? `${effectiveMeanLatency.toFixed(0)} ms` : "—"}
          </div>
          <div className="text-[11px] font-mono text-muted mt-1 tabular-nums">
            Total traces: {effectiveTotalTraces}
          </div>
        </div>

        <div className={`${surfaceClass} ragvion-card-interactive p-4 flex flex-col justify-between min-w-0`}>
          <div className="text-[11.5px] font-medium text-muted">Evaluation Runs</div>
          <div className="text-2xl font-semibold tracking-[-0.02em] tabular-nums text-ink mt-1.5">
            {evaluationRunCount}
          </div>
          <div className="text-[11px] font-mono text-muted mt-1 truncate">
            {isGuest ? "Current public example run · not saved" : "Persisted runs across datasets"}
          </div>
        </div>

        <div className={`${surfaceClass} ragvion-card-interactive p-4 flex flex-col justify-between min-w-0`}>
          <div className="text-[11.5px] font-medium text-muted">Evaluation Success Rate</div>
          <div className="text-2xl font-semibold tracking-[-0.02em] tabular-nums text-ink mt-1.5">
            {evaluationSuccessRate || "—"}
          </div>
          <div className="text-[11px] font-mono text-muted mt-1 truncate">
            {finishedRunCount > 0
              ? `${completedRunCount} completed · ${failedRunCount} failed`
              : "No completed or failed runs"}
          </div>
        </div>
      </div>

      {/* RAGAS Strategy Evaluation Matrix */}
      <section className={`${surfaceClass} overflow-hidden`}>
          <div className={subHeaderClass}>
            <div className="flex items-center gap-2 min-w-0">
              <h2 className="text-[13.5px] font-semibold text-ink m-0">
                RAGAS Strategy Evaluation Matrix
              </h2>
              {isDisplayedPartial && activeSummaryList.length > 0 && (
                <span className="text-[10px] font-medium px-2 py-0.5 rounded bg-amber-500/10 text-amber-400 border border-amber-500/20">
                  Partial results (incomplete run)
                </span>
              )}
              {displayedRunId && <span title={displayedRunId} className="hidden sm:inline max-w-[200px] truncate text-[11px] font-mono text-muted">{displayedRunId}</span>}
            </div>
            {runs.length > 0 && (
              <select aria-label="Choose evaluation run" value={selectedRunId} onChange={(event) => setSelectedRunId(event.target.value)} className="h-7 max-w-[190px] min-w-0 px-2 rounded-md bg-alabaster border border-black/[0.1] dark:border-white/[0.1] text-[11px] text-ink">
                <option value="">{benchmarkReport ? "Current run" : "Latest completed run"}</option>
                {runs.map((run) => <option key={run.id} value={run.id}>{run.id} · {run.status}</option>)}
              </select>
            )}
            {benchmarkLoading && (
              <span className="inline-flex items-center gap-1.5 text-[11.5px] font-mono text-muted">
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                Evaluating strategies...
              </span>
            )}
          </div>

          {benchmarkLoading && !activeSummaryList.length ? (
            <div className="px-4 py-7 text-center text-xs text-muted">
              Evaluating Dense, BM25, Hybrid, and Hybrid+Rerank against RAGAS Faithfulness, Relevance, Precision, and Recall.
            </div>
          ) : activeSummaryList.length === 0 ? (
            <div className="px-4 py-6 text-xs text-muted">
              {latestRun?.status === "failed"
                ? <>The selected evaluation failed. {latestRun.error_details || "Run it again after correcting the underlying issue."}</>
                : latestRun?.status === "running"
                ? "This persisted benchmark is still running. Results will appear after it completes."
                : "No completed evaluation data is available yet. Run a benchmark to populate this comparison."}
            </div>
          ) : (
            <>
            <div className="hidden overflow-x-auto sm:block">
              <table className="w-full text-left text-xs border-collapse min-w-[640px]">
                <thead>
                  <tr className="bg-black/[0.02] dark:bg-white/[0.025] border-b border-black/[0.06] dark:border-white/[0.07] text-[11px] uppercase tracking-[0.04em] text-muted">
                    <th className="py-2.5 px-4 font-medium">Strategy</th>
                    <th className="py-2.5 px-3 font-medium text-right">Faithfulness</th>
                    <th className="py-2.5 px-3 font-medium text-right">Relevance</th>
                    <th className="py-2.5 px-3 font-medium text-right">Precision</th>
                    <th className="py-2.5 px-3 font-medium text-right">Recall</th>
                    <th className="py-2.5 px-3 font-medium text-right">RAG Score</th>
                    <th className="py-2.5 px-4 font-medium text-right">Latency</th>
                  </tr>
                </thead>
                <tbody>
                  {activeSummaryList.map((row) => {
                    const isTop = row.strategy_name === recommendedStrategy;
                    return (
                      <tr
                        key={row.strategy_name}
                        className="border-b border-black/[0.05] dark:border-white/[0.06] last:border-b-0 hover:bg-black/[0.015] dark:hover:bg-white/[0.02] transition-colors font-mono"
                      >
                        <td className="py-2.5 px-4 text-ink">
                          <div className="flex items-center gap-2 min-w-0">
                            <span className="font-semibold break-words">{row.strategy_name}</span>
                            {isTop && (
                              <span className="text-[10px] font-sans font-medium px-1.5 py-0.5 rounded bg-black/[0.06] dark:bg-white/[0.09] text-ink/85">
                                Highest observed
                              </span>
                            )}
                          </div>
                        </td>
                        <td className="py-2.5 px-3 text-right tabular-nums text-ink/90">
                          {row.mean_faithfulness.toFixed(3)}
                        </td>
                        <td className="py-2.5 px-3 text-right tabular-nums text-ink/90">
                          {row.mean_answer_relevance.toFixed(3)}
                        </td>
                        <td className="py-2.5 px-3 text-right tabular-nums text-ink/90">
                          {row.mean_context_precision.toFixed(3)}
                        </td>
                        <td className="py-2.5 px-3 text-right tabular-nums text-ink/90">
                          {row.mean_context_recall.toFixed(3)}
                        </td>
                        <td className="py-2.5 px-3 text-right tabular-nums font-semibold text-ink">
                          {row.overall_rag_score.toFixed(3)}
                        </td>
                        <td className="py-2.5 px-4 text-right tabular-nums text-muted">
                          {row.mean_latency_ms.toFixed(1)} ms
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <div className="space-y-2 p-3 sm:hidden">
              {activeSummaryList.map((row) => {
                const isTop = row.strategy_name === recommendedStrategy;
                const metrics = [
                  ["Faithfulness", row.mean_faithfulness],
                  ["Relevance", row.mean_answer_relevance],
                  ["Precision", row.mean_context_precision],
                  ["Recall", row.mean_context_recall],
                ] as const;
                return (
                  <article key={row.strategy_name} className="rounded-lg border border-black/[0.06] dark:border-white/[0.07] px-3 py-2.5">
                    <div className="flex items-center justify-between gap-3 min-w-0">
                      <div className="flex items-center gap-2 min-w-0">
                        <span className="truncate text-xs font-semibold text-ink">{row.strategy_name}</span>
                        {isTop && <span className="shrink-0 rounded bg-black/[0.06] dark:bg-white/[0.09] px-1.5 py-0.5 text-[9px] text-ink/85">Top</span>}
                      </div>
                      <span className="shrink-0 text-right font-mono text-sm font-semibold tabular-nums text-ink">{row.overall_rag_score.toFixed(3)}</span>
                    </div>
                    <div className="mt-2 grid grid-cols-2 gap-x-4 gap-y-1.5 text-[10px]">
                      {metrics.map(([label, value]) => (
                        <div key={label} className="flex justify-between gap-2 text-muted">
                          <span>{label}</span><span className="font-mono tabular-nums text-ink/90">{value.toFixed(3)}</span>
                        </div>
                      ))}
                      <div className="col-span-2 flex justify-between gap-2 border-t border-black/[0.05] dark:border-white/[0.06] pt-1.5 text-muted">
                        <span>Latency</span><span className="font-mono tabular-nums text-ink/90">{row.mean_latency_ms.toFixed(0)} ms</span>
                      </div>
                    </div>
                  </article>
                );
              })}
            </div>
            </>
          )}
        </section>

      {/* Live Session Query Evaluations */}
      <section className={`${surfaceClass} min-w-0 overflow-hidden`}>
          <div className={subHeaderClass}>
            <h2 className="text-[14px] font-semibold text-ink m-0">
              Live Session Query Signals
            </h2>
            <span className="text-[11.5px] font-mono text-muted tabular-nums shrink-0">
              {sessionEvaluations.length} {sessionEvaluations.length === 1 ? "query" : "queries"}
            </span>
          </div>
          <p className="px-4 py-2.5 border-b border-black/[0.04] dark:border-white/[0.05] bg-black/[0.01] dark:bg-white/[0.015] text-[12px] leading-relaxed text-muted m-0">
            Runtime grounding and citation checks are shown here. RAGAS evaluation runs are listed separately.
          </p>
          {sessionEvaluations.length === 0 ? (
            <div className="p-4 text-[12px] text-muted">
              No query signals are available in this session yet. Send a query to see its runtime checks.
            </div>
          ) : (
            <>
            <div className="hidden overflow-x-auto lg:block">
            <table className="w-full text-left text-xs border-collapse min-w-[660px]">
              <thead>
                <tr className="bg-black/[0.02] dark:bg-white/[0.025] border-b border-black/[0.06] dark:border-white/[0.07] text-[10.5px] font-mono uppercase tracking-[0.04em] text-muted">
                  <th className="py-2.5 px-4 font-medium w-[38%]">Query</th>
                  <th className="py-2.5 px-3 font-medium">Strategy</th>
                  <th className="py-2.5 px-3 font-medium text-right">Grounding</th>
                  <th className="py-2.5 px-3 font-medium">Risk</th>
                  <th className="py-2.5 px-3 font-medium text-right">Citations</th>
                  <th className="py-2.5 px-3 font-medium text-right">Latency</th>
                  <th className="py-2.5 px-4 font-medium text-right">RAGAS Status</th>
                </tr>
              </thead>
              <tbody>
                {sessionEvaluations.map((ev) => (
                  <React.Fragment key={ev.id}>
                  <tr className="border-b border-black/[0.05] dark:border-white/[0.06] align-top hover:bg-black/[0.015] dark:hover:bg-white/[0.02]">
                    <td className="py-3 px-4 font-sans text-[12.5px] text-ink leading-snug break-words [overflow-wrap:anywhere]">
                      <button
                        type="button"
                        aria-expanded={expandedQueryId === ev.id}
                        onClick={() => setExpandedQueryId((id) => id === ev.id ? null : ev.id)}
                        className="w-full flex items-start gap-2 text-left hover:underline cursor-pointer rounded focus-visible:outline focus-visible:outline-2 focus-visible:outline-ink/40"
                      >
                        <span className="mt-0.5 shrink-0 text-muted">
                          {expandedQueryId === ev.id ? (
                            <ChevronDown className="w-3.5 h-3.5" />
                          ) : (
                            <ChevronRight className="w-3.5 h-3.5" />
                          )}
                        </span>
                        <span className="min-w-0 flex-1 font-medium">{ev.query}</span>
                      </button>
                    </td>
                    <td className="py-3 px-3 font-mono text-[11.5px] text-ink/90 whitespace-nowrap">
                      {ev.strategy}
                    </td>
                    <td className="py-3 px-3 font-mono text-[12px] text-right tabular-nums font-semibold text-ink">
                      {ev.groundingScore !== null ? ev.groundingScore.toFixed(2) : "—"}
                    </td>
                    <td className="py-3 px-3 font-mono text-[11.5px] capitalize text-muted whitespace-nowrap">
                      {ev.risk}
                    </td>
                    <td className="py-3 px-3 font-mono text-[12px] text-right tabular-nums text-ink/90">
                      {ev.citationsCount}
                    </td>
                    <td className="py-3 px-3 font-mono text-[11.5px] text-right tabular-nums text-muted whitespace-nowrap">
                      {formatDurationMs(ev.latencyMs)}
                    </td>
                    <td className="py-3 px-4 font-mono text-[11px] text-right text-muted whitespace-nowrap">
                      Not evaluated
                    </td>
                  </tr>
                  {expandedQueryId === ev.id && (
                    <tr className="border-b border-black/[0.05] dark:border-white/[0.06]">
                      <td colSpan={7} className="px-4 py-3 bg-black/[0.015] dark:bg-white/[0.02] text-[11.5px] font-mono text-muted">
                        Runtime mode: <span className="text-ink">{ev.mode}</span>
                        <span className="mx-3 opacity-50">·</span>
                        Grounding check: <span className="text-ink">{ev.isGrounded === null ? "not recorded" : ev.isGrounded ? "supported" : "unsupported"}</span>
                        <span className="mx-3 opacity-50">·</span>
                        This query has not been included in a persisted RAGAS run.
                      </td>
                    </tr>
                  )}
                  </React.Fragment>
                ))}
              </tbody>
            </table>
            </div>
            <div className="p-4 space-y-3 lg:hidden">
              {sessionEvaluations.map((ev) => {
                const isExpanded = expandedQueryId === ev.id;
                return (
                  <article
                    key={ev.id}
                    className="w-full rounded-xl border border-black/[0.08] dark:border-white/[0.08] bg-black/[0.015] dark:bg-white/[0.02] p-4 space-y-3"
                  >
                    <button
                      type="button"
                      aria-expanded={isExpanded}
                      onClick={() => setExpandedQueryId((id) => id === ev.id ? null : ev.id)}
                      className="w-full flex items-start gap-2 text-left cursor-pointer rounded-md focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ink/40"
                    >
                      <span className="mt-0.5 shrink-0 text-muted">
                        {isExpanded ? (
                          <ChevronDown className="w-4 h-4" />
                        ) : (
                          <ChevronRight className="w-4 h-4" />
                        )}
                      </span>
                      <span className="min-w-0 flex-1 text-[13.5px] font-medium leading-[1.45] text-ink break-words [overflow-wrap:anywhere]">
                        {ev.query}
                      </span>
                    </button>

                    <div className="flex items-center justify-between gap-3">
                      <span className="inline-flex items-center px-2 py-0.5 rounded-md bg-black/[0.045] dark:bg-white/[0.06] font-mono text-[11px] font-medium text-ink/90 truncate max-w-[65%]">
                        {ev.strategy}
                      </span>
                      <span className="shrink-0 font-mono text-[12px] tabular-nums text-muted">
                        {formatDurationMs(ev.latencyMs)}
                      </span>
                    </div>

                    <div className="border-t border-black/[0.06] dark:border-white/[0.07] pt-3 grid grid-cols-3 gap-3">
                      <div className="min-w-0">
                        <div className="text-[11px] font-medium text-muted">Grounding</div>
                        <div className="mt-1 font-mono text-[13.5px] font-semibold tabular-nums text-ink">
                          {ev.groundingScore !== null ? ev.groundingScore.toFixed(2) : "—"}
                        </div>
                      </div>
                      <div className="min-w-0">
                        <div className="text-[11px] font-medium text-muted">Risk</div>
                        <div className="mt-1 truncate font-mono text-[13.5px] font-semibold capitalize text-ink">
                          {ev.risk}
                        </div>
                      </div>
                      <div className="min-w-0">
                        <div className="text-[11px] font-medium text-muted">Citations</div>
                        <div className="mt-1 font-mono text-[13.5px] font-semibold tabular-nums text-ink">
                          {ev.citationsCount}
                        </div>
                      </div>
                    </div>

                    <div className="border-t border-black/[0.05] dark:border-white/[0.06] pt-2.5 flex items-center justify-between gap-2 text-[11.5px]">
                      <span className="text-muted">RAGAS evaluation</span>
                      <span className="font-mono text-ink/80">Not run (runtime only)</span>
                    </div>

                    {isExpanded && (
                      <div className="border-t border-black/[0.05] dark:border-white/[0.06] pt-2.5 space-y-1.5 text-[11.5px] leading-relaxed text-muted">
                        <div className="flex items-center justify-between gap-2">
                          <span>Runtime mode</span>
                          <span className="font-mono text-ink">{ev.mode}</span>
                        </div>
                        <div className="flex items-center justify-between gap-2">
                          <span>Grounding check</span>
                          <span className="font-mono text-ink">
                            {ev.isGrounded === null ? "not recorded" : ev.isGrounded ? "supported" : "unsupported"}
                          </span>
                        </div>
                      </div>
                    )}
                  </article>
                );
              })}
            </div>
            </>
          )}
        </section>

      {/* Session / Persisted Trace Waterfall & Mode Routing Verification */}
      <div className="min-w-0">
        <section className={`${surfaceClass} min-w-0 overflow-hidden`}>
          <div className="px-4 py-3 border-b border-black/[0.06] dark:border-white/[0.07] flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
            <div className="flex flex-wrap items-center gap-2.5 min-w-0">
              <h2 className="text-[14px] font-semibold text-ink m-0 shrink-0">
                {isGuest ? "Session Trace Waterfall" : "Persisted Trace Waterfall"}
              </h2>
              {activeTrace && (
                <span className="text-[12px] font-mono text-muted tabular-nums shrink-0">
                  {formatDurationMs(activeTrace.total_duration_ms)}
                </span>
              )}
              {traceComplianceSummary.total > 0 && (
                <span
                  className={`inline-flex items-center gap-1.5 text-[11px] font-mono px-2.5 py-0.5 rounded-full border shrink-0 tabular-nums ${
                    traceComplianceSummary.criticalCount > 0
                      ? "bg-red-500/10 text-red-500 border-red-500/25"
                      : traceComplianceSummary.warningCount > 0
                        ? "bg-amber-500/10 text-amber-500 border-amber-500/25"
                        : "bg-emerald-500/10 text-emerald-500 border-emerald-500/25"
                  }`}
                >
                  <Shield className="w-3 h-3 shrink-0" />
                  {traceComplianceSummary.criticalCount > 0
                    ? `${traceComplianceSummary.criticalCount} critical violation${traceComplianceSummary.criticalCount === 1 ? "" : "s"}`
                    : traceComplianceSummary.warningCount > 0
                      ? `${traceComplianceSummary.warningCount} warning${traceComplianceSummary.warningCount === 1 ? "" : "s"}`
                      : `${traceComplianceSummary.passedCount}/${traceComplianceSummary.total} compliant`}
                </span>
              )}
            </div>
            {filteredTraces.length > 0 && (
              <select
                aria-label="Select execution trace"
                value={activeTrace?.trace_id || ""}
                onChange={(e) => {
                  setSelectedTraceId(e.target.value);
                  setExpandedSpanId(null);
                }}
                className="h-8 w-full lg:w-[270px] xl:w-[300px] lg:shrink-0 px-2.5 rounded-lg bg-alabaster border border-black/[0.1] dark:border-white/[0.1] font-mono text-[11.5px] text-ink truncate outline-none focus-visible:ring-1 focus-visible:ring-ink/30"
              >
                {filteredTraces.map((t) => {
                  const tele = extractModeTelemetry(t);
                  const comp = evaluateTraceCompliance(t);
                  const modeTag = tele ? formatModeDisplayLabel(tele.selected_mode) : "Trace";
                  const statusTag =
                    comp.status === "critical"
                      ? "CRITICAL"
                      : comp.status === "warning"
                        ? "WARN"
                        : "PASS";
                  return (
                    <option key={t.trace_id} value={t.trace_id}>
                      [{modeTag} · {statusTag}] {t.trace_id.slice(0, 12)} ({t.total_duration_ms.toFixed(0)} ms)
                    </option>
                  );
                })}
              </select>
            )}
          </div>

          {traces.length > 0 && (
            <div
              role="tablist"
              aria-label="Trace policy filters"
              className="px-4 py-2.5 border-b border-black/[0.05] dark:border-white/[0.06] flex items-center gap-1.5 overflow-x-auto flex-nowrap ragvion-scrollbar"
            >
              {(
                [
                  { id: "all", label: "All Traces" },
                  { id: "strict_document", label: "Strict Docs" },
                  { id: "hybrid_knowledge", label: "Hybrid" },
                  { id: "general_ai", label: "General AI" },
                  { id: "passed", label: "Passed" },
                  { id: "critical", label: "Violations" },
                  { id: "warning", label: "Warnings" },
                  { id: "insufficient_evidence", label: "Insufficient Evidence" },
                  { id: "fallback_executed", label: "Fallback" },
                ] as Array<{ id: TraceFilterOption; label: string }>
              ).map((item) => {
                const count = traceFilterCounts[item.id];
                const isActive = traceFilter === item.id;
                const isViolationPill = item.id === "critical" && count > 0;
                const isWarningPill = item.id === "warning" && count > 0;
                return (
                  <button
                    key={item.id}
                    type="button"
                    role="tab"
                    aria-selected={isActive}
                    onClick={() => {
                      setTraceFilter(item.id);
                      setExpandedSpanId(null);
                    }}
                    className={`h-7 px-2.5 shrink-0 whitespace-nowrap rounded-md text-[11.5px] font-mono inline-flex items-center gap-1.5 border transition-colors cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:outline-ink/40 ${
                      isActive
                        ? "bg-obsidian text-alabaster border-obsidian font-medium shadow-2xs"
                        : isViolationPill
                          ? "bg-red-500/[0.08] text-red-500 border-red-500/25 hover:bg-red-500/[0.14]"
                          : isWarningPill
                            ? "bg-amber-500/[0.08] text-amber-500 border-amber-500/25 hover:bg-amber-500/[0.14]"
                            : "bg-black/[0.025] dark:bg-white/[0.03] text-muted hover:text-ink hover:bg-black/[0.05] dark:hover:bg-white/[0.06] border-black/[0.08] dark:border-white/[0.09]"
                    }`}
                  >
                    <span>{item.label}</span>
                    <span className="tabular-nums opacity-80">{count}</span>
                  </button>
                );
              })}
            </div>
          )}

          {!activeTrace ? (
            <div className="p-4 text-[12px] text-muted">
              {traces.length === 0
                ? "No execution traces recorded yet. Submit a query in Ask to inspect LangGraph execution stages, mode routing telemetry, and compliance checks."
                : "No traces match the selected mode or compliance filter."}
            </div>
          ) : (
            <div className="min-w-0">
              <div className="px-4 py-2.5 border-b border-black/[0.05] dark:border-white/[0.06] bg-black/[0.015] dark:bg-white/[0.02] flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between font-mono text-[11.5px] text-muted">
                <div className="flex items-center gap-2 min-w-0">
                  <span className="truncate">Trace: {activeTrace.trace_id}</span>
                  {activeTelemetry && (
                    <span className="shrink-0 px-2 py-0.5 rounded-md bg-black/[0.05] dark:bg-white/[0.07] text-ink text-[10.5px]">
                      {formatModeDisplayLabel(activeTelemetry.selected_mode)}
                    </span>
                  )}
                </div>
                <div className="flex items-center justify-between sm:justify-end gap-4 shrink-0 tabular-nums">
                  <span>Token estimate: ~{activeTrace.token_usage.total_tokens}</span>
                  <span className="px-2 py-0.5 rounded bg-black/[0.04] dark:bg-white/[0.06] text-ink/90 text-[10.5px]">
                    {activeTrace.status || "completed"}
                  </span>
                </div>
              </div>

              <div className="p-4 space-y-3">
                {activeCompliance && (
                  <>
                    {/* Compliance Banner & Violation Alerts */}
                    <div
                      className={`rounded-xl p-3.5 sm:p-4 border text-xs ${
                        activeCompliance.status === "critical"
                          ? "bg-red-500/[0.07] border-red-500/30 text-ink"
                          : activeCompliance.status === "warning"
                            ? "bg-amber-500/[0.07] border-amber-500/30 text-ink"
                            : "bg-emerald-500/[0.06] border-emerald-500/25 text-ink"
                      }`}
                    >
                      <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center sm:justify-between">
                        <div className="flex items-center gap-2 min-w-0">
                          {activeCompliance.status === "critical" ? (
                            <AlertCircle className="w-4 h-4 text-red-500 shrink-0" />
                          ) : activeCompliance.status === "warning" ? (
                            <AlertTriangle className="w-4 h-4 text-amber-500 shrink-0" />
                          ) : (
                            <CheckCircle2 className="w-4 h-4 text-emerald-500 shrink-0" />
                          )}
                          <span className="text-[13px] font-semibold text-ink truncate">
                            {activeCompliance.status === "critical"
                              ? "Critical Mode Policy Violation Detected"
                              : activeCompliance.status === "warning"
                                ? "Mode Policy Warning"
                                : "Mode Policy Verified"}
                          </span>
                        </div>
                        <div className="flex flex-wrap items-center gap-2 shrink-0 font-mono text-[11px]">
                          <span className="px-2 py-0.5 rounded-md bg-black/[0.05] dark:bg-white/[0.07] text-muted">
                            Policy: <span className="text-ink">{activeCompliance.policy_id}</span>
                          </span>
                          <button
                            type="button"
                            onClick={() => setShowTraceDetails((prev) => !prev)}
                            className="h-7 px-2.5 rounded-md border border-black/[0.1] dark:border-white/[0.12] bg-paper dark:bg-[#1a1a17] text-muted hover:text-ink cursor-pointer transition-colors"
                          >
                            {showTraceDetails ? "Hide telemetry JSON" : "Inspect telemetry JSON"}
                          </button>
                        </div>
                      </div>

                      {activeCompliance.violations.length > 0 ? (
                        <ul className="mt-3 pt-2.5 border-t border-black/[0.06] dark:border-white/[0.08] space-y-1.5 list-none pl-0 text-[11.5px] font-mono">
                          {activeCompliance.violations.map((v, idx) => (
                            <li
                              key={`${v.code}-${idx}`}
                              className={`flex items-start gap-2 ${v.severity === "critical" ? "text-red-500" : "text-amber-500"}`}
                            >
                              <span className="shrink-0 px-1.5 py-0.5 rounded text-[10px] uppercase bg-black/[0.06] dark:bg-white/[0.08]">
                                {v.severity}
                              </span>
                              <span className="min-w-0 flex-1 break-words [overflow-wrap:anywhere]">
                                {v.code}: {v.message}
                              </span>
                            </li>
                          ))}
                        </ul>
                      ) : activeTelemetry ? (
                        <div className="mt-3 pt-2.5 border-t border-black/[0.06] dark:border-white/[0.07] grid grid-cols-2 md:grid-cols-4 gap-x-4 gap-y-2">
                          <div className="min-w-0">
                            <div className="text-[10px] uppercase tracking-[0.04em] text-muted">Route</div>
                            <div className="mt-0.5 font-mono text-[11.5px] text-ink truncate" title={activeTelemetry.generation_route}>
                              {activeTelemetry.generation_route}
                            </div>
                          </div>
                          <div className="min-w-0">
                            <div className="text-[10px] uppercase tracking-[0.04em] text-muted">Sufficiency</div>
                            <div className="mt-0.5 font-mono text-[11.5px] text-ink truncate">
                              {activeTelemetry.evidence_sufficiency}
                            </div>
                          </div>
                          <div className="min-w-0">
                            <div className="text-[10px] uppercase tracking-[0.04em] text-muted">Format</div>
                            <div className="mt-0.5 font-mono text-[11.5px] text-ink truncate">
                              {activeTelemetry.response_format}
                            </div>
                          </div>
                          <div className="min-w-0">
                            <div className="text-[10px] uppercase tracking-[0.04em] text-muted">Fallback</div>
                            <div className="mt-0.5 font-mono text-[11.5px] text-ink truncate">
                              {activeTelemetry.fallback_executed ? activeTelemetry.fallback_type : "none"}
                            </div>
                          </div>
                        </div>
                      ) : null}
                    </div>

                    {/* Verification Matrix Panel: Shared Grid (Desktop) + Stacked Cards (Mobile) */}
                    {activeCompliance.verification_rows.length > 0 && (
                      <div className="rounded-xl border border-black/[0.07] dark:border-white/[0.08] overflow-hidden">
                        {/* Desktop Aligned 4-Column Grid */}
                        <div className="hidden lg:block min-w-0">
                          <div className="grid grid-cols-[minmax(0,31fr)_minmax(0,28fr)_minmax(0,28fr)_minmax(0,13fr)] items-center px-4 py-2 bg-black/[0.02] dark:bg-white/[0.025] border-b border-black/[0.06] dark:border-white/[0.07] font-mono uppercase tracking-[0.04em] text-[10.5px] text-muted">
                            <div className="pr-3">Mode Invariant</div>
                            <div className="pr-3">Expected Policy</div>
                            <div className="pr-3">Actual Execution</div>
                            <div className="text-right">Status</div>
                          </div>
                          <div className="divide-y divide-black/[0.04] dark:divide-white/[0.05]">
                            {activeCompliance.verification_rows.map((row) => (
                              <div
                                key={row.key}
                                className="grid grid-cols-[minmax(0,31fr)_minmax(0,28fr)_minmax(0,28fr)_minmax(0,13fr)] items-center px-4 py-2.5 text-[11.5px] font-mono hover:bg-black/[0.015] dark:hover:bg-white/[0.02]"
                              >
                                <div className="pr-3 text-ink font-medium break-words [overflow-wrap:anywhere]">
                                  {row.aspect || row.field || row.key}
                                </div>
                                <div className="pr-3 text-muted break-words [overflow-wrap:anywhere]">
                                  {row.expected}
                                </div>
                                <div className="pr-3 text-ink/90 break-words [overflow-wrap:anywhere]">
                                  {row.actual}
                                </div>
                                <div className="flex justify-end">
                                  <span
                                    className={`inline-block px-2 py-0.5 rounded text-[10px] uppercase tracking-[0.03em] ${
                                      row.status === "critical"
                                        ? "bg-red-500/15 text-red-500"
                                        : row.status === "warning"
                                          ? "bg-amber-500/15 text-amber-500"
                                          : "bg-emerald-500/10 text-emerald-500"
                                    }`}
                                  >
                                    {row.status === "critical"
                                      ? "CRITICAL"
                                      : row.status === "warning"
                                        ? "WARN"
                                        : "PASS"}
                                  </span>
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>

                        {/* Mobile/Tablet Stacked Policy Rows (zero horizontal scrolling) */}
                        <div className="lg:hidden divide-y divide-black/[0.05] dark:divide-white/[0.06]">
                          {activeCompliance.verification_rows.map((row) => (
                            <div key={row.key} className="p-3.5 space-y-2">
                              <div className="flex items-center justify-between gap-2 min-w-0">
                                <span className="text-[12.5px] font-medium text-ink break-words [overflow-wrap:anywhere]">
                                  {row.aspect || row.field || row.key}
                                </span>
                                <span
                                  className={`shrink-0 px-2 py-0.5 rounded font-mono text-[10px] uppercase tracking-[0.03em] ${
                                    row.status === "critical"
                                      ? "bg-red-500/15 text-red-500"
                                      : row.status === "warning"
                                        ? "bg-amber-500/15 text-amber-500"
                                        : "bg-emerald-500/10 text-emerald-500"
                                  }`}
                                >
                                  {row.status === "critical"
                                    ? "CRITICAL"
                                    : row.status === "warning"
                                      ? "WARN"
                                      : "PASS"}
                                </span>
                              </div>
                              <div className="grid grid-cols-2 gap-3 font-mono text-[11.5px]">
                                <div className="min-w-0">
                                  <div className="text-[10px] uppercase text-muted">Expected</div>
                                  <div className="mt-0.5 text-ink/80 break-words [overflow-wrap:anywhere]">
                                    {row.expected}
                                  </div>
                                </div>
                                <div className="min-w-0">
                                  <div className="text-[10px] uppercase text-muted">Actual</div>
                                  <div className="mt-0.5 text-ink break-words [overflow-wrap:anywhere]">
                                    {row.actual}
                                  </div>
                                </div>
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {showTraceDetails && (
                      <pre className="p-3.5 rounded-xl bg-black/[0.03] dark:bg-white/[0.03] border border-black/[0.07] dark:border-white/[0.08] font-mono text-[11px] text-ink/90 overflow-x-auto max-h-64 overflow-y-auto ragvion-scrollbar whitespace-pre-wrap break-words">
                        {JSON.stringify(buildSanitizedTraceMetadataView(activeTrace), null, 2)}
                      </pre>
                    )}
                  </>
                )}

                {activeTrace.spans.length === 0 ? (
                  <div className="rounded-xl border border-black/[0.07] dark:border-white/[0.08] p-4 text-[12px] text-muted break-words [overflow-wrap:anywhere]">
                    Completed in {formatDurationMs(activeTrace.total_duration_ms)} ({activeTrace.name}).
                  </div>
                ) : (
                  <div className="rounded-xl border border-black/[0.07] dark:border-white/[0.08] overflow-hidden">
                    <div className="hidden sm:grid sm:grid-cols-[40px_minmax(0,1fr)_128px_76px] sm:items-center sm:gap-3 px-4 py-2 bg-black/[0.02] dark:bg-white/[0.025] border-b border-black/[0.06] dark:border-white/[0.07] font-mono uppercase tracking-[0.04em] text-[10.5px] text-muted">
                      <span aria-hidden="true" className="w-10 shrink-0" />
                      <div>Execution Stage ({activeTrace.spans.length})</div>
                      <div>Share</div>
                      <div className="text-right">Latency</div>
                    </div>
                    <div className="sm:hidden flex items-center justify-between px-4 py-2 bg-black/[0.02] dark:bg-white/[0.025] border-b border-black/[0.06] dark:border-white/[0.07] font-mono uppercase tracking-[0.04em] text-[10px] text-muted">
                      <span>Execution Stages ({activeTrace.spans.length})</span>
                      <span>Latency</span>
                    </div>
                    <div className="divide-y divide-black/[0.05] dark:divide-white/[0.06]">
                      {[...activeTrace.spans]
                        .sort((a, b) => (Date.parse(a.start_time || "") || 0) - (Date.parse(b.start_time || "") || 0))
                        .map((sp) => {
                        const parsed = parseTraceSpan(sp);
                        const total = activeTrace.total_duration_ms || 1;
                        const sharePct = Math.min(100, Math.max(0, (sp.duration_ms / total) * 100));
                        const durationRatio = Math.min(1, Math.max(0, sp.duration_ms / maxTraceSpanDuration));
                        // Compress the wide duration range so short spans remain visible
                        // beside long generation spans, while preserving their ordering.
                        const barWidth = durationRatio > 0
                          ? Math.min(100, Math.max(4, Math.pow(durationRatio, 0.4) * 100))
                          : 0;
                        const isExpanded = expandedSpanId === sp.span_id;

                        return (
                          <div key={sp.span_id} className="min-w-0">
                            <button
                              type="button"
                              aria-expanded={isExpanded}
                              onClick={() =>
                                setExpandedSpanId((prev) => (prev === sp.span_id ? null : sp.span_id))
                              }
                              className="w-full px-4 py-3 text-left hover:bg-black/[0.02] dark:hover:bg-white/[0.025] transition-colors cursor-pointer min-w-0 block focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-ink/40"
                            >
                              {/* Desktop Aligned 4-Track Waterfall Row */}
                              <div className="hidden sm:grid sm:grid-cols-[40px_minmax(0,1fr)_128px_76px] sm:items-center sm:gap-3">
                                <span className="w-10 text-muted flex items-center gap-1.5 shrink-0">
                                  {isExpanded ? (
                                    <ChevronDown className="w-3.5 h-3.5" />
                                  ) : (
                                    <ChevronRight className="w-3.5 h-3.5" />
                                  )}
                                  {parsed.status === "failed" ? (
                                    <XCircle className="w-3.5 h-3.5 text-red-500/80" />
                                  ) : parsed.status === "warning" ? (
                                    <AlertTriangle className="w-3.5 h-3.5 text-amber-500/80" />
                                  ) : parsed.status === "running" ? (
                                    <Loader2 className="w-3.5 h-3.5 text-blue-500/80 animate-spin" />
                                  ) : parsed.status === "cancelled" || parsed.status === "skipped" ? (
                                    <span className="w-3.5 h-3.5 rounded-full border border-muted/60" />
                                  ) : (
                                    <Check className="w-3.5 h-3.5 text-muted" />
                                  )}
                                </span>

                                <div className="min-w-0">
                                  <div className="text-[12.5px] font-medium text-ink leading-snug break-words [overflow-wrap:anywhere]">
                                    {parsed.title}
                                  </div>
                                  {parsed.description && (
                                    <div className="text-[11px] font-mono text-muted mt-0.5 leading-snug break-words [overflow-wrap:anywhere]">
                                      {parsed.description}
                                    </div>
                                  )}
                                </div>

                                <div className="w-32 shrink-0">
                                  <div className="relative h-1.5 rounded-sm bg-black/[0.06] dark:bg-white/[0.08] overflow-hidden">
                                    {barWidth > 0 && (
                                      <div
                                        className={`h-full rounded-sm ${
                                          parsed.status === "failed"
                                            ? "bg-red-500/70"
                                            : parsed.status === "completed"
                                              ? "bg-obsidian dark:bg-white"
                                              : "bg-obsidian/55 dark:bg-white/50"
                                        }`}
                                        style={{ width: `${barWidth}%` }}
                                      />
                                    )}
                                  </div>
                                </div>

                                <span className="font-mono text-[11.5px] text-muted w-[76px] text-right tabular-nums whitespace-nowrap">
                                  {formatDurationMs(sp.duration_ms)}
                                </span>
                              </div>

                              {/* Mobile Stacked Waterfall Stage Row */}
                              <div className="sm:hidden">
                                <div className="grid grid-cols-[36px_minmax(0,1fr)_auto] items-start gap-2.5">
                                  <span className="mt-0.5 text-muted flex items-center gap-1 shrink-0">
                                    {isExpanded ? (
                                      <ChevronDown className="w-3.5 h-3.5" />
                                    ) : (
                                      <ChevronRight className="w-3.5 h-3.5" />
                                    )}
                                    {parsed.status === "failed" ? (
                                      <XCircle className="w-3.5 h-3.5 text-red-500/80" />
                                    ) : parsed.status === "warning" ? (
                                      <AlertTriangle className="w-3.5 h-3.5 text-amber-500/80" />
                                    ) : parsed.status === "running" ? (
                                      <Loader2 className="w-3.5 h-3.5 text-blue-500/80 animate-spin" />
                                    ) : parsed.status === "cancelled" || parsed.status === "skipped" ? (
                                      <span className="w-3.5 h-3.5 rounded-full border border-muted/60" />
                                    ) : (
                                      <Check className="w-3.5 h-3.5 text-muted" />
                                    )}
                                  </span>
                                  <div className="min-w-0">
                                    <div className="text-[12.5px] font-medium text-ink leading-snug break-words [overflow-wrap:anywhere]">
                                      {parsed.title}
                                    </div>
                                    {parsed.description && (
                                      <div className="text-[11px] font-mono text-muted mt-0.5 leading-snug break-words [overflow-wrap:anywhere]">
                                        {parsed.description}
                                      </div>
                                    )}
                                  </div>
                                  <span className="font-mono text-[11.5px] text-muted text-right tabular-nums whitespace-nowrap shrink-0 mt-0.5">
                                    {formatDurationMs(sp.duration_ms)}
                                  </span>
                                </div>
                                {barWidth > 0 && (
                                  <div className="pl-[46px] mt-2">
                                    <div className="relative h-1.5 rounded-sm bg-black/[0.06] dark:bg-white/[0.08] overflow-hidden">
                                      <div
                                        className={`h-full rounded-sm ${
                                          parsed.status === "failed"
                                            ? "bg-red-500/70"
                                            : parsed.status === "completed"
                                              ? "bg-obsidian dark:bg-white"
                                              : "bg-obsidian/55 dark:bg-white/50"
                                        }`}
                                        style={{ width: `${barWidth}%` }}
                                      />
                                    </div>
                                  </div>
                                )}
                              </div>
                            </button>

                            {isExpanded && (
                              <div className="px-4 pb-3.5 pt-2.5 sm:pl-[68px] sm:pr-4 bg-black/[0.015] dark:bg-white/[0.02] border-t border-black/[0.04] dark:border-white/[0.05] text-[11px] font-mono space-y-1.5 min-w-0">
                                <div className="flex flex-wrap gap-x-5 gap-y-1 text-muted">
                                  <span>
                                    Type: <span className="text-ink">{sp.span_type}</span>
                                  </span>
                                  <span>
                                    Status: <span className="text-ink">{parsed.status}</span>
                                  </span>
                                  <span>
                                    Share:{" "}
                                    <span className="text-ink tabular-nums">
                                      {sp.duration_ms > 0 ? `${sharePct.toFixed(1)}%` : "0%"}
                                    </span>
                                  </span>
                                </div>
                                <div className="text-muted break-words [overflow-wrap:anywhere]">
                                  Event: <span className="text-ink">{sp.name}</span>
                                </div>
                                {sp.parent_span_id && <div className="text-muted break-words [overflow-wrap:anywhere]">Parent span: <span className="text-ink">{sp.parent_span_id}</span></div>}
                                {sp.start_time && <div className="text-muted">Started: <span className="text-ink">{new Date(sp.start_time).toLocaleString()}</span></div>}
                                {sp.end_time && <div className="text-muted">Ended: <span className="text-ink">{new Date(sp.end_time).toLocaleString()}</span></div>}
                                {sp.status_message && <div className="text-red-500 break-words [overflow-wrap:anywhere]">Error: {sp.status_message}</div>}
                                {sp.metadata && Object.keys(sp.metadata).length > 0 && <div className="text-muted break-words [overflow-wrap:anywhere]">Metadata: <span className="text-ink">{JSON.stringify(sp.metadata)}</span></div>}
                                {sp.input_data && Object.keys(sp.input_data).length > 0 && <div className="text-muted break-words [overflow-wrap:anywhere]">Input: <span className="text-ink">{JSON.stringify(sp.input_data)}</span></div>}
                                {sp.output_data && Object.keys(sp.output_data).length > 0 && <div className="text-muted break-words [overflow-wrap:anywhere]">Output: <span className="text-ink">{JSON.stringify(sp.output_data)}</span></div>}
                              </div>
                            )}
                          </div>
                        );
                        })}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </section>

      </div>

      {/* Custom Dataset Management */}
      {!isGuest && (
        <section className={`${surfaceClass} overflow-hidden`}>
          <div className={subHeaderClass}>
            <div>
              <h2 className="text-[13.5px] font-semibold text-ink m-0">Custom Evaluation Datasets</h2>
              <p className="text-[11px] text-muted mt-1 mb-0">Your question and reference-answer collections, stored separately from the built-in example.</p>
            </div>
            <span className="text-[11px] font-mono text-muted tabular-nums">{datasets.length} datasets</span>
          </div>
          {datasets.length === 0 ? (
            <div className="px-4 py-5 text-xs text-muted">No custom datasets yet. Create one or upload a CSV / JSON file.</div>
          ) : (
            <div className="divide-y divide-black/[0.05] dark:divide-white/[0.06]">
              {datasets.map((ds) => (
                <div key={ds.id} className="min-w-0">
                  <div className="px-4 py-3 flex items-center gap-3 min-w-0">
                    <button type="button" aria-expanded={expandedDatasetId === ds.id} onClick={() => setExpandedDatasetId((id) => id === ds.id ? null : ds.id)} className="flex-1 min-w-0 text-left cursor-pointer">
                      <span className="text-xs font-medium text-ink block truncate">{ds.name}</span>
                      <span className="text-[11px] text-muted font-mono tabular-nums">Custom dataset · {ds.items.length} samples · created {new Date(ds.created_at).toLocaleDateString()}</span>
                    </button>
                    <button type="button" title="Add a question" aria-label={`Add a question to ${ds.name}`} onClick={() => { setExpandedDatasetId(ds.id); setAddingSampleDatasetId(ds.id); }} className="h-8 w-8 inline-flex items-center justify-center rounded-md text-muted hover:text-ink hover:bg-black/[0.04] dark:hover:bg-white/[0.06]"><Plus className="w-4 h-4" /></button>
                    <button type="button" title="Duplicate dataset" aria-label={`Duplicate ${ds.name}`} onClick={() => onDuplicateDataset(ds.id)} className="h-8 w-8 inline-flex items-center justify-center rounded-md text-muted hover:text-ink hover:bg-black/[0.04] dark:hover:bg-white/[0.06]"><Copy className="w-3.5 h-3.5" /></button>
                    <button type="button" title="Delete dataset" aria-label={`Delete ${ds.name}`} onClick={() => { void onDeleteDataset(ds.id); if (selectedDatasetId === ds.id) setSelectedDatasetId(""); }} className="h-8 w-8 inline-flex items-center justify-center rounded-md text-muted hover:text-red-500 hover:bg-red-500/[0.05]"><Trash2 className="w-3.5 h-3.5" /></button>
                  </div>
                  {expandedDatasetId === ds.id && (
                    <div className="px-4 pb-4 space-y-3">
                      {ds.items.map((sample) => (
                        <div key={sample.id} className="grid grid-cols-1 md:grid-cols-[minmax(0,1fr)_minmax(0,1.25fr)_auto] gap-3 py-3 border-t border-black/[0.05] dark:border-white/[0.06]">
                          {editingSample?.sampleId === sample.id && editingSample.datasetId === ds.id ? (
                            <>
                              <label className="text-[10px] uppercase tracking-wide text-muted">Question<textarea rows={3} value={editingSample.question} onChange={(event) => setEditingSample({ ...editingSample, question: event.target.value })} className="mt-1 w-full rounded-md bg-alabaster border border-black/[0.1] dark:border-white/[0.1] p-2 text-xs text-ink" /></label>
                              <label className="text-[10px] uppercase tracking-wide text-muted">Reference answer<textarea rows={3} value={editingSample.ground_truth} onChange={(event) => setEditingSample({ ...editingSample, ground_truth: event.target.value })} className="mt-1 w-full rounded-md bg-alabaster border border-black/[0.1] dark:border-white/[0.1] p-2 text-xs text-ink" /></label>
                              <div className="flex md:flex-col gap-2 items-end">
                                <input aria-label="Sample domain" value={editingSample.domain} onChange={(event) => setEditingSample({ ...editingSample, domain: event.target.value })} className="w-full md:w-28 rounded-md bg-alabaster border border-black/[0.1] dark:border-white/[0.1] px-2 py-1.5 text-xs text-ink" />
                                <button type="button" onClick={() => void saveSampleEdit()} className="px-2.5 h-8 rounded-md bg-obsidian text-alabaster text-xs">Save</button>
                                <button type="button" onClick={() => setEditingSample(null)} className="px-2 h-8 rounded-md text-xs text-muted">Cancel</button>
                              </div>
                            </>
                          ) : (
                            <>
                              <div className="min-w-0"><div className="text-[10px] uppercase tracking-wide text-muted">Question · {sample.domain}</div><p className="text-xs text-ink leading-relaxed mt-1 mb-0 break-words">{sample.question}</p></div>
                              <div className="min-w-0"><div className="text-[10px] uppercase tracking-wide text-muted">Reference answer</div><p className="text-xs text-muted leading-relaxed mt-1 mb-0 break-words">{sample.ground_truth}</p></div>
                              <div className="flex md:flex-col items-start md:items-end gap-1">
                                <button type="button" title="Edit sample" aria-label={`Edit sample ${sample.id}`} onClick={() => setEditingSample({ datasetId: ds.id, sampleId: sample.id, question: sample.question, ground_truth: sample.ground_truth, domain: sample.domain })} className="h-8 w-8 inline-flex items-center justify-center rounded-md text-muted hover:text-ink hover:bg-black/[0.04] dark:hover:bg-white/[0.06]"><Pencil className="w-3.5 h-3.5" /></button>
                                {ds.items.length > 1 && <button type="button" title="Delete sample" aria-label={`Delete sample ${sample.id}`} onClick={() => void deleteDatasetSample(ds, sample.id)} className="h-8 w-8 inline-flex items-center justify-center rounded-md text-muted hover:text-red-500 hover:bg-red-500/[0.05]"><Trash2 className="w-3.5 h-3.5" /></button>}
                              </div>
                            </>
                          )}
                        </div>
                      ))}
                      {addingSampleDatasetId === ds.id ? (
                        <div className="border-t border-black/[0.06] dark:border-white/[0.07] pt-3 grid grid-cols-1 sm:grid-cols-2 gap-2">
                          <input aria-label="New question" value={newSampleQuestion} onChange={(event) => setNewSampleQuestion(event.target.value)} placeholder="Evaluation question" className="h-9 px-3 rounded-md bg-alabaster border border-black/[0.1] dark:border-white/[0.1] text-xs text-ink" />
                          <input aria-label="New sample domain" value={newSampleDomain} onChange={(event) => setNewSampleDomain(event.target.value)} placeholder="Domain" className="h-9 px-3 rounded-md bg-alabaster border border-black/[0.1] dark:border-white/[0.1] text-xs text-ink" />
                          <textarea aria-label="New reference answer" value={newSampleAnswer} onChange={(event) => setNewSampleAnswer(event.target.value)} placeholder="Reference answer" rows={2} className="sm:col-span-2 p-2 rounded-md bg-alabaster border border-black/[0.1] dark:border-white/[0.1] text-xs text-ink" />
                          <div className="sm:col-span-2 flex justify-end gap-2"><button type="button" onClick={() => setAddingSampleDatasetId(null)} className="h-8 px-3 text-xs text-muted">Cancel</button><button type="button" onClick={() => void addDatasetSample(ds)} className="h-8 px-3 rounded-md bg-obsidian text-alabaster text-xs">Add sample</button></div>
                        </div>
                      ) : null}
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
        </section>
      )}

      {/* Built-in Golden Evaluation Dataset */}
      <section className={`${surfaceClass} overflow-hidden`}>
        <div className={`${subHeaderClass} flex-col items-stretch sm:flex-row sm:items-center`}>
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <h2 className="text-[13.5px] font-semibold text-ink m-0">Golden Evaluation Dataset</h2>
              <span title="Reference questions and answers measure answer correctness, faithfulness, retrieval relevance, context precision, and context recall." className="inline-flex h-4 w-4 items-center justify-center rounded-full border border-muted/50 text-[10px] text-muted cursor-help">i</span>
            </div>
            <p className="text-[11px] text-muted mt-1 mb-0">Reference questions and answers for measuring retrieval and generation quality.</p>
          </div>
          <div className="flex w-full flex-col items-stretch gap-2 sm:w-auto sm:flex-row sm:items-center sm:shrink-0">
            <span className="text-[11px] font-mono text-muted tabular-nums sm:whitespace-nowrap">{goldenSamples.length} samples · built-in example</span>
            <button type="button" onClick={() => onRunBenchmark(undefined)} disabled={benchmarkLoading} className="h-9 w-full px-3 rounded-md bg-obsidian text-alabaster text-xs inline-flex items-center justify-center gap-1.5 disabled:opacity-50 sm:w-auto"><Play className="w-3.5 h-3.5" />Run evaluation</button>
          </div>
        </div>
        {goldenSamples.length === 0 ? (
          <div className="px-4 py-5 text-xs text-muted">The built-in example dataset is unavailable right now.</div>
        ) : (
          <details className="group">
            <summary className="px-4 py-3 text-xs text-ink cursor-pointer hover:bg-black/[0.02] dark:hover:bg-white/[0.02]">View dataset · {goldenSamples.length} reference samples</summary>
            <div className="border-t border-black/[0.05] dark:border-white/[0.06]">
              <p className="px-4 py-2 text-[10px] text-muted sm:hidden">Swipe horizontally to read full reference answers.</p>
              <div
                role="region"
                aria-label="Scrollable golden evaluation dataset"
                tabIndex={0}
                className="overflow-x-scroll overflow-y-hidden overscroll-x-contain ragvion-scrollbar focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-ink/40"
                style={{ touchAction: "pan-x pan-y", WebkitOverflowScrolling: "touch" }}
              >
              <table className="w-full text-left text-xs border-collapse min-w-[680px]">
                <thead><tr className="bg-black/[0.02] dark:bg-white/[0.025] border-b border-black/[0.06] dark:border-white/[0.07] text-[11px] uppercase tracking-[0.04em] text-muted"><th className="py-2.5 px-4 font-medium w-[115px]">ID</th><th className="py-2.5 px-3 font-medium w-[135px]">Domain</th><th className="py-2.5 px-3 font-medium w-[34%]">Question</th><th className="py-2.5 px-4 font-medium">Reference Answer</th></tr></thead>
                <tbody>{goldenSamples.map((sample) => <tr key={sample.id} className="border-b border-black/[0.05] dark:border-white/[0.06] last:border-b-0 align-top"><td className="py-3 px-4 font-mono text-muted whitespace-nowrap">{sample.id}</td><td className="py-3 px-3 font-mono text-ink/90 whitespace-nowrap">{sample.domain}</td><td className="py-3 px-3 text-ink font-medium leading-relaxed break-words">{sample.question}</td><td className="py-3 px-4 text-muted leading-relaxed break-words">{sample.ground_truth}</td></tr>)}</tbody>
              </table>
              </div>
            </div>
          </details>
        )}
      </section>

      {/* Historical Persisted Benchmark Runs */}
      {runs.length > 0 && (
        <section className={`${surfaceClass} overflow-hidden`}>
          <div className={subHeaderClass}>
            <h2 className="text-[13.5px] font-semibold text-ink m-0">
              Historical Benchmark Runs
            </h2>
            <span className="text-[11px] font-mono text-muted tabular-nums">
              {runs.length} runs
            </span>
          </div>
          <div className="hidden overflow-x-auto sm:block">
            <table className="w-full text-left text-xs border-collapse min-w-[540px]">
              <thead>
                <tr className="bg-black/[0.02] dark:bg-white/[0.025] border-b border-black/[0.06] dark:border-white/[0.07] text-[11px] uppercase tracking-[0.04em] text-muted">
                  <th className="py-2.5 px-4 font-medium">Run ID</th>
                  <th className="py-2.5 px-3 font-medium">Status</th>
                  <th className="py-2.5 px-3 font-medium">Recommended</th>
                  <th className="py-2.5 px-4 font-medium text-right">Date / actions</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((r) => (
                  <tr
                    key={r.id}
                    className="border-b border-black/[0.05] dark:border-white/[0.06] last:border-b-0 font-mono hover:bg-black/[0.015] dark:hover:bg-white/[0.02]"
                  >
                    <td className="py-2.5 px-4 text-ink">{r.id}</td>
                    <td className="py-2.5 px-3 text-muted">{r.status}</td>
                    <td className="py-2.5 px-3 font-semibold text-ink">
                      {r.recommended_strategy || "—"}
                    </td>
                    <td className="py-2.5 px-4 text-right text-muted tabular-nums">
                      <div>{new Date(r.created_at).toLocaleString()}</div>
                      {onResumeBenchmark && ["paused", "failed", "partially_completed"].includes(r.status) && (
                        <button type="button" onClick={() => void onResumeBenchmark(r.id)} disabled={benchmarkLoading} className="mt-1 text-[11px] text-ink/80 hover:text-ink underline underline-offset-2 disabled:opacity-50">{r.status === "paused" ? "Resume benchmark" : "Resume failed cases"}</button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="divide-y divide-black/[0.05] dark:divide-white/[0.06] sm:hidden">
            {runs.map((r) => (
              <article key={r.id} className="min-w-0 px-3 py-3">
                <div className="flex items-center justify-between gap-3 min-w-0">
                  <span title={r.id} className="min-w-0 truncate font-mono text-[10px] text-ink">{r.id}</span>
                  <span className="shrink-0 rounded-full bg-black/[0.05] dark:bg-white/[0.07] px-2 py-1 text-[9px] text-muted">{r.status.replaceAll("_", " ")}</span>
                </div>
                <div className="mt-2 flex items-center justify-between gap-3 text-[10px] text-muted">
                  <span className="min-w-0 truncate">{r.recommended_strategy ? `Recommended · ${r.recommended_strategy}` : "No recommendation"}</span>
                  <span className="shrink-0 tabular-nums">{new Date(r.created_at).toLocaleDateString()}</span>
                </div>
                {onResumeBenchmark && ["paused", "failed", "partially_completed"].includes(r.status) && (
                  <button type="button" onClick={() => void onResumeBenchmark(r.id)} disabled={benchmarkLoading} className="mt-2 min-h-9 text-[11px] text-ink/80 underline underline-offset-2 disabled:opacity-50">{r.status === "paused" ? "Resume benchmark" : "Resume failed cases"}</button>
                )}
              </article>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
