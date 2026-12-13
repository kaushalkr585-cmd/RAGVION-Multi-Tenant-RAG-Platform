import type {
  BenchmarkRunResponse,
  EvaluationProgress,
  EvaluationRunStatus,
  StrategyProgressEntry,
} from "./types";

const TERMINAL_STATUSES = new Set<string>([
  "completed",
  "partially_completed",
  "failed",
  "cancelled",
]);

const TRANSITION_PRIORITY: Record<string, number> = {
  created: 0,
  queued: 1,
  resuming: 2,
  resume_requested: 2,
  running: 3,
  pausing: 4,
  pause_requested: 4,
  paused: 5,
  cancelling: 6,
  cancellation_requested: 6,
  cancelled: 7,
  failed: 7,
  partially_completed: 7,
  completed: 8,
};

export function normalizeLifecycleStatus(status?: string | null): string {
  const raw = String(status || "queued").trim().toLowerCase();
  if (raw === "pause_requested") return "pausing";
  if (raw === "resume_requested") return "resuming";
  return raw;
}

export interface NormalizedEvaluationCounters {
  totalCases: number;
  completedCases: number;
  runningCases: number;
  pendingCases: number;
  failedCases: number;
  cancelledCases: number;
  skippedCases: number;
  progressPercentage: number;
}

export interface NormalizedStrategyProgress {
  strategyKey: string;
  total: number;
  completed: number;
  running: number;
  pending: number;
  failed: number;
  cancelled: number;
  skipped: number;
  progressPercentage: number;
  status: string;
}

/**
 * Single authoritative frontend normalizer driven strictly by backend counts.
 * Guarantees Total = Completed + Running + Pending + Failed + Cancelled + Skipped
 * and Progress = round((Completed / Total) * 100, 1).
 */
export function normalizeEvaluationCounters(
  snapshot: Pick<BenchmarkRunResponse, "total_test_samples" | "progress">
): NormalizedEvaluationCounters {
  const prog: EvaluationProgress = snapshot.progress || {};
  const totalCases = Math.max(
    0,
    Number(prog.total_cases ?? prog.total ?? snapshot.total_test_samples ?? 0)
  );
  const completedCases = Math.max(
    0,
    Math.min(totalCases, Number(prog.completed_cases ?? prog.completed ?? 0))
  );
  const failedCases = Math.max(
    0,
    Math.min(totalCases - completedCases, Number(prog.failed_cases ?? prog.failed ?? 0))
  );
  const cancelledCases = Math.max(
    0,
    Math.min(
      totalCases - completedCases - failedCases,
      Number(prog.cancelled_cases ?? prog.cancelled ?? 0)
    )
  );
  const skippedCases = Math.max(
    0,
    Math.min(
      totalCases - completedCases - failedCases - cancelledCases,
      Number(prog.skipped_cases ?? prog.skipped ?? 0)
    )
  );
  const runningCases = Math.max(
    0,
    Math.min(
      totalCases - completedCases - failedCases - cancelledCases - skippedCases,
      Number(prog.running_cases ?? prog.running ?? 0)
    )
  );
  const pendingCases = Math.max(
    0,
    totalCases - completedCases - runningCases - failedCases - cancelledCases - skippedCases
  );
  const progressPercentage =
    totalCases > 0 ? Math.min(100, Math.round((completedCases / totalCases) * 1000) / 10) : 0;

  return {
    totalCases,
    completedCases,
    runningCases,
    pendingCases,
    failedCases,
    cancelledCases,
    skippedCases,
    progressPercentage,
  };
}

export function normalizeStrategyProgress(
  strategyKey: string,
  entry: StrategyProgressEntry
): NormalizedStrategyProgress {
  const total = Math.max(0, Number(entry.total ?? 0));
  const completed = Math.max(0, Math.min(total, Number(entry.completed ?? 0)));
  const failed = Math.max(0, Math.min(total - completed, Number(entry.failed ?? 0)));
  const cancelled = Math.max(0, Math.min(total - completed - failed, Number(entry.cancelled ?? 0)));
  const skipped = Math.max(
    0,
    Math.min(total - completed - failed - cancelled, Number(entry.skipped ?? 0))
  );
  const running = Math.max(
    0,
    Math.min(total - completed - failed - cancelled - skipped, Number(entry.running ?? 0))
  );
  const pending = Math.max(0, total - completed - running - failed - cancelled - skipped);
  const progressPercentage =
    total > 0 ? Math.min(100, Math.round((completed / total) * 1000) / 10) : 0;
  const status =
    entry.status ||
    (running > 0 ? "running" : completed >= total && total > 0 ? "completed" : "queued");

  return {
    strategyKey,
    total,
    completed,
    running,
    pending,
    failed,
    cancelled,
    skipped,
    progressPercentage,
    status,
  };
}

function parseTimestampMs(value?: string | null): number | null {
  if (!value) return null;
  const ms = Date.parse(value);
  return Number.isFinite(ms) ? ms : null;
}

/**
 * Prevent stale polling/SSE responses from overwriting newer evaluation state.
 */
export function shouldAcceptEvaluationSnapshot(
  current: BenchmarkRunResponse | null | undefined,
  incoming: BenchmarkRunResponse
): boolean {
  if (!current) return true;
  if (current.benchmark_id !== incoming.benchmark_id) return true;

  const curEpoch = typeof current.lifecycle_epoch === "number" ? current.lifecycle_epoch : null;
  const nextEpoch = typeof incoming.lifecycle_epoch === "number" ? incoming.lifecycle_epoch : null;
  if (curEpoch !== null && nextEpoch !== null) {
    if (nextEpoch < curEpoch) {
      return false;
    }
    if (nextEpoch > curEpoch) {
      return true;
    }
  }

  const curStatus: EvaluationRunStatus | string = normalizeLifecycleStatus(current.status || "queued");
  const nextStatus: EvaluationRunStatus | string = normalizeLifecycleStatus(incoming.status || "queued");

  // Terminal states never revert to non-terminal unless an explicit resume moved into resuming/running after a newer timestamp
  const curTerm = TERMINAL_STATUSES.has(curStatus);
  const nextTerm = TERMINAL_STATUSES.has(nextStatus);
  if (curTerm && !nextTerm) {
    const curUpdated = parseTimestampMs(current.last_updated || current.completed_at || current.cancelled_at);
    const nextUpdated = parseTimestampMs(incoming.last_updated || incoming.resumed_at);
    // Only allow transition out of failed/partially_completed on explicit resume with strictly newer timestamp
    if (
      (curStatus === "failed" || curStatus === "partially_completed") &&
      (nextStatus === "resuming" || nextStatus === "running") &&
      curUpdated !== null &&
      nextUpdated !== null &&
      nextUpdated > curUpdated
    ) {
      return true;
    }
    return false;
  }

  // Within the same execution cycle (before an explicit resume), paused -> running stale poll must be rejected
  if (curStatus === "paused" && (nextStatus === "running" || nextStatus === "pausing" || nextStatus === "queued")) {
    const pausedTs = parseTimestampMs(current.paused_at || current.last_updated);
    const nextResumedTs = parseTimestampMs(incoming.resumed_at);
    if (!nextResumedTs || (pausedTs !== null && nextResumedTs <= pausedTs)) {
      return false;
    }
  }

  // Within a resume transition, an older paused snapshot from before resumed_at must never regress UI back to paused
  if (curStatus === "resuming" && nextStatus === "paused") {
    const curResumedTs = parseTimestampMs(current.resumed_at || current.last_updated);
    const nextPausedTs = parseTimestampMs(incoming.paused_at || incoming.last_updated);
    if (curResumedTs !== null && nextPausedTs !== null && nextPausedTs <= curResumedTs) {
      return false;
    }
  }

  // Do not let stale queued/running overwrite pausing/cancelling
  if (curStatus === "pausing" && (nextStatus === "running" || nextStatus === "queued")) {
    return false;
  }
  if ((curStatus === "cancelling" || curStatus === "cancellation_requested") && !["cancelled", "cancelling", "cancellation_requested"].includes(nextStatus)) {
    return false;
  }

  const curNorm = normalizeEvaluationCounters(current);
  const nextNorm = normalizeEvaluationCounters(incoming);
  const curUpdatedMs = parseTimestampMs(current.last_updated);
  const nextUpdatedMs = parseTimestampMs(incoming.last_updated);

  if (
    curUpdatedMs !== null &&
    nextUpdatedMs !== null &&
    nextUpdatedMs < curUpdatedMs &&
    (TRANSITION_PRIORITY[nextStatus] ?? 0) <= (TRANSITION_PRIORITY[curStatus] ?? 0)
  ) {
    return false;
  }

  // Within identical non-resumed state, reject completed_cases regression
  if (
    curStatus === nextStatus &&
    nextNorm.completedCases < curNorm.completedCases &&
    (nextUpdatedMs === null || curUpdatedMs === null || nextUpdatedMs <= curUpdatedMs)
  ) {
    return false;
  }

  return true;
}

export function reconcileEvaluationSnapshot(
  current: BenchmarkRunResponse | null | undefined,
  incoming: BenchmarkRunResponse
): BenchmarkRunResponse {
  if (!shouldAcceptEvaluationSnapshot(current, incoming)) {
    return current as BenchmarkRunResponse;
  }
  if (!current || current.benchmark_id !== incoming.benchmark_id) {
    return incoming;
  }
  // Never drop detailed_results if a lightweight SSE snapshot omitted them
  const mergedResults =
    incoming.detailed_results && incoming.detailed_results.length > 0
      ? incoming.detailed_results
      : current.detailed_results;
  const mergedSummaries =
    incoming.strategy_summaries && incoming.strategy_summaries.length > 0
      ? incoming.strategy_summaries
      : current.strategy_summaries;

  return {
    ...current,
    ...incoming,
    strategy_summaries: mergedSummaries || [],
    detailed_results: mergedResults,
  };
}
