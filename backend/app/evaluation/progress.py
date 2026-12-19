"""Evaluation Progress Tracking, Partial Summary Aggregation, and Cooperative Cancellation."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
from threading import Lock
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from app.schemas.evaluation import (
    BenchmarkRunRequest,
    GoldenSample,
    SampleEvaluationResult,
    StrategyBenchmarkSummary,
)

logger = logging.getLogger(__name__)

TERMINAL_CASE_STATUSES = frozenset({"completed", "failed", "skipped", "cancelled"})
CASE_STATUSES = frozenset({"pending", "running", "completed", "failed", "cancelled", "skipped"})
ACTIVE_RUN_STATUSES = frozenset(
    {"queued", "running", "pausing", "resuming", "cancelling", "cancellation_requested"}
)
TERMINAL_RUN_STATUSES = frozenset({"completed", "partially_completed", "failed", "cancelled"})
PAUSABLE_RUN_STATUSES = frozenset({"queued", "running", "resuming"})
RESUMABLE_RUN_STATUSES = frozenset({"paused", "partially_completed", "failed"})
CANCELLABLE_RUN_STATUSES = frozenset({"queued", "running", "pausing", "paused", "resuming"})

VALID_RUN_TRANSITIONS: Dict[str, Set[str]] = {
    "created": {"queued", "cancelled", "failed"},
    "queued": {"running", "pausing", "paused", "cancelling", "cancellation_requested", "cancelled", "failed"},
    "running": {"queued", "pausing", "paused", "cancelling", "cancellation_requested", "cancelled", "completed", "partially_completed", "failed"},
    "pausing": {"paused", "cancelling", "cancellation_requested", "cancelled", "completed", "partially_completed", "failed"},
    "paused": {"resuming", "queued", "cancelling", "cancellation_requested", "cancelled", "completed", "partially_completed"},
    "resuming": {"running", "queued", "pausing", "paused", "cancelling", "cancellation_requested", "cancelled", "failed"},
    "cancelling": {"cancelled"},
    "cancellation_requested": {"cancelled"},
    "partially_completed": {"resuming", "queued", "completed", "cancelled"},
    "failed": {"resuming", "queued", "completed", "partially_completed"},
    "cancelled": set(),
    "completed": set(),
}

CANONICAL_LIFECYCLE_MAP: Dict[str, str] = {
    "created": "QUEUED",
    "queued": "QUEUED",
    "running": "RUNNING",
    "pausing": "PAUSE_REQUESTED",
    "pause_requested": "PAUSE_REQUESTED",
    "paused": "PAUSED",
    "resuming": "RESUME_REQUESTED",
    "resume_requested": "RESUME_REQUESTED",
    "cancelling": "CANCELLING",
    "cancellation_requested": "CANCELLING",
    "cancelled": "CANCELLED",
    "completed": "COMPLETED",
    "partially_completed": "FAILED",
    "failed": "FAILED",
}


def canonical_lifecycle_state(status: Optional[str]) -> str:
    """Map internal evaluation run status strings to canonical uppercase lifecycle state names."""
    return CANONICAL_LIFECYCLE_MAP.get(str(status or "queued").lower(), "QUEUED")

VALID_CASE_TRANSITIONS: Dict[str, Set[str]] = {
    "pending": {"running", "cancelled", "skipped"},
    "running": {"completed", "failed", "cancelled", "skipped", "pending"},
    "failed": {"pending", "running", "cancelled"},
    "skipped": {"pending", "running", "cancelled"},
    "cancelled": set(),
    "completed": set(),
}


def can_transition_case(current_status: str, target_status: str) -> bool:
    """Return True if transitioning a case from `current_status` to `target_status` is permitted."""
    if current_status == target_status:
        return True
    return target_status in VALID_CASE_TRANSITIONS.get(current_status, set())


def can_transition_run(current_status: str, target_status: str) -> bool:
    """Return True if transitioning from `current_status` to `target_status` is permitted."""
    if current_status == target_status:
        return True
    allowed = VALID_RUN_TRANSITIONS.get(current_status, set())
    return target_status in allowed


def format_duration_clock(seconds: Optional[float]) -> Optional[str]:
    """Format duration in seconds as MM:SS or H:MM:SS for dashboard display."""
    if seconds is None:
        return None
    total_sec = max(0, int(round(seconds)))
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _parse_iso(ts: Optional[Any]) -> Optional[datetime]:
    if ts is None:
        return None
    if isinstance(ts, datetime):
        return ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)
    if isinstance(ts, str) and ts.strip():
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


def compute_run_timings(
    *,
    run_status: str,
    started_at: Optional[Any] = None,
    active_started_at: Optional[Any] = None,
    paused_at: Optional[Any] = None,
    completed_at: Optional[Any] = None,
    cancelled_at: Optional[Any] = None,
    accumulated_active_ms: float = 0.0,
    accumulated_paused_ms: float = 0.0,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Compute authoritative active execution, paused, and wall-clock durations cleanly."""
    now_dt = now or datetime.now(timezone.utc)
    started_dt = _parse_iso(started_at)
    active_dt = _parse_iso(active_started_at)
    paused_dt = _parse_iso(paused_at)
    end_dt = _parse_iso(completed_at) or _parse_iso(cancelled_at)

    active_ms = max(0.0, float(accumulated_active_ms or 0.0))
    if run_status in {"running", "pausing", "resuming", "cancelling", "cancellation_requested"}:
        slice_start = active_dt or (started_dt if active_ms == 0.0 and not paused_dt else None)
        if slice_start is not None:
            active_ms += max(0.0, (now_dt - slice_start).total_seconds() * 1000.0)
    elif run_status in TERMINAL_RUN_STATUSES and active_ms == 0.0 and started_dt is not None and end_dt is not None and float(accumulated_paused_ms or 0.0) == 0.0:
        # Backward compatibility for historical rows recorded prior to active/paused split
        active_ms = max(0.0, (end_dt - started_dt).total_seconds() * 1000.0)

    paused_ms = max(0.0, float(accumulated_paused_ms or 0.0))
    if run_status == "paused" and paused_dt is not None:
        paused_ms += max(0.0, (now_dt - paused_dt).total_seconds() * 1000.0)

    if started_dt is not None:
        wall_end = end_dt if (end_dt is not None and run_status in TERMINAL_RUN_STATUSES) else now_dt
        wall_ms = max(active_ms + paused_ms, max(0.0, (wall_end - started_dt).total_seconds() * 1000.0))
    else:
        wall_ms = max(0.0, active_ms + paused_ms)

    active_sec = round(active_ms / 1000.0, 1)
    paused_sec = round(paused_ms / 1000.0, 1)
    wall_sec = round(wall_ms / 1000.0, 1)

    return {
        "active_execution_seconds": active_sec,
        "paused_duration_seconds": paused_sec,
        "wall_clock_seconds": wall_sec,
        "active_execution_time": format_duration_clock(active_sec) or "00:00",
        "paused_duration_time": format_duration_clock(paused_sec) or "00:00",
        "wall_clock_time": format_duration_clock(wall_sec) or "00:00",
    }


def compute_progress_snapshot(
    *,
    run_id: str,
    run_status: str,
    strategies: Sequence[str],
    sample_ids: Sequence[str],
    case_statuses: Dict[str, Dict[str, Any]],
    persisted_result_keys: Optional[Set[str]] = None,
    started_at: Optional[Any] = None,
    active_started_at: Optional[Any] = None,
    paused_at: Optional[Any] = None,
    resumed_at: Optional[Any] = None,
    completed_at: Optional[Any] = None,
    cancelled_at: Optional[Any] = None,
    accumulated_active_ms: float = 0.0,
    accumulated_paused_ms: float = 0.0,
    stage: Optional[str] = None,
    stall_threshold_seconds: float = 120.0,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Compute exact, authoritative progress counters from persisted completed cases, timings, and ETA."""
    now_dt = now or datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()

    valid_keys: Set[str] = {
        f"{strat}:{sid}" for strat in strategies for sid in sample_ids
    }
    total_cases = len(valid_keys)

    completed_cases = 0
    failed_cases = 0
    skipped_cases = 0
    cancelled_cases = 0
    running_cases = 0
    active_keys: List[str] = []
    # Track active-ms checkpoints and completed_at timestamps in separate slots so relative active ms
    # and Unix epoch timestamps are never subtracted from each other across upgrades/resumes.
    completed_samples_meta: List[Tuple[Optional[float], Optional[datetime], Optional[float]]] = []

    for key in valid_keys:
        entry = case_statuses.get(key) or {}
        st = entry.get("status", "pending")
        if st == "completed" and (persisted_result_keys is None or key in persisted_result_keys):
            completed_cases += 1
            comp_dt = _parse_iso(entry.get("completed_at"))
            comp_active_ms = entry.get("completed_active_ms")
            exec_dur_ms = entry.get("execution_duration_ms")
            completed_samples_meta.append((
                float(comp_active_ms) if isinstance(comp_active_ms, (int, float)) else None,
                comp_dt,
                float(exec_dur_ms) if isinstance(exec_dur_ms, (int, float)) else None,
            ))
        elif st == "completed":
            # Guard against unsynced status flags if detailed_result wasn't persisted yet
            running_cases += 1
            active_keys.append(key)
        elif st == "failed":
            failed_cases += 1
        elif st == "skipped":
            skipped_cases += 1
        elif st == "cancelled":
            cancelled_cases += 1
        elif st == "running":
            running_cases += 1
            active_keys.append(key)

    terminal_cases = completed_cases + failed_cases + skipped_cases + cancelled_cases
    pending_cases = max(0, total_cases - completed_cases - running_cases - failed_cases - skipped_cases - cancelled_cases)
    # Single authoritative progress formula: completed_cases / total_cases * 100
    progress_percentage = (
        round((completed_cases / total_cases) * 100.0, 1) if total_cases > 0 else 0.0
    )

    timings = compute_run_timings(
        run_status=run_status,
        started_at=started_at,
        active_started_at=active_started_at,
        paused_at=paused_at,
        completed_at=completed_at,
        cancelled_at=cancelled_at,
        accumulated_active_ms=accumulated_active_ms,
        accumulated_paused_ms=accumulated_paused_ms,
        now=now_dt,
    )
    active_seconds = float(timings["active_execution_seconds"])
    elapsed_seconds = active_seconds

    completed_dts = [item[1] for item in completed_samples_meta if item[1] is not None]
    last_completion_dt = max(completed_dts) if completed_dts else None
    recent_ordered = sorted(
        completed_samples_meta,
        key=lambda item: (
            item[0] if item[0] is not None else -1.0,
            item[1].timestamp() if item[1] is not None else 0.0,
        ),
    )
    recent_durations_sec = sorted(
        item[2] / 1000.0 for item in recent_ordered[-10:] if item[2] is not None and item[2] > 0
    )
    median_recent_sec = (
        recent_durations_sec[len(recent_durations_sec) // 2] if recent_durations_sec else 0.0
    )
    last_progress_ref = max(
        (dt for dt in (last_completion_dt, _parse_iso(resumed_at), _parse_iso(active_started_at), _parse_iso(started_at)) if dt is not None),
        default=None,
    )
    effective_stall_threshold = max(float(stall_threshold_seconds), median_recent_sec * 3.0)
    is_stalled = bool(
        run_status in {"running", "resuming", "pausing"}
        and running_cases > 0
        and last_progress_ref is not None
        and (now_dt - last_progress_ref).total_seconds() > effective_stall_threshold
    )

    remaining_work = pending_cases + running_cases
    estimated_remaining_seconds: Optional[float] = None
    eta_status = "unavailable"
    observed_completion_rate: Optional[float] = None

    if run_status in TERMINAL_RUN_STATUSES or (total_cases > 0 and remaining_work == 0):
        estimated_remaining_seconds = 0.0
        eta_status = "completed"
    elif run_status == "paused":
        estimated_remaining_seconds = None
        eta_status = "paused"
    elif is_stalled:
        estimated_remaining_seconds = None
        eta_status = "stalled"
    elif completed_cases < 2 or active_seconds <= 0.05:
        estimated_remaining_seconds = None
        eta_status = "insufficient_data"
    else:
        rolling_rate: Optional[float] = None
        active_window = sorted(
            (m for m in completed_samples_meta if m[0] is not None),
            key=lambda item: float(item[0] or 0.0),
        )[-10:]
        if len(active_window) >= 2:
            first_ms = float(active_window[0][0] or 0.0)
            last_ms = float(active_window[-1][0] or 0.0)
            span_sec = (last_ms - first_ms) / 1000.0
            if 0.25 <= span_sec <= max(active_seconds + 1.0, 1.0):
                rolling_rate = (len(active_window) - 1) / span_sec
        if rolling_rate is None and active_seconds > 0.05:
            rolling_rate = completed_cases / active_seconds
        if rolling_rate is not None and rolling_rate > 0.0:
            raw_eta = remaining_work / rolling_rate
            if raw_eta <= 7 * 86400:
                observed_completion_rate = round(rolling_rate, 4)
                estimated_remaining_seconds = max(0.0, round(raw_eta, 1))
                eta_status = "ready"
            else:
                eta_status = "unavailable"

    strategy_progress: Dict[str, Dict[str, Any]] = {}
    active_strategies: List[str] = []
    num_samples = len(sample_ids)

    for strat in strategies:
        s_comp = 0
        s_fail = 0
        s_skip = 0
        s_canc = 0
        s_run = 0
        for sid in sample_ids:
            k = f"{strat}:{sid}"
            st = (case_statuses.get(k) or {}).get("status", "pending")
            if st == "completed" and (persisted_result_keys is None or k in persisted_result_keys):
                s_comp += 1
            elif st == "completed":
                s_run += 1
            elif st == "failed":
                s_fail += 1
            elif st == "skipped":
                s_skip += 1
            elif st == "cancelled":
                s_canc += 1
            elif st == "running":
                s_run += 1

        s_term = s_comp + s_fail + s_skip + s_canc
        s_pend = max(0, num_samples - s_comp - s_run - s_fail - s_skip - s_canc)
        s_pct = round((s_comp / num_samples) * 100.0, 1) if num_samples > 0 else 0.0

        if s_run > 0:
            s_status = "pausing" if run_status == "pausing" else "running"
            active_strategies.append(strat)
        elif num_samples > 0 and s_comp >= num_samples:
            s_status = "completed"
        elif num_samples > 0 and s_term >= num_samples:
            if s_canc > 0 and run_status in {"cancelled", "cancelling", "cancellation_requested"}:
                s_status = "cancelled"
            elif s_canc == num_samples:
                s_status = "cancelled"
            elif s_fail > 0 and s_comp == 0:
                s_status = "failed"
            else:
                s_status = "completed"
        elif run_status == "paused":
            s_status = "paused"
        elif run_status == "cancelled":
            s_status = "cancelled"
        elif s_term > 0:
            if run_status in {"running", "resuming"}:
                s_status = "running"
            elif run_status == "pausing":
                s_status = "pausing"
            elif run_status in {"cancelling", "cancellation_requested"}:
                s_status = "cancelled"
            else:
                s_status = "queued"
        else:
            s_status = "cancelled" if run_status == "cancelled" else ("paused" if run_status == "paused" else "queued")

        strategy_progress[strat] = {
            "strategy_name": strat,
            "total": num_samples,
            "completed": s_comp,
            "failed": s_fail,
            "skipped": s_skip,
            "cancelled": s_canc,
            "running": s_run,
            "pending": s_pend,
            "terminal": s_term,
            "progress_percentage": s_pct,
            "status": s_status,
        }

    first_active = active_keys[0] if active_keys else None
    active_strategy, _, active_sample = (
        first_active.partition(":") if first_active else (None, "", None)
    )
    active_entry = case_statuses.get(first_active) if first_active else None
    resolved_stage = stage
    if not resolved_stage:
        if run_status in {"cancelling", "cancellation_requested"}:
            resolved_stage = "Cancelling evaluation..."
        elif run_status == "cancelled":
            resolved_stage = "Cancelled"
        elif run_status == "pausing":
            resolved_stage = "Pausing evaluation..."
        elif run_status == "paused":
            resolved_stage = "Paused at checkpoint"
        elif run_status == "resuming":
            resolved_stage = "Resuming from checkpoint..."
        elif active_entry:
            resolved_stage = str(active_entry.get("stage") or "Running")
        elif run_status == "completed":
            resolved_stage = "Completed"
        elif run_status == "partially_completed":
            resolved_stage = "Partially completed"
        elif run_status == "failed":
            resolved_stage = "Failed"
        elif run_status == "queued":
            resolved_stage = "Queued"
        elif terminal_cases > 0:
            resolved_stage = "Scheduling next case..."
        else:
            resolved_stage = "Initializing"

    last_hb = (
        active_entry.get("last_heartbeat_at") if active_entry else None
    ) or now_iso

    return {
        "evaluation_run_id": run_id,
        "status": run_status,
        "lifecycle_state": canonical_lifecycle_state(run_status),
        # Canonical counters
        "total": total_cases,
        "total_cases": total_cases,
        "completed": completed_cases,
        "completed_cases": completed_cases,
        "running": running_cases,
        "running_cases": running_cases,
        "pending": pending_cases,
        "pending_cases": pending_cases,
        "failed": failed_cases,
        "failed_cases": failed_cases,
        "skipped": skipped_cases,
        "skipped_cases": skipped_cases,
        "cancelled": cancelled_cases,
        "cancelled_cases": cancelled_cases,
        "terminal_cases": terminal_cases,
        "progress_percentage": progress_percentage,
        "elapsed_seconds": elapsed_seconds,
        "elapsed_time": format_duration_clock(elapsed_seconds) or "00:00",
        **timings,
        "active_started_at": _parse_iso(active_started_at).isoformat() if _parse_iso(active_started_at) else None,
        "paused_at": _parse_iso(paused_at).isoformat() if _parse_iso(paused_at) else None,
        "resumed_at": _parse_iso(resumed_at).isoformat() if _parse_iso(resumed_at) else None,
        "accumulated_active_ms": round(float(accumulated_active_ms or 0.0), 2),
        "accumulated_paused_ms": round(float(accumulated_paused_ms or 0.0), 2),
        "estimated_remaining_seconds": estimated_remaining_seconds,
        "estimated_remaining_time": format_duration_clock(estimated_remaining_seconds),
        "eta_status": eta_status,
        "is_stalled": is_stalled,
        "observed_completion_rate": observed_completion_rate,
        "current_case": first_active,
        "current_strategy": active_strategy or (active_strategies[0] if active_strategies else None),
        "current_case_id": active_sample,
        "current_attempt": active_entry.get("attempt_count") if active_entry else None,
        "active_strategies": active_strategies,
        "stage": resolved_stage,
        "last_heartbeat_at": last_hb,
        "last_updated": now_iso,
        "strategy_progress": strategy_progress,
    }


def aggregate_strategy_summaries(
    strategies: Sequence[str],
    results: Iterable[SampleEvaluationResult],
    request: BenchmarkRunRequest,
    *,
    strategy_progress: Optional[Dict[str, Dict[str, Any]]] = None,
    is_partial: bool = False,
) -> List[StrategyBenchmarkSummary]:
    """Compute strategy summaries from completed results without treating partial data as final."""
    grouped: Dict[str, List[SampleEvaluationResult]] = {strat: [] for strat in strategies}
    for res in results:
        if res.retrieval_strategy in grouped:
            grouped[res.retrieval_strategy].append(res)

    summaries: List[StrategyBenchmarkSummary] = []
    for strat in strategies:
        sample_results = grouped[strat]
        if not sample_results:
            continue
        n = len(sample_results)
        mean_faith = sum(r.faithfulness for r in sample_results) / n
        mean_rel = sum(r.answer_relevance for r in sample_results) / n
        mean_prec = sum(r.context_precision for r in sample_results) / n
        mean_rec = sum(r.context_recall for r in sample_results) / n
        mean_sim = sum(r.semantic_similarity for r in sample_results) / n
        mean_lat = sum(r.latency_ms for r in sample_results) / n

        cit_vals = [r.citation_accuracy for r in sample_results if r.citation_accuracy is not None]
        abs_vals = [r.abstention_accuracy for r in sample_results if r.abstention_accuracy is not None]
        num_vals = [r.numerical_accuracy for r in sample_results if r.numerical_accuracy is not None]

        overall_score = round(
            (0.30 * mean_faith)
            + (0.25 * mean_rel)
            + (0.25 * mean_prec)
            + (0.20 * mean_rec),
            3,
        )
        passed_samples = sum(
            1
            for r in sample_results
            if r.faithfulness >= request.faithfulness_threshold
            and r.answer_relevance >= request.relevance_threshold
            and r.context_precision >= request.precision_threshold
            and r.context_recall >= request.recall_threshold
        )
        sp = (strategy_progress or {}).get(strat) or {}
        strat_status = str(sp.get("status") or ("completed" if not is_partial else "running"))

        summaries.append(
            StrategyBenchmarkSummary(
                strategy_name=strat,
                total_samples=n,
                completed_cases=int(sp.get("completed", n)),
                failed_cases=int(sp.get("failed", 0)),
                cancelled_cases=int(sp.get("cancelled", 0)),
                status=strat_status,
                is_partial=is_partial or strat_status in {"cancelled", "failed", "running"},
                mean_faithfulness=round(mean_faith, 3),
                mean_answer_relevance=round(mean_rel, 3),
                mean_context_precision=round(mean_prec, 3),
                mean_context_recall=round(mean_rec, 3),
                mean_semantic_similarity=round(mean_sim, 3),
                mean_citation_accuracy=round(sum(cit_vals) / len(cit_vals), 3) if cit_vals else None,
                mean_abstention_accuracy=round(sum(abs_vals) / len(abs_vals), 3) if abs_vals else None,
                mean_numerical_accuracy=round(sum(num_vals) / len(num_vals), 3) if num_vals else None,
                overall_rag_score=overall_score,
                mean_latency_ms=round(mean_lat, 2),
                pass_rate=round(passed_samples / n, 3),
            )
        )

    summaries.sort(key=lambda s: s.overall_rag_score, reverse=True)
    return summaries


def build_markdown_summary(summaries: Sequence[StrategyBenchmarkSummary]) -> str:
    """Construct presentation Markdown table for benchmark summaries."""
    lines = [
        "| Strategy | Faithfulness | Relevance | Context Precision | Context Recall | Semantic Sim | Overall RAG Score | Latency (ms) | Pass Rate |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        suffix = " (partial)" if s.is_partial else ""
        lines.append(
            f"| **{s.strategy_name}{suffix}** | {s.mean_faithfulness:.3f} | {s.mean_answer_relevance:.3f} | "
            f"{s.mean_context_precision:.3f} | {s.mean_context_recall:.3f} | {s.mean_semantic_similarity:.3f} | "
            f"**{s.overall_rag_score:.3f}** | {s.mean_latency_ms:.1f} | {s.pass_rate:.0%} |"
        )
    return "\n".join(lines)


class _RunControlState:
    def __init__(self) -> None:
        self.epoch: int = 1
        self.cancel_requested: bool = False
        self.pause_requested: bool = False
        self.cancel_events: Set[Tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()
        self.pause_events: Set[Tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()
        self.tasks: Set[Tuple[asyncio.AbstractEventLoop, asyncio.Task[Any]]] = set()
        self.subscribers: Set[Tuple[asyncio.AbstractEventLoop, asyncio.Queue[Dict[str, Any]]]] = set()


class RunControlRegistry:
    """Thread-safe cooperative pause, cancellation, and real-time progress pub-sub registry."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._runs: Dict[str, _RunControlState] = {}
        self._worker_wakeups: Set[Tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()
        self._last_db_sync: Dict[str, float] = {}

    def sync_from_db(
        self,
        run_id: str,
        *,
        epoch: Optional[int] = None,
        force: bool = False,
    ) -> None:
        """Synchronize cross-process pause/cancel signals written by another worker/API process."""
        now_m = time.monotonic()
        with self._lock:
            if not force and (now_m - self._last_db_sync.get(run_id, 0.0)) < 0.25:
                return
            self._last_db_sync[run_id] = now_m
        try:
            from app.db.database import SessionLocal
            from app.db.models import EvaluationRunRecord

            with SessionLocal() as db:
                row = (
                    db.query(EvaluationRunRecord.status, EvaluationRunRecord.lifecycle_epoch)
                    .filter(EvaluationRunRecord.id == run_id)
                    .first()
                )
            if not row:
                return
            db_status, db_epoch = str(row[0] or ""), int(row[1] or 1)
            if epoch is not None and db_epoch != epoch:
                return
            if db_status in {"cancelling", "cancellation_requested", "cancelled"}:
                self.request_cancel(run_id, epoch=db_epoch)
            elif db_status in {"pausing", "paused"}:
                self.request_pause(run_id, epoch=db_epoch)
        except Exception:
            pass

    def _get_or_create(self, run_id: str) -> _RunControlState:
        state = self._runs.get(run_id)
        if state is None:
            state = _RunControlState()
            self._runs[run_id] = state
        return state

    def _advance_epoch_locked(self, state: _RunControlState, epoch: int) -> None:
        if epoch > state.epoch:
            state.epoch = epoch
            state.cancel_requested = False
            state.pause_requested = False
            state.cancel_events.clear()
            state.pause_events.clear()
            state.tasks.clear()

    def get_epoch(self, run_id: str) -> int:
        with self._lock:
            state = self._runs.get(run_id)
            return state.epoch if state is not None else 1

    def notify_worker(self) -> None:
        """Wake waiting in-process evaluation worker loops immediately on enqueue/resume."""
        with self._lock:
            wakeups = list(self._worker_wakeups)
        for loop, ev in wakeups:
            if not loop.is_closed():
                loop.call_soon_threadsafe(ev.set)

    async def wait_worker_wakeup(self, stop: asyncio.Event, timeout: float) -> None:
        """Sleep until stop is set, a worker wakeup arrives, or timeout elapses."""
        if stop.is_set():
            return
        loop = asyncio.get_running_loop()
        wake_ev = asyncio.Event()
        entry = (loop, wake_ev)
        with self._lock:
            self._worker_wakeups.add(entry)
        try:
            stop_wait = asyncio.create_task(stop.wait())
            wake_wait = asyncio.create_task(wake_ev.wait())
            try:
                done, pending = await asyncio.wait(
                    {stop_wait, wake_wait},
                    timeout=timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for p in pending:
                    p.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
            except asyncio.CancelledError:
                for t in (stop_wait, wake_wait):
                    if not t.done():
                        t.cancel()
                await asyncio.gather(stop_wait, wake_wait, return_exceptions=True)
                raise
        finally:
            with self._lock:
                self._worker_wakeups.discard(entry)

    def register_run(self, run_id: str, *, epoch: Optional[int] = None) -> asyncio.Event:
        """Create/attach an asyncio.Event for cancellation on the current loop and return it."""
        loop = asyncio.get_running_loop()
        event = asyncio.Event()
        with self._lock:
            state = self._get_or_create(run_id)
            if epoch is not None:
                self._advance_epoch_locked(state, epoch)
            if state.cancel_requested and (epoch is None or epoch >= state.epoch):
                event.set()
            state.cancel_events.add((loop, event))
        return event

    def register_pause(self, run_id: str, *, epoch: Optional[int] = None) -> asyncio.Event:
        """Create/attach an asyncio.Event for cooperative pausing on the current loop."""
        loop = asyncio.get_running_loop()
        event = asyncio.Event()
        with self._lock:
            state = self._get_or_create(run_id)
            if epoch is not None:
                self._advance_epoch_locked(state, epoch)
            if state.pause_requested and (epoch is None or epoch >= state.epoch):
                event.set()
            state.pause_events.add((loop, event))
        return event

    def attach_task(self, run_id: str, task: asyncio.Task[Any]) -> None:
        loop = asyncio.get_running_loop()
        cancel_now = False
        with self._lock:
            state = self._get_or_create(run_id)
            state.tasks.add((loop, task))
            cancel_now = state.cancel_requested
        if cancel_now:
            task.cancel()

    def detach_task(self, run_id: str, task: asyncio.Task[Any]) -> None:
        with self._lock:
            state = self._runs.get(run_id)
            if state is not None:
                state.tasks = {(lp, t) for lp, t in state.tasks if t is not task}

    def is_cancelled(self, run_id: str, *, epoch: Optional[int] = None) -> bool:
        with self._lock:
            state = self._runs.get(run_id)
            if state is not None and (epoch is None or epoch == state.epoch) and state.cancel_requested:
                return True
        self.sync_from_db(run_id, epoch=epoch)
        with self._lock:
            state = self._runs.get(run_id)
            if state is None:
                return False
            if epoch is not None and epoch != state.epoch:
                return False
            return bool(state.cancel_requested)

    def is_pause_requested(self, run_id: str, *, epoch: Optional[int] = None) -> bool:
        with self._lock:
            state = self._runs.get(run_id)
            if state is not None and (epoch is None or epoch == state.epoch) and state.pause_requested:
                return True
        self.sync_from_db(run_id, epoch=epoch)
        with self._lock:
            state = self._runs.get(run_id)
            if state is None:
                return False
            if epoch is not None and epoch != state.epoch:
                return False
            return bool(state.pause_requested)

    def request_pause(self, run_id: str, *, epoch: Optional[int] = None) -> bool:
        """Signal cooperative pause without aborting currently executing cases."""
        with self._lock:
            state = self._get_or_create(run_id)
            if epoch is not None:
                if epoch < state.epoch:
                    return False
                if epoch > state.epoch:
                    self._advance_epoch_locked(state, epoch)
            already = state.pause_requested
            state.pause_requested = True
            events = list(state.pause_events)

        for loop, ev in events:
            if not loop.is_closed():
                loop.call_soon_threadsafe(ev.set)

        return not already

    def clear_pause(self, run_id: str) -> None:
        with self._lock:
            state = self._runs.get(run_id)
            if state is not None:
                state.pause_requested = False
                state.pause_events.clear()

    def request_cancel(self, run_id: str, *, epoch: Optional[int] = None) -> bool:
        """Signal cooperative cancellation and cancel every tracked in-process task."""
        with self._lock:
            state = self._get_or_create(run_id)
            if epoch is not None:
                if epoch < state.epoch:
                    return False
                if epoch > state.epoch:
                    self._advance_epoch_locked(state, epoch)
            already = state.cancel_requested
            state.cancel_requested = True
            events = list(state.cancel_events)
            tasks = list(state.tasks)

        for loop, ev in events:
            if not loop.is_closed():
                loop.call_soon_threadsafe(ev.set)

        for loop, task in tasks:
            if not loop.is_closed() and not task.done():
                loop.call_soon_threadsafe(task.cancel)

        return not already

    def reset_for_resume(self, run_id: str, *, epoch: Optional[int] = None) -> int:
        """Clear stale pause/cancel state and bump generation epoch atomically on Resume."""
        with self._lock:
            state = self._get_or_create(run_id)
            next_epoch = max(state.epoch + 1, epoch) if epoch is not None else (state.epoch + 1)
            state.epoch = next_epoch
            state.cancel_requested = False
            state.pause_requested = False
            state.cancel_events.clear()
            state.pause_events.clear()
            state.tasks.clear()
            return state.epoch

    def subscribe(self, run_id: str) -> asyncio.Queue[Dict[str, Any]]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[Dict[str, Any]] = asyncio.Queue(maxsize=32)
        with self._lock:
            state = self._get_or_create(run_id)
            state.subscribers.add((loop, q))
        return q

    def unsubscribe(self, run_id: str, q: asyncio.Queue[Dict[str, Any]]) -> None:
        with self._lock:
            state = self._runs.get(run_id)
            if state is not None:
                state.subscribers = {(lp, sub) for lp, sub in state.subscribers if sub is not q}

    def publish(self, run_id: str, payload: Dict[str, Any]) -> None:
        with self._lock:
            state = self._runs.get(run_id)
            if state is None:
                return
            subscribers = list(state.subscribers)

        for loop, q in subscribers:
            if loop.is_closed():
                continue

            def _put(queue: asyncio.Queue[Dict[str, Any]] = q, item: Dict[str, Any] = payload) -> None:
                if queue.full():
                    try:
                        queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    queue.put_nowait(item)
                except asyncio.QueueFull:
                    pass

            loop.call_soon_threadsafe(_put)

    def clear_cancel(self, run_id: str, *, epoch: Optional[int] = None) -> int:
        """Reset pause/cancellation flags when a run is explicitly resumed."""
        return self.reset_for_resume(run_id, epoch=epoch)

    def cleanup_run(self, run_id: str, *, epoch: Optional[int] = None) -> None:
        with self._lock:
            state = self._runs.get(run_id)
            if state is not None:
                if epoch is not None and state.epoch != epoch:
                    return
                state.cancel_requested = False
                state.pause_requested = False
                state.cancel_events.clear()
                state.pause_events.clear()
                state.tasks.clear()
                if not state.subscribers:
                    self._runs.pop(run_id, None)


run_control = RunControlRegistry()
