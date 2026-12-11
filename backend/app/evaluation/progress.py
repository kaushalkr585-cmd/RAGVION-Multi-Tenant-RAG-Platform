"""Evaluation Progress Tracking, Partial Summary Aggregation, and Cooperative Cancellation."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
from threading import Lock
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from app.schemas.evaluation import (
    BenchmarkRunRequest,
    GoldenSample,
    SampleEvaluationResult,
    StrategyBenchmarkSummary,
)

logger = logging.getLogger(__name__)

TERMINAL_CASE_STATUSES = frozenset({"completed", "failed", "skipped", "cancelled"})
ACTIVE_RUN_STATUSES = frozenset({"queued", "running", "cancellation_requested"})
TERMINAL_RUN_STATUSES = frozenset({"completed", "partially_completed", "failed", "cancelled"})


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


def compute_progress_snapshot(
    *,
    run_id: str,
    run_status: str,
    strategies: Sequence[str],
    sample_ids: Sequence[str],
    case_statuses: Dict[str, Dict[str, Any]],
    started_at: Optional[Any] = None,
    completed_at: Optional[Any] = None,
    cancelled_at: Optional[Any] = None,
    stage: Optional[str] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Compute exact, retry-safe progress counters, ETA, and per-strategy breakdown."""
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

    for key in valid_keys:
        entry = case_statuses.get(key) or {}
        st = entry.get("status", "pending")
        if st == "completed":
            completed_cases += 1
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
    pending_cases = max(0, total_cases - terminal_cases - running_cases)
    progress_percentage = (
        round((terminal_cases / total_cases) * 100.0, 1) if total_cases > 0 else 0.0
    )

    started_dt = _parse_iso(started_at)
    end_dt = _parse_iso(completed_at) or _parse_iso(cancelled_at)
    if started_dt is not None:
        ref_dt = end_dt if (end_dt is not None and run_status in TERMINAL_RUN_STATUSES) else now_dt
        elapsed_seconds = max(0.0, round((ref_dt - started_dt).total_seconds(), 1))
    else:
        elapsed_seconds = 0.0

    remaining_work = pending_cases + running_cases
    if run_status in TERMINAL_RUN_STATUSES or (total_cases > 0 and remaining_work == 0):
        estimated_remaining_seconds: Optional[float] = 0.0
    elif terminal_cases > 0 and remaining_work > 0 and elapsed_seconds > 0.0:
        rate_per_case = elapsed_seconds / terminal_cases
        estimated_remaining_seconds = max(0.0, round(rate_per_case * remaining_work, 1))
    else:
        estimated_remaining_seconds = None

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
            st = (case_statuses.get(f"{strat}:{sid}") or {}).get("status", "pending")
            if st == "completed":
                s_comp += 1
            elif st == "failed":
                s_fail += 1
            elif st == "skipped":
                s_skip += 1
            elif st == "cancelled":
                s_canc += 1
            elif st == "running":
                s_run += 1

        s_term = s_comp + s_fail + s_skip + s_canc
        s_pend = max(0, num_samples - s_term - s_run)
        s_pct = round((s_term / num_samples) * 100.0, 1) if num_samples > 0 else 0.0

        if s_run > 0:
            s_status = "running"
            active_strategies.append(strat)
        elif num_samples > 0 and s_term >= num_samples:
            if s_canc > 0 and run_status in {"cancelled", "cancellation_requested"}:
                s_status = "cancelled"
            elif s_canc == num_samples:
                s_status = "cancelled"
            elif s_fail > 0 and s_comp == 0:
                s_status = "failed"
            else:
                s_status = "completed"
        elif run_status == "cancelled":
            s_status = "cancelled"
        elif s_term > 0:
            s_status = "running" if run_status == "running" else ("cancelled" if run_status == "cancellation_requested" else "queued")
        else:
            s_status = "cancelled" if run_status == "cancelled" else "queued"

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
        if run_status == "cancellation_requested":
            resolved_stage = "Cancelling evaluation..."
        elif run_status == "cancelled":
            resolved_stage = "Cancelled"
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
        "estimated_remaining_seconds": estimated_remaining_seconds,
        "estimated_remaining_time": format_duration_clock(estimated_remaining_seconds),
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
        self.cancel_requested: bool = False
        self.cancel_events: Set[Tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()
        self.tasks: Set[Tuple[asyncio.AbstractEventLoop, asyncio.Task[Any]]] = set()
        self.subscribers: Set[Tuple[asyncio.AbstractEventLoop, asyncio.Queue[Dict[str, Any]]]] = set()


class RunControlRegistry:
    """Thread-safe cooperative cancellation and real-time progress pub-sub registry."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._runs: Dict[str, _RunControlState] = {}

    def _get_or_create(self, run_id: str) -> _RunControlState:
        state = self._runs.get(run_id)
        if state is None:
            state = _RunControlState()
            self._runs[run_id] = state
        return state

    def register_run(self, run_id: str) -> asyncio.Event:
        """Create/attach an asyncio.Event for the current event loop and return it."""
        loop = asyncio.get_running_loop()
        event = asyncio.Event()
        with self._lock:
            state = self._get_or_create(run_id)
            if state.cancel_requested:
                event.set()
            state.cancel_events.add((loop, event))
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

    def is_cancelled(self, run_id: str) -> bool:
        with self._lock:
            state = self._runs.get(run_id)
            return bool(state and state.cancel_requested)

    def request_cancel(self, run_id: str) -> bool:
        """Signal cooperative cancellation and cancel every tracked in-process task."""
        with self._lock:
            state = self._get_or_create(run_id)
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

    def clear_cancel(self, run_id: str) -> None:
        """Reset cancellation state when a run is explicitly resumed."""
        with self._lock:
            state = self._runs.get(run_id)
            if state is not None:
                state.cancel_requested = False
                state.cancel_events.clear()
                state.tasks.clear()

    def cleanup_run(self, run_id: str) -> None:
        with self._lock:
            state = self._runs.get(run_id)
            if state is not None:
                state.cancel_events.clear()
                state.tasks.clear()
                if not state.subscribers:
                    self._runs.pop(run_id, None)


run_control = RunControlRegistry()
