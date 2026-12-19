"""Automated RAG Evaluation Harness and Strategy Benchmark Runner.

Orchestrates running golden evaluation datasets through different retrieval strategies
(Dense, BM25, Hybrid, Hybrid+Rerank), computing the RAG Triad of metrics, aggregating
performance across test cases, and generating comparative markdown reports.
"""

import asyncio
from datetime import datetime, timezone
import logging
import time
from typing import Awaitable, Callable, Dict, List, Optional
import uuid

from app.evaluation.dataset import get_golden_samples
from app.evaluation.metrics import RAGMetricsEvaluator
from app.evaluation.progress import (
    aggregate_strategy_summaries,
    canonical_lifecycle_state,
    compute_progress_snapshot,
    run_control,
)
from app.core.config import get_settings
from app.generation.groq_client import GroqLLMClient, get_groq_cooldown_remaining
from app.intelligence.graph import RAGWorkflowOrchestrator
from app.retrieval.hybrid import HybridRetriever
from app.schemas.evaluation import (
    BenchmarkRunRequest,
    BenchmarkRunResponse,
    GoldenSample,
    SampleEvaluationResult,
    StrategyBenchmarkSummary,
)

logger = logging.getLogger(__name__)


async def _await_with_cancel(
    coro: Awaitable[object],
    cancel_event: Optional[asyncio.Event],
):
    """Await a coroutine while cooperatively cancelling immediately if cancel_event sets."""
    if cancel_event is None:
        return await coro
    if cancel_event.is_set():
        close = getattr(coro, "close", None)
        if close:
            close()
        raise asyncio.CancelledError()

    coro_task = asyncio.ensure_future(coro)
    wait_task = asyncio.create_task(cancel_event.wait())
    try:
        done, _ = await asyncio.wait(
            {coro_task, wait_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if coro_task in done:
            return await coro_task
        coro_task.cancel()
        await asyncio.gather(coro_task, return_exceptions=True)
        raise asyncio.CancelledError()
    except asyncio.CancelledError:
        if not coro_task.done():
            coro_task.cancel()
            await asyncio.gather(coro_task, return_exceptions=True)
        raise
    finally:
        if not wait_task.done():
            wait_task.cancel()
            await asyncio.gather(wait_task, return_exceptions=True)


class RAGEvaluator:
    """Executes automated evaluation benchmarks across retrieval and chunking strategies."""

    def __init__(
        self,
        orchestrator: RAGWorkflowOrchestrator,
        retriever: HybridRetriever,
        metrics_evaluator: Optional[RAGMetricsEvaluator] = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.retriever = retriever
        self.metrics = metrics_evaluator or RAGMetricsEvaluator()
        judge_client = getattr(self.metrics, "llm", None)
        is_nemotron = getattr(judge_client, "provider_name", None) == "nvidia"
        is_isolated_groq = isinstance(judge_client, GroqLLMClient)
        self._is_nemotron = is_nemotron
        self.generation_llm = judge_client if (is_nemotron or is_isolated_groq) else None
        self.evaluation_provider_name = "Nemotron" if is_nemotron else "Groq"

    async def run_benchmark(
        self,
        request: BenchmarkRunRequest,
        user_id: str = "default",
        workspace_id: Optional[str] = None,
        custom_samples: Optional[List[GoldenSample]] = None,
        completed_results: Optional[Dict[str, SampleEvaluationResult]] = None,
        on_case_update: Optional[Callable[[str, str, Optional[SampleEvaluationResult], Optional[str], str], Awaitable[None]]] = None,
        on_case_claim: Optional[Callable[[str, str, str], Awaitable[bool]]] = None,
        cancel_event: Optional[asyncio.Event] = None,
        pause_event: Optional[asyncio.Event] = None,
        run_id: Optional[str] = None,
        run_epoch: Optional[int] = None,
    ) -> BenchmarkRunResponse:
        """Run full evaluation suite across requested strategies."""
        samples = custom_samples if custom_samples is not None else get_golden_samples(request.sample_ids)
        benchmark_id = f"bench-{str(uuid.uuid4())[:8]}"
        timestamp = datetime.now(timezone.utc).isoformat()

        if not samples:
            raise ValueError("The selected evaluation dataset contains no samples.")
        if not request.strategies:
            raise ValueError("Select at least one retrieval strategy to evaluate.")

        settings = get_settings()
        max_concurrency = (
            getattr(settings, "NVIDIA_EVALUATION_MAX_CONCURRENCY", settings.EVALUATION_MAX_CONCURRENCY)
            if self.generation_llm
            else settings.EVALUATION_MAX_CONCURRENCY
        )
        # Nemotron cases are network-bound and each case makes separate generation
        # and judging requests. Keep a small provider-specific cap to overlap latency
        # without increasing Groq traffic or changing evaluation semantics.
        concurrency = asyncio.Semaphore(max_concurrency)
        completed_results = completed_results or {}
        failures: List[dict[str, str]] = []
        case_stages: dict[str, str] = {}
        case_statuses_local: dict[str, dict[str, str]] = {
            k: {"status": "completed"} for k in completed_results.keys()
        }
        started_at = datetime.now(timezone.utc)

        def is_cancelled() -> bool:
            return bool(
                (cancel_event is not None and cancel_event.is_set())
                or (run_id is not None and run_control.is_cancelled(run_id, epoch=run_epoch))
            )

        def is_paused() -> bool:
            return bool(
                (pause_event is not None and pause_event.is_set())
                or (run_id is not None and run_control.is_pause_requested(run_id, epoch=run_epoch))
            )

        max_retries = (
            int(request.max_retries)
            if getattr(request, "max_retries", None) is not None
            else int(getattr(settings, "EVALUATION_CASE_MAX_RETRIES", 2) or 0)
        )
        rate_limit_retries = max(
            max_retries,
            int(getattr(settings, "EVALUATION_RATE_LIMIT_RETRIES", 2) or 0),
        )
        stall_threshold = float(getattr(settings, "EVALUATION_STALL_THRESHOLD_SECONDS", 120.0) or 120.0)

        async def update_case(case_key: str, status: str, result: Optional[SampleEvaluationResult], error: Optional[str], stage: str) -> None:
            case_stages[case_key] = stage
            now_dt = datetime.now(timezone.utc)
            prev_entry = dict(case_statuses_local.get(case_key) or {})
            entry: Dict[str, object] = {
                **prev_entry,
                "status": status,
                "stage": stage,
                "updated_at": now_dt.isoformat(),
            }
            if status == "completed" and result is not None:
                entry["completed_at"] = now_dt.isoformat()
                entry["execution_duration_ms"] = result.latency_ms
                entry["completed_active_ms"] = round((now_dt - started_at).total_seconds() * 1000.0, 2)
            elif error:
                entry["error"] = error
            case_statuses_local[case_key] = entry  # type: ignore[assignment]
            if on_case_update:
                await on_case_update(case_key, status, result, error, stage)

        async def evaluate_sample(strat: str, sample: GoldenSample) -> Optional[SampleEvaluationResult]:
            case_key = f"{strat}:{sample.id}"
            if case_key in completed_results:
                return completed_results[case_key]
            if is_cancelled():
                await update_case(case_key, "cancelled", None, "Cancelled", "Cancelled")
                raise asyncio.CancelledError()
            if is_paused():
                return None
            claimed_case = False
            if on_case_claim is not None:
                claimed = await on_case_claim(case_key, strat, sample.id)
                if not claimed:
                    return None
                claimed_case = True
            async with concurrency:
                if is_cancelled():
                    await update_case(case_key, "cancelled", None, "Cancelled", "Cancelled")
                    raise asyncio.CancelledError()
                if is_paused():
                    if claimed_case:
                        await update_case(
                            case_key,
                            "pending",
                            None,
                            None,
                            "Paused at checkpoint",
                        )
                    return None
                effective_eval_km = getattr(request, "knowledge_mode", None)
                graph_input = {
                    "query": sample.question,
                    "conversation_id": f"eval-{benchmark_id}-{strat}-{sample.id}",
                    "strategy": strat,
                    "query_mode": "direct",
                    "top_k": request.top_k,
                    "user_id": user_id,
                    "workspace_id": workspace_id,
                    "has_user_documents": bool(workspace_id),
                    "force_rag": True if effective_eval_km in (None, "strict_document") else False,
                    "knowledge_mode": effective_eval_km or "strict_document",
                    "skip_follow_up_generation": True,
                    "score_threshold": None,
                    "enable_guardrails": True,
                    "history": [],
                }
                if self.generation_llm:
                    graph_input["generation_llm"] = self.generation_llm

                max_case_attempts = max(max_retries, rate_limit_retries) + 1
                for attempt in range(1, max_case_attempts + 1):
                    if is_cancelled():
                        await update_case(case_key, "cancelled", None, "Cancelled", "Cancelled")
                        raise asyncio.CancelledError()
                    if is_paused():
                        if claimed_case:
                            await update_case(
                                case_key,
                                "pending",
                                None,
                                None,
                                "Paused at checkpoint",
                            )
                        return None
                    t0 = time.perf_counter()
                    case_completed = False
                    logger.info(
                        "Evaluation case execution started",
                        extra={
                            "evaluation_run_id": run_id or benchmark_id,
                            "case_id": sample.id,
                            "strategy_id": strat,
                            "attempt_count": attempt,
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        },
                    )
                    try:
                        generation_stage = "Retrieving and generating answer"
                        if self._is_nemotron:
                            generation_stage = "Retrieving and generating answer with Nemotron"
                        await update_case(case_key, "running", None, None, generation_stage)
                        state_result = await _await_with_cancel(
                            self.orchestrator.ainvoke(graph_input),
                            cancel_event,
                        )
                        if is_cancelled():
                            raise asyncio.CancelledError()
                        latency = (time.perf_counter() - t0) * 1000.0
                        generated_answer = state_result.get("answer", "")
                        sources = state_result.get("retrieved_chunks", [])
                        contexts = [source.text for source in sources]
                        guard_report = state_result.get("guardrail_report")
                        resp_mode = getattr(guard_report, "response_mode", None)

                        faithfulness_stage = "Evaluating faithfulness"
                        if self._is_nemotron:
                            faithfulness_stage = "Evaluating faithfulness with Nemotron"
                        await update_case(case_key, "running", None, None, faithfulness_stage)
                        faith_kwargs: Dict[str, Any] = {
                            "question": sample.question,
                            "answer": generated_answer,
                            "contexts": contexts,
                            "threshold": request.faithfulness_threshold,
                        }
                        if resp_mode is not None:
                            faith_kwargs["response_mode"] = resp_mode
                        if getattr(sample, "expect_abstention", False):
                            faith_kwargs["expect_abstention"] = True
                        faith_score = await _await_with_cancel(
                            self.metrics.evaluate_faithfulness_async(**faith_kwargs),
                            cancel_event,
                        )
                        if is_cancelled():
                            raise asyncio.CancelledError()
                        def calculate_embedding_metrics():
                            guard_report_local = state_result.get("guardrail_report")
                            resp_mode_local = getattr(guard_report_local, "response_mode", None)
                            faith = faith_score
                            rel = self.metrics.evaluate_answer_relevance(
                                question=sample.question,
                                answer=generated_answer,
                                threshold=request.relevance_threshold,
                            )
                            prec = self.metrics.evaluate_context_precision(
                                question=sample.question,
                                ground_truth=sample.ground_truth,
                                contexts=contexts,
                                threshold=request.precision_threshold,
                            )
                            rec = self.metrics.evaluate_context_recall(
                                ground_truth=sample.ground_truth,
                                contexts=contexts,
                                threshold=request.recall_threshold,
                            )
                            sim = self.metrics.evaluate_semantic_similarity(
                                generated_answer=generated_answer,
                                ground_truth=sample.ground_truth,
                            )
                            cit_fn = getattr(self.metrics, "evaluate_citation_accuracy", None)
                            abs_fn = getattr(self.metrics, "evaluate_abstention_accuracy", None)
                            num_fn = getattr(self.metrics, "evaluate_numerical_accuracy", None)
                            outcome_fn = getattr(self.metrics, "classify_response_outcome", None)
                            cit = cit_fn(answer=generated_answer, retrieved_chunks=sources, response_mode=resp_mode_local) if cit_fn else None
                            abstain = (
                                abs_fn(
                                    answer=generated_answer,
                                    response_mode=resp_mode_local,
                                    expect_abstention=getattr(sample, "expect_abstention", False),
                                    knowledge_mode=effective_eval_km or "strict_document",
                                )
                                if abs_fn
                                else None
                            )
                            num = num_fn(answer=generated_answer, ground_truth=sample.ground_truth, contexts=contexts) if num_fn else None
                            outcome = (
                                outcome_fn(
                                    response_mode=resp_mode_local,
                                    faithfulness_score=faith.score,
                                    citation_score=cit.score if cit is not None else None,
                                    abstention_score=abstain.score if abstain is not None else None,
                                    faithfulness_threshold=request.faithfulness_threshold,
                                )
                                if outcome_fn
                                else None
                            )
                            return faith, rel, prec, rec, sim, cit, abstain, num, resp_mode_local, outcome

                        faith_score, relevance_score, precision_score, recall_score, sim_score, citation_score, abstention_score, numerical_score, resp_mode, eval_outcome = await asyncio.to_thread(
                            calculate_embedding_metrics
                        )
                        details = [faith_score, relevance_score, precision_score, recall_score, sim_score]
                        for extra in (citation_score, abstention_score, numerical_score):
                            if extra is not None:
                                details.append(extra)
                        total_case_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        result = SampleEvaluationResult(
                            sample_id=sample.id,
                            question=sample.question,
                            ground_truth=sample.ground_truth,
                            generated_answer=generated_answer,
                            retrieved_contexts=contexts,
                            retrieval_strategy=strat,
                            latency_ms=round(latency, 2),
                            faithfulness=faith_score.score,
                            answer_relevance=relevance_score.score,
                            context_precision=precision_score.score,
                            context_recall=recall_score.score,
                            semantic_similarity=sim_score.score,
                            citation_accuracy=citation_score.score if citation_score is not None else None,
                            abstention_accuracy=abstention_score.score if abstention_score is not None else None,
                            numerical_accuracy=numerical_score.score if numerical_score is not None else None,
                            response_mode=resp_mode,
                            knowledge_mode=effective_eval_km or "strict_document",
                            evaluation_outcome=eval_outcome,
                            metric_details=details,
                        )
                        case_completed = True
                        await update_case(case_key, "completed", result, None, "Completed")
                        logger.info(
                            "Evaluation case completed",
                            extra={
                                "evaluation_run_id": run_id or benchmark_id,
                                "case_id": sample.id,
                                "strategy_id": strat,
                                "attempt_count": attempt,
                                "execution_duration_ms": total_case_ms,
                                "timestamp": datetime.now(timezone.utc).isoformat(),
                            },
                        )
                        if total_case_ms >= 30_000.0:
                            logger.warning(
                                "Slow evaluation LLM case detected",
                                extra={
                                    "evaluation_run_id": run_id or benchmark_id,
                                    "case_id": sample.id,
                                    "strategy_id": strat,
                                    "execution_duration_ms": total_case_ms,
                                },
                            )
                        return result
                    except asyncio.CancelledError:
                        if not case_completed:
                            try:
                                if is_cancelled():
                                    await update_case(case_key, "cancelled", None, "Cancelled", "Cancelled")
                                elif is_paused():
                                    await update_case(case_key, "pending", None, None, "Paused at checkpoint")
                                else:
                                    await update_case(case_key, "pending", None, None, "Recovered after worker interruption")
                            except asyncio.CancelledError:
                                pass
                        raise
                    except Exception as exc:
                        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        error = getattr(exc, "message", None) or type(exc).__name__
                        is_rate_limit = any(
                            token in str(error).lower()
                            for token in ("rate limit", "rate_limit", "429", "too many requests")
                        )
                        if is_rate_limit:
                            if attempt <= rate_limit_retries and not is_cancelled() and not is_paused():
                                backoff_sec = min(12.0, 0.5 * (2 ** (attempt - 1)))
                                logger.warning(
                                    "Evaluation case transient rate limit; retrying with backoff",
                                    extra={
                                        "evaluation_run_id": run_id or benchmark_id,
                                        "case_id": sample.id,
                                        "strategy_id": strat,
                                        "attempt_count": attempt,
                                        "backoff_seconds": backoff_sec,
                                        "execution_duration_ms": elapsed_ms,
                                    },
                                )
                                await _await_with_cancel(asyncio.sleep(backoff_sec), cancel_event)
                                continue
                            provider = "NVIDIA Nemotron" if self.generation_llm else "Groq"
                            error = f"{provider} rate limit persisted after retries for case {sample.id}."
                            failures.append({"case_id": sample.id, "strategy": strat, "error": error[:500]})
                            await update_case(case_key, "failed", None, error[:500], "Failed")
                            logger.warning(
                                "Evaluation case failed due to provider rate limit; continuing remaining cases",
                                extra={
                                    "evaluation_run_id": run_id or benchmark_id,
                                    "case_id": sample.id,
                                    "strategy_id": strat,
                                    "attempt_count": attempt,
                                    "execution_duration_ms": elapsed_ms,
                                },
                            )
                            return None

                        if attempt <= max_retries and not is_cancelled() and not is_paused():
                            logger.warning(
                                "Evaluation case retry scheduled",
                                extra={
                                    "evaluation_run_id": run_id or benchmark_id,
                                    "case_id": sample.id,
                                    "strategy_id": strat,
                                    "attempt_count": attempt,
                                    "execution_duration_ms": elapsed_ms,
                                    "error": error[:200],
                                },
                            )
                            await asyncio.sleep(min(1.5, 0.1 * (2 ** (attempt - 1))))
                            continue

                        logger.exception(
                            "Evaluation case failed",
                            extra={
                                "evaluation_run_id": run_id or benchmark_id,
                                "case_id": sample.id,
                                "strategy_id": strat,
                                "attempt_count": attempt,
                                "execution_duration_ms": elapsed_ms,
                            },
                        )
                        failures.append({"case_id": sample.id, "strategy": strat, "error": error[:500]})
                        await update_case(case_key, "failed", None, error[:500], "Failed")
                        return None
                return None

        pending_cases: List[tuple[str, GoldenSample]] = []
        scheduled_keys: set[str] = set()
        for strat in request.strategies:
            for sample in samples:
                ck = f"{strat}:{sample.id}"
                if ck in completed_results or ck in scheduled_keys:
                    continue
                scheduled_keys.add(ck)
                pending_cases.append((strat, sample))

        logger.info(
            "Evaluation cases scheduled",
            extra={
                "evaluation_run_id": run_id or benchmark_id,
                "scheduled_count": len(pending_cases),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )

        case_queue: asyncio.Queue[tuple[str, GoldenSample]] = asyncio.Queue()
        claimed_keys: set[str] = set()
        for case in pending_cases:
            case_queue.put_nowait(case)

        async def execute_with_heartbeat(strat: str, sample: GoldenSample) -> Optional[SampleEvaluationResult]:
            case_key = f"{strat}:{sample.id}"
            started = time.monotonic()
            stop_heartbeat = asyncio.Event()

            async def heartbeat() -> None:
                while not stop_heartbeat.is_set():
                    try:
                        await asyncio.wait_for(stop_heartbeat.wait(), timeout=settings.EVALUATION_HEARTBEAT_INTERVAL_SECONDS)
                        return
                    except asyncio.TimeoutError:
                        elapsed = int(time.monotonic() - started)
                        stage = case_stages.get(case_key, "Waiting for worker").split(" · active ")[0]
                        provider_wait = (
                            get_groq_cooldown_remaining(workload="evaluation")
                            if self.evaluation_provider_name == "Groq"
                            else 0
                        )
                        if provider_wait >= 1:
                            stage = f"Waiting for Groq rate limit reset · {int(provider_wait)}s"
                        await update_case(case_key, "running", None, None, f"{stage} · active {elapsed}s")

            heartbeat_task = asyncio.create_task(heartbeat())
            try:
                provider_wait_extra = (
                    getattr(settings, "EVALUATION_PROVIDER_WAIT_TIMEOUT_SECONDS", 0.0)
                    if self.evaluation_provider_name == "Groq"
                    else 0.0
                )
                return await asyncio.wait_for(
                    evaluate_sample(strat, sample),
                    timeout=settings.EVALUATION_CASE_TIMEOUT_SECONDS + provider_wait_extra,
                )
            except asyncio.TimeoutError:
                error = f"Case exceeded the {int(settings.EVALUATION_CASE_TIMEOUT_SECONDS)} second execution timeout."
                failures.append({"case_id": sample.id, "strategy": strat, "error": error})
                await update_case(case_key, "failed", None, error, "Timed out")
                return None
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                error_msg = getattr(exc, "message", None) or str(exc) or type(exc).__name__
                failures.append({"case_id": sample.id, "strategy": strat, "error": error_msg[:500]})
                await update_case(case_key, "failed", None, error_msg[:500], "Failed")
                return None
            finally:
                stop_heartbeat.set()
                heartbeat_task.cancel()
                await asyncio.gather(heartbeat_task, return_exceptions=True)

        async def worker() -> List[Optional[SampleEvaluationResult]]:
            completed: List[Optional[SampleEvaluationResult]] = []
            while True:
                if is_paused() or is_cancelled():
                    return completed
                try:
                    strat, sample = case_queue.get_nowait()
                except asyncio.QueueEmpty:
                    return completed
                ck = f"{strat}:{sample.id}"
                if ck in claimed_keys or ck in completed_results:
                    case_queue.task_done()
                    continue
                claimed_keys.add(ck)
                try:
                    completed.append(await execute_with_heartbeat(strat, sample))
                finally:
                    case_queue.task_done()

        worker_count = min(max_concurrency, len(pending_cases)) if pending_cases else 0
        worker_tasks = [asyncio.create_task(worker()) for _ in range(worker_count)]
        if run_id:
            for wt in worker_tasks:
                run_control.attach_task(run_id, wt)
        try:
            worker_results = await asyncio.gather(*worker_tasks) if worker_tasks else []
        except asyncio.CancelledError:
            for wt in worker_tasks:
                if not wt.done():
                    wt.cancel()
            await asyncio.gather(*worker_tasks, return_exceptions=True)
            raise
        finally:
            if run_id:
                for wt in worker_tasks:
                    run_control.detach_task(run_id, wt)
            for wt in worker_tasks:
                if not wt.done():
                    wt.cancel()

        evaluations = [result for group in worker_results for result in group]
        dedup_results: Dict[str, SampleEvaluationResult] = dict(completed_results)
        for result in evaluations:
            if result is not None:
                dedup_results[f"{result.retrieval_strategy}:{result.sample_id}"] = result
        all_sample_results = list(dedup_results.values())
        failed_keys = {f"{item['strategy']}:{item['case_id']}" for item in failures} - set(dedup_results.keys())
        failures = [item for item in failures if f"{item['strategy']}:{item['case_id']}" in failed_keys]
        total_expected = len(request.strategies) * len(samples)
        if is_cancelled():
            final_status = "cancelled"
        elif is_paused() and len(all_sample_results) < total_expected:
            final_status = "paused"
        elif not failures and len(dedup_results) >= total_expected:
            final_status = "completed"
        elif all_sample_results:
            final_status = "partially_completed"
        else:
            final_status = "failed"
        now_utc = datetime.now(timezone.utc)
        progress_snapshot = compute_progress_snapshot(
            run_id=run_id or benchmark_id,
            run_status=final_status,
            strategies=request.strategies,
            sample_ids=[s.id for s in samples],
            case_statuses=case_statuses_local,
            persisted_result_keys=set(dedup_results.keys()),
            started_at=started_at,
            paused_at=now_utc if final_status == "paused" else None,
            completed_at=now_utc if final_status != "paused" else None,
            stall_threshold_seconds=stall_threshold,
            now=now_utc,
        )
        strategy_summaries = aggregate_strategy_summaries(
            request.strategies,
            all_sample_results,
            request,
            strategy_progress=progress_snapshot.get("strategy_progress"),
            is_partial=(final_status != "completed"),
        )

        # Pick top strategy by overall composite RAG score
        recommended = strategy_summaries[0].strategy_name if strategy_summaries else ""

        # Generate renderable Markdown table
        markdown_table = self._build_markdown_summary(strategy_summaries)

        return BenchmarkRunResponse(
            benchmark_id=benchmark_id,
            timestamp=timestamp,
            total_test_samples=len(samples),
            strategy_summaries=strategy_summaries,
            detailed_results=all_sample_results,
            recommended_strategy=recommended,
            summary_markdown_table=markdown_table,
            status=final_status,
            lifecycle_state=canonical_lifecycle_state(final_status),
            is_partial=(final_status != "completed"),
            started_at=started_at.isoformat(),
            paused_at=now_utc.isoformat() if final_status == "paused" else None,
            completed_at=now_utc.isoformat() if final_status != "paused" else None,
            active_execution_seconds=float(progress_snapshot.get("active_execution_seconds") or 0.0),
            paused_duration_seconds=float(progress_snapshot.get("paused_duration_seconds") or 0.0),
            wall_clock_seconds=float(progress_snapshot.get("wall_clock_seconds") or 0.0),
            last_updated=progress_snapshot["last_updated"],
            failed_cases=failures,
            progress=progress_snapshot,
        )

    def _build_markdown_summary(self, summaries: List[StrategyBenchmarkSummary]) -> str:
        """Construct presentation Markdown table."""
        lines = [
            "| Strategy | Faithfulness | Relevance | Context Precision | Context Recall | Semantic Sim | Overall RAG Score | Latency (ms) | Pass Rate |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for s in summaries:
            star = " 🏆" if s == summaries[0] else ""
            lines.append(
                f"| **{s.strategy_name}{star}** | {s.mean_faithfulness:.3f} | {s.mean_answer_relevance:.3f} | "
                f"{s.mean_context_precision:.3f} | {s.mean_context_recall:.3f} | {s.mean_semantic_similarity:.3f} | "
                f"**{s.overall_rag_score:.3f}** | {s.mean_latency_ms:.1f}ms | {s.pass_rate * 100:.1f}% |"
            )
        return "\n".join(lines)
