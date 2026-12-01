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
from app.core.config import get_settings
from app.generation.groq_client import get_groq_cooldown_remaining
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
        self.generation_llm = judge_client if getattr(judge_client, "provider_name", None) == "nvidia" else None
        self.evaluation_provider_name = "Nemotron" if self.generation_llm else "Groq"

    async def run_benchmark(
        self,
        request: BenchmarkRunRequest,
        user_id: str = "default",
        workspace_id: Optional[str] = None,
        custom_samples: Optional[List[GoldenSample]] = None,
        completed_results: Optional[Dict[str, SampleEvaluationResult]] = None,
        on_case_update: Optional[Callable[[str, str, Optional[SampleEvaluationResult], Optional[str], str], Awaitable[None]]] = None,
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
        pause_for_rate_limit = asyncio.Event()

        async def update_case(case_key: str, status: str, result: Optional[SampleEvaluationResult], error: Optional[str], stage: str) -> None:
            case_stages[case_key] = stage
            if on_case_update:
                await on_case_update(case_key, status, result, error, stage)

        async def evaluate_sample(strat: str, sample: GoldenSample) -> Optional[SampleEvaluationResult]:
            case_key = f"{strat}:{sample.id}"
            if case_key in completed_results:
                return completed_results[case_key]
            async with concurrency:
                t0 = time.perf_counter()
                graph_input = {
                    "query": sample.question,
                    "conversation_id": f"eval-{benchmark_id}-{strat}-{sample.id}",
                    "strategy": strat,
                    "query_mode": "direct",
                    "top_k": request.top_k,
                    "user_id": user_id,
                    "workspace_id": workspace_id,
                    "has_user_documents": bool(workspace_id),
                    "force_rag": True,
                    "skip_follow_up_generation": True,
                    "score_threshold": None,
                    "enable_guardrails": True,
                    "history": [],
                }
                if self.generation_llm:
                    graph_input["generation_llm"] = self.generation_llm
                try:
                    generation_stage = "Retrieving and generating answer"
                    if self.generation_llm:
                        generation_stage = "Retrieving and generating answer with Nemotron"
                    await update_case(case_key, "running", None, None, generation_stage)
                    state_result = await self.orchestrator.ainvoke(graph_input)
                    latency = (time.perf_counter() - t0) * 1000.0
                    generated_answer = state_result.get("answer", "")
                    sources = state_result.get("retrieved_chunks", [])
                    contexts = [source.text for source in sources]

                    faithfulness_stage = "Evaluating faithfulness"
                    if self.generation_llm:
                        faithfulness_stage = "Evaluating faithfulness with Nemotron"
                    await update_case(case_key, "running", None, None, faithfulness_stage)
                    faith_score = await self.metrics.evaluate_faithfulness_async(
                        question=sample.question,
                        answer=generated_answer,
                        contexts=contexts,
                        threshold=request.faithfulness_threshold,
                    )
                    def calculate_embedding_metrics():
                        return (
                            self.metrics.evaluate_answer_relevance(
                                question=sample.question,
                                answer=generated_answer,
                                threshold=request.relevance_threshold,
                            ),
                            self.metrics.evaluate_context_precision(
                                question=sample.question,
                                ground_truth=sample.ground_truth,
                                contexts=contexts,
                                threshold=request.precision_threshold,
                            ),
                            self.metrics.evaluate_context_recall(
                                ground_truth=sample.ground_truth,
                                contexts=contexts,
                                threshold=request.recall_threshold,
                            ),
                            self.metrics.evaluate_semantic_similarity(
                                generated_answer=generated_answer,
                                ground_truth=sample.ground_truth,
                            ),
                        )

                    relevance_score, precision_score, recall_score, sim_score = await asyncio.to_thread(
                        calculate_embedding_metrics
                    )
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
                        metric_details=[faith_score, relevance_score, precision_score, recall_score, sim_score],
                    )
                    await update_case(case_key, "completed", result, None, "Completed")
                    return result
                except asyncio.CancelledError:
                    await update_case(case_key, "cancelled", None, "Cancelled", "Cancelled")
                    raise
                except Exception as exc:
                    logger.exception("Evaluation sample %s failed under strategy %s", sample.id, strat)
                    error = getattr(exc, "message", None) or type(exc).__name__
                    if any(token in str(error).lower() for token in ("rate limit", "rate_limit", "429", "too many requests")):
                        pause_for_rate_limit.set()
                        provider = "NVIDIA Nemotron" if self.generation_llm else "Groq"
                        error = (
                            f"{provider} rate limit persisted after the reset retry. This run was paused; "
                            "wait for the provider quota to reset, then resume to continue pending cases."
                        )
                    failures.append({"case_id": sample.id, "strategy": strat, "error": error[:500]})
                    await update_case(case_key, "failed", None, error[:500], "Failed")
                    return None

        pending_cases = [
            (strat, sample)
            for strat in request.strategies
            for sample in samples
            if f"{strat}:{sample.id}" not in completed_results
        ]
        case_queue: asyncio.Queue[tuple[str, GoldenSample]] = asyncio.Queue()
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
                            get_groq_cooldown_remaining()
                            if self.evaluation_provider_name == "Groq"
                            else 0
                        )
                        if provider_wait >= 1:
                            stage = f"Waiting for Groq rate limit reset · {int(provider_wait)}s"
                        await update_case(case_key, "running", None, None, f"{stage} · active {elapsed}s")

            heartbeat_task = asyncio.create_task(heartbeat())
            try:
                return await asyncio.wait_for(
                    evaluate_sample(strat, sample),
                    timeout=settings.EVALUATION_CASE_TIMEOUT_SECONDS
                    + getattr(settings, "EVALUATION_PROVIDER_WAIT_TIMEOUT_SECONDS", 0.0),
                )
            except asyncio.TimeoutError:
                groq_quota_wait = (
                    self.evaluation_provider_name == "Groq"
                    and get_groq_cooldown_remaining() >= 1
                )
                timed_out_during_quota_wait = groq_quota_wait or (
                    "rate limit reset" in case_stages.get(case_key, "").lower()
                )
                if timed_out_during_quota_wait:
                    pause_for_rate_limit.set()
                    provider = "NVIDIA Nemotron" if self.generation_llm else "Groq"
                    error = (
                        f"{provider} quota reset took longer than the case time budget. This run was paused; "
                        "wait for the provider quota to reset, then resume to continue pending cases."
                    )
                else:
                    error = f"Case exceeded the {int(settings.EVALUATION_CASE_TIMEOUT_SECONDS)} second execution timeout."
                failures.append({"case_id": sample.id, "strategy": strat, "error": error})
                await update_case(case_key, "failed", None, error, "Paused for Groq quota" if timed_out_during_quota_wait else "Timed out")
                return None
            finally:
                stop_heartbeat.set()
                heartbeat_task.cancel()
                await asyncio.gather(heartbeat_task, return_exceptions=True)

        async def worker() -> List[Optional[SampleEvaluationResult]]:
            completed: List[Optional[SampleEvaluationResult]] = []
            while True:
                if pause_for_rate_limit.is_set():
                    return completed
                try:
                    strat, sample = case_queue.get_nowait()
                except asyncio.QueueEmpty:
                    return completed
                try:
                    completed.append(await execute_with_heartbeat(strat, sample))
                finally:
                    case_queue.task_done()

        worker_count = min(max_concurrency, len(pending_cases))
        worker_tasks = [asyncio.create_task(worker()) for _ in range(worker_count)]
        worker_results = await asyncio.gather(*worker_tasks)
        evaluations = [result for group in worker_results for result in group]
        results_by_strategy: dict[str, List[SampleEvaluationResult]] = {
            strat: [] for strat in request.strategies
        }
        all_sample_results = list(completed_results.values()) + [result for result in evaluations if result is not None]
        for result in all_sample_results:
            if result.retrieval_strategy in results_by_strategy:
                results_by_strategy[result.retrieval_strategy].append(result)

        strategy_summaries: List[StrategyBenchmarkSummary] = []

        for strat in request.strategies:
            sample_results = results_by_strategy[strat]
            if not sample_results:
                continue

            # Aggregate Strategy Summary
            n = len(sample_results) if sample_results else 1
            mean_faith = sum(r.faithfulness for r in sample_results) / n
            mean_rel = sum(r.answer_relevance for r in sample_results) / n
            mean_prec = sum(r.context_precision for r in sample_results) / n
            mean_rec = sum(r.context_recall for r in sample_results) / n
            mean_sim = sum(r.semantic_similarity for r in sample_results) / n
            mean_lat = sum(r.latency_ms for r in sample_results) / n

            # Composite overall RAG score (weighted harmonic-style combination)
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
            pass_rate = round(passed_samples / n, 3)

            summary = StrategyBenchmarkSummary(
                strategy_name=strat,
                total_samples=len(sample_results),
                mean_faithfulness=round(mean_faith, 3),
                mean_answer_relevance=round(mean_rel, 3),
                mean_context_precision=round(mean_prec, 3),
                mean_context_recall=round(mean_rec, 3),
                mean_semantic_similarity=round(mean_sim, 3),
                overall_rag_score=overall_score,
                mean_latency_ms=round(mean_lat, 2),
                pass_rate=pass_rate,
            )
            strategy_summaries.append(summary)

        # Pick top strategy by overall composite RAG score
        strategy_summaries.sort(key=lambda s: s.overall_rag_score, reverse=True)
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
            status=("completed" if not failures else "partially_completed" if all_sample_results else "failed"),
            failed_cases=failures,
            progress={
                "total": len(samples) * len(request.strategies),
                "completed": len(all_sample_results),
                "failed": len(failures),
                "running": 0,
                "pending": max(0, len(samples) * len(request.strategies) - len(all_sample_results) - len(failures)),
            },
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
