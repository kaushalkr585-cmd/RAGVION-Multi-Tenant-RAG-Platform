"""Langfuse Distributed Tracing and Observability Service.

Provides:
1. Distributed Trace and Span creation across RAG pipeline steps (Input Guard, Query Transform,
   Dense/BM25/Hybrid Retrieval, Cross-Encoder Reranker, LLM Generation, Output Guard).
2. Token usage estimation & real-time USD cost calculation based on model rate cards.
3. Automated PII masking (redacting emails, SSNs, credit cards, and API keys) before trace export.
4. User feedback ingestion (thumbs up/down, satisfaction score, correction commentary).
5. Dual operational mode: Live remote sync via Langfuse SDK + zero-latency in-memory fallback
   for offline tests, local environments, and free-tier deployment.
"""

from collections import OrderedDict
from contextlib import contextmanager
from datetime import datetime, timezone
import logging
import re
from threading import RLock, Thread
import time
from typing import Any, Dict, Generator, List, Optional
import uuid
from sqlalchemy import func

from app.core.config import get_settings
from app.core.mode_policy import evaluate_mode_policy_compliance
from app.db.database import SessionLocal
from app.db.models import TraceLogRecord, User
from app.schemas.observability import (
    ObservabilityStats,
    TokenUsage,
    TraceRecord,
    TraceSpan,
)

logger = logging.getLogger(__name__)

# Model Rate Card (USD per 1,000,000 tokens)
# Groq Llama 3.3 70B: $0.59 / 1M prompt, $0.79 / 1M completion
# Groq Llama 3.1 8B:  $0.05 / 1M prompt, $0.08 / 1M completion
RATE_CARD = {
    "openai/gpt-oss-120b": {"prompt": 0.15 / 1_000_000, "completion": 0.60 / 1_000_000},
    "openai/gpt-oss-20b": {"prompt": 0.075 / 1_000_000, "completion": 0.30 / 1_000_000},
    "llama-3.3-70b-versatile": {"prompt": 0.59 / 1_000_000, "completion": 0.79 / 1_000_000},
    "llama-3.1-8b-instant": {"prompt": 0.05 / 1_000_000, "completion": 0.08 / 1_000_000},
    "nvidia/nemotron-3-ultra-550b-a55b": {"prompt": 0.0, "completion": 0.0},
    "default": {"prompt": 0.50 / 1_000_000, "completion": 0.80 / 1_000_000},
}


class PIIMasker:
    """Detects and redacts sensitive personally identifiable information from telemetry payloads."""

    EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
    API_KEY_PATTERN = re.compile(
        r"(gsk_[a-zA-Z0-9]{20,}|sk-[a-zA-Z0-9]{20,}|nvapi-[a-zA-Z0-9_-]{20,}|re_[a-zA-Z0-9_]{20,}|AIza[0-9A-Za-z_-]{25,}|AKIA[0-9A-Z]{16})"
    )
    JWT_PATTERN = re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")
    SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
    CREDIT_CARD_PATTERN = re.compile(r"\b(?:\d[ -]*?){13,16}\b")
    PHONE_PATTERN = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")

    @classmethod
    def mask_text(cls, text: str) -> str:
        """Redact sensitive patterns in text string."""
        if not text or not isinstance(text, str):
            return text
        masked = cls.EMAIL_PATTERN.sub("[REDACTED_EMAIL]", text)
        masked = cls.API_KEY_PATTERN.sub("[REDACTED_API_KEY]", masked)
        masked = cls.JWT_PATTERN.sub("[REDACTED_JWT]", masked)
        masked = cls.SSN_PATTERN.sub("[REDACTED_SSN]", masked)
        masked = cls.CREDIT_CARD_PATTERN.sub("[REDACTED_CREDIT_CARD]", masked)
        masked = cls.PHONE_PATTERN.sub("[REDACTED_PHONE]", masked)
        return masked

    @classmethod
    def mask_payload(cls, data: Any) -> Any:
        """Recursively sanitize dictionary or list payload before telemetry export."""
        if isinstance(data, str):
            return cls.mask_text(data)
        elif isinstance(data, dict):
            return {k: cls.mask_payload(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [cls.mask_payload(item) for item in data]
        return data


class LangfuseObservabilityService:
    """Manages creation, execution tracking, cost calculation, and export of RAG telemetry."""

    # Bounded LRU+TTL in-memory trace registry across service instances
    _global_traces: "OrderedDict[str, TraceRecord]" = OrderedDict()
    _global_start_perf: Dict[str, float] = {}
    _global_trace_ts: Dict[str, float] = {}
    _global_trace_lock: RLock = RLock()

    def __init__(self, mock_mode: Optional[bool] = None) -> None:
        self.settings = get_settings()
        self.enabled = self.settings.LANGFUSE_ENABLED
        self.mock_mode = (
            mock_mode
            if mock_mode is not None
            else (
                self.settings.LANGFUSE_MOCK_MODE
                or not self.settings.LANGFUSE_PUBLIC_KEY
                or not self.settings.LANGFUSE_SECRET_KEY
            )
        )
        self.mask_pii = self.settings.LANGFUSE_MASK_PII
        self._langfuse_client = None

        if self.enabled and not self.mock_mode:
            self._init_live_client()

    @property
    def _in_memory_traces(self) -> "OrderedDict[str, TraceRecord]":
        return self._global_traces

    def _prune_in_memory_traces(self) -> None:
        """Evict expired TTL and excess LRU trace objects to prevent unbounded RAM growth."""
        max_traces = int(getattr(self.settings, "LANGFUSE_MAX_MEMORY_TRACES", 500) or 500)
        ttl_s = float(getattr(self.settings, "LANGFUSE_TRACE_TTL_SECONDS", 1800) or 1800)
        now = time.monotonic()
        with self._global_trace_lock:
            expired_ids = [
                tid
                for tid, ts in self._global_trace_ts.items()
                if (now - ts) > ttl_s
                and (
                    tid not in self._global_traces
                    or self._global_traces[tid].status in {"completed", "failed", "cancelled"}
                )
            ]
            for tid in expired_ids:
                self._global_traces.pop(tid, None)
                self._global_trace_ts.pop(tid, None)
                self._global_start_perf.pop(tid, None)

            while len(self._global_traces) > max_traces:
                evicted_tid, _ = self._global_traces.popitem(last=False)
                self._global_trace_ts.pop(evicted_tid, None)
                self._global_start_perf.pop(evicted_tid, None)

    def _store_in_memory_trace(self, tid: str, trace: TraceRecord) -> None:
        with self._global_trace_lock:
            self._global_traces[tid] = trace
            self._global_traces.move_to_end(tid)
            self._global_trace_ts[tid] = time.monotonic()
            self._prune_in_memory_traces()

    def _init_live_client(self) -> None:
        """Initialize official Langfuse Python SDK client."""
        try:
            from langfuse import Langfuse

            self._langfuse_client = Langfuse(
                public_key=self.settings.LANGFUSE_PUBLIC_KEY,
                secret_key=self.settings.LANGFUSE_SECRET_KEY,
                host=self.settings.LANGFUSE_HOST,
            )
            logger.info(f"Langfuse client initialized against '{self.settings.LANGFUSE_HOST}'.")
        except Exception as e:
            logger.warning(f"Could not initialize live Langfuse SDK: {e}. Defaulting to in-memory mode.")
            self.mock_mode = True

    def calculate_token_cost(
        self, prompt_tokens: int, completion_tokens: int, model: Optional[str] = None
    ) -> TokenUsage:
        """Calculate token totals and estimated USD cost using rate cards."""
        model_name = (model or self.settings.GROQ_MODEL).lower()
        rates = RATE_CARD.get(model_name, RATE_CARD["default"])

        cost = (prompt_tokens * rates["prompt"]) + (completion_tokens * rates["completion"])
        return TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            estimated_cost_usd=round(cost, 6),
        )

    def estimate_tokens(self, text: str) -> int:
        """Fast heuristic token count approximation (standard ~4 chars per token)."""
        if not text:
            return 0
        return max(1, len(text.strip()) // 4)

    def create_trace(
        self,
        name: str = "rag_chat_completion",
        session_id: Optional[str] = None,
        user_id: str = "default",
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        trace_id: Optional[str] = None,
    ) -> TraceRecord:
        """Start a new root RAG trace."""
        tid = trace_id or f"trace-{uuid.uuid4()}"
        meta = metadata or {}
        if self.mask_pii:
            meta = PIIMasker.mask_payload(meta)

        trace = TraceRecord(
            trace_id=tid,
            name=name,
            session_id=session_id,
            user_id=user_id,
            tags=tags or ["rag", "langgraph"],
            metadata=meta,
            status="running",
        )
        with self._global_trace_lock:
            self._global_start_perf[tid] = time.perf_counter()
        self._store_in_memory_trace(tid, trace)
        return trace

    def _persist_trace_db(self, trace: TraceRecord) -> None:
        """Persist or update TraceLogRecord in SQLite/PostgreSQL if user exists in DB."""
        try:
            with SessionLocal() as db:
                owner = db.query(User).filter(User.id == trace.user_id).first()
                if not owner:
                    return
                row = db.query(TraceLogRecord).filter(TraceLogRecord.id == trace.trace_id).first()
                stages = [s.model_dump() for s in trace.spans]
                meta_payload = PIIMasker.mask_payload(dict(trace.metadata or {})) if self.mask_pii else dict(trace.metadata or {})
                if trace.mode_telemetry is not None:
                    meta_payload["mode_telemetry"] = trace.mode_telemetry
                if trace.policy_compliance is not None:
                    meta_payload["policy_compliance"] = trace.policy_compliance
                if not row:
                    row = TraceLogRecord(
                        id=trace.trace_id,
                        owner_id=trace.user_id,
                        session_id=trace.session_id,
                        name=trace.name,
                        status=trace.status,
                        total_duration_ms=trace.total_duration_ms,
                        stages_json=stages,
                        retrieval_results_json=[],
                        metadata_json=meta_payload,
                        tags_json=list(trace.tags or []),
                        prompt_tokens=trace.token_usage.prompt_tokens,
                        completion_tokens=trace.token_usage.completion_tokens,
                        total_tokens=trace.token_usage.total_tokens,
                        estimated_cost_usd=trace.token_usage.estimated_cost_usd,
                        user_feedback_score=trace.user_feedback_score,
                        user_feedback_comment=trace.user_feedback_comment,
                        error_details=trace.error_details or next((s.status_message for s in trace.spans if s.status_message), None),
                    )
                    db.add(row)
                else:
                    row.total_duration_ms = trace.total_duration_ms
                    row.status = trace.status
                    row.error_details = trace.error_details or next((s.status_message for s in trace.spans if s.status_message), None)
                    row.stages_json = stages
                    row.metadata_json = meta_payload
                    row.tags_json = list(trace.tags or [])
                    row.prompt_tokens = trace.token_usage.prompt_tokens
                    row.completion_tokens = trace.token_usage.completion_tokens
                    row.total_tokens = trace.token_usage.total_tokens
                    row.estimated_cost_usd = trace.token_usage.estimated_cost_usd
                    row.user_feedback_score = trace.user_feedback_score
                    row.user_feedback_comment = trace.user_feedback_comment
                db.commit()
        except Exception as exc:
            logger.debug(f"Trace DB persistence skipped: {exc}")

    @contextmanager
    def span(
        self,
        trace_id: str,
        name: str,
        span_type: str = "span",
        input_data: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Generator[TraceSpan, None, None]:
        """Context manager creating and automatically timing a span within a trace."""
        span_id = f"span-{uuid.uuid4()}"
        start_t = time.perf_counter()
        start_iso = datetime.now(timezone.utc).isoformat()

        clean_input = PIIMasker.mask_payload(input_data) if (self.mask_pii and input_data) else input_data
        clean_meta = PIIMasker.mask_payload(metadata) if (self.mask_pii and metadata) else (metadata or {})

        span_obj = TraceSpan(
            span_id=span_id,
            parent_span_id=trace_id,
            name=name,
            span_type=span_type,  # type: ignore
            start_time=start_iso,
            status="running",
            input_data=clean_input,
            metadata=clean_meta,
        )

        with self._global_trace_lock:
            trace = self._in_memory_traces.get(trace_id)
            if trace:
                trace.spans.append(span_obj)

        try:
            yield span_obj
            if span_obj.status == "running":
                span_obj.level = "DEFAULT"
                span_obj.status = "completed"
        except BaseException as e:
            cancelled = e.__class__.__name__ == "CancelledError"
            span_obj.level = "DEFAULT" if cancelled else "ERROR"
            span_obj.status = "cancelled" if cancelled else "failed"
            span_obj.status_message = PIIMasker.mask_text(str(e)) if self.mask_pii else str(e)
            if trace and not cancelled:
                trace.error_details = span_obj.status_message
            raise
        finally:
            duration = (time.perf_counter() - start_t) * 1000.0
            span_obj.duration_ms = round(duration, 2)
            span_obj.end_time = datetime.now(timezone.utc).isoformat()

    def record_span(
        self,
        trace_id: str,
        name: str,
        start_time: datetime,
        end_time: datetime,
        duration_ms: float,
        *,
        span_type: str = "span",
        parent_span_id: Optional[str] = None,
        input_data: Optional[Dict[str, Any]] = None,
        output_data: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        status: str = "completed",
        status_message: Optional[str] = None,
    ) -> Optional[TraceSpan]:
        """Append a span from a measured operation, including operations run in worker threads."""
        with self._global_trace_lock:
            trace = self._in_memory_traces.get(trace_id)
            if not trace:
                return None
            clean_input = PIIMasker.mask_payload(input_data) if (self.mask_pii and input_data) else input_data
            clean_output = PIIMasker.mask_payload(output_data) if (self.mask_pii and output_data) else output_data
            clean_meta = PIIMasker.mask_payload(metadata) if (self.mask_pii and metadata) else (metadata or {})
            level = "ERROR" if status == "failed" else "DEFAULT"
            span_obj = TraceSpan(
                span_id=f"span-{uuid.uuid4()}",
                parent_span_id=parent_span_id or trace_id,
                name=name,
                span_type=span_type,  # type: ignore[arg-type]
                start_time=start_time.astimezone(timezone.utc).isoformat(),
                end_time=end_time.astimezone(timezone.utc).isoformat(),
                duration_ms=max(0.0, round(duration_ms, 2)),
                status=status,  # type: ignore[arg-type]
                input_data=clean_input,
                output_data=clean_output,
                metadata=clean_meta,
                level=level,  # type: ignore[arg-type]
                status_message=PIIMasker.mask_text(status_message) if (self.mask_pii and status_message) else status_message,
            )
            trace.spans.append(span_obj)
            return span_obj

    def record_mode_telemetry(
        self,
        trace_id: Optional[str],
        mode_telemetry: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Attach verified mode-routing execution telemetry and compliance status to a trace."""
        if not trace_id:
            return evaluate_mode_policy_compliance(mode_telemetry)
        compliance = evaluate_mode_policy_compliance(mode_telemetry)
        trace = self._in_memory_traces.get(trace_id)
        if trace:
            clean_telemetry = dict(mode_telemetry)
            if self.mask_pii:
                clean_telemetry = PIIMasker.mask_payload(clean_telemetry)
            trace.mode_telemetry = clean_telemetry
            trace.policy_compliance = compliance
            trace.metadata.update(
                {
                    "selected_mode": clean_telemetry.get("selected_mode"),
                    "retrieval_executed": clean_telemetry.get("retrieval_executed"),
                    "dense_search_executed": clean_telemetry.get("dense_search_executed"),
                    "bm25_executed": clean_telemetry.get("bm25_executed"),
                    "reranking_executed": clean_telemetry.get("reranking_executed"),
                    "general_ai_enabled": clean_telemetry.get("general_ai_enabled"),
                    "document_context_injected": clean_telemetry.get("document_context_injected"),
                    "evidence_gate_executed": clean_telemetry.get("evidence_gate_executed"),
                    "evidence_sufficiency": clean_telemetry.get("evidence_sufficiency"),
                    "generation_route": clean_telemetry.get("generation_route"),
                    "fallback_executed": clean_telemetry.get("fallback_executed"),
                    "fallback_type": clean_telemetry.get("fallback_type"),
                    "citations_enabled": clean_telemetry.get("citations_enabled"),
                    "response_format": clean_telemetry.get("response_format"),
                    "total_latency": clean_telemetry.get("total_latency"),
                    "compliance_status": compliance.get("status"),
                }
            )
            mode_tag = f"mode:{clean_telemetry.get('selected_mode', 'unknown')}"
            comp_tag = f"policy:{compliance.get('status', 'passed')}"
            for tag in (mode_tag, comp_tag):
                if tag not in trace.tags:
                    trace.tags.append(tag)
        return compliance

    def finalize_trace(
        self,
        trace_id: str,
        prompt_text: str = "",
        output_text: str = "",
        model: Optional[str] = None,
        status: Optional[str] = None,
        mode_telemetry: Optional[Dict[str, Any]] = None,
    ) -> Optional[TraceRecord]:
        """Complete a trace, evaluate mode policy compliance, calculate tokens & cost, and persist."""
        trace = self._in_memory_traces.get(trace_id)
        if not trace:
            return None

        trace.end_time = datetime.now(timezone.utc).isoformat()
        start_p = self._global_start_perf.pop(trace_id, None)
        wall_dur = round((time.perf_counter() - start_p) * 1000.0, 2) if start_p else 0.0
        # Stage spans may overlap. The trace duration is wall-clock time, not their sum.
        trace.total_duration_ms = max(wall_dur, 0.0)
        trace.status = status or ("failed" if any(s.level == "ERROR" for s in trace.spans) else "completed")
        trace.error_details = next((s.status_message for s in trace.spans if s.status_message), None)

        effective_telemetry = mode_telemetry or trace.mode_telemetry
        if isinstance(effective_telemetry, dict):
            updated_tele = dict(effective_telemetry)
            if not updated_tele.get("total_latency") or trace.total_duration_ms > 0:
                updated_tele["total_latency"] = round(
                    max(float(updated_tele.get("total_latency") or 0.0), trace.total_duration_ms), 2
                )
            self.record_mode_telemetry(trace_id, updated_tele)

        # Estimate token usage from prompt and output text
        p_tokens = self.estimate_tokens(prompt_text)
        c_tokens = self.estimate_tokens(output_text)
        trace.token_usage = self.calculate_token_cost(p_tokens, c_tokens, model)
        self._persist_trace_db(trace)

        # Export to live Langfuse asynchronously so SSE response closure never stalls
        if self._langfuse_client and not self.mock_mode:
            def _bg_export() -> None:
                try:
                    self._export_to_langfuse(trace, prompt_text, output_text, model)
                except Exception as exc:
                    logger.error(f"Failed to export trace to Langfuse: {exc}")

            Thread(target=_bg_export, daemon=True).start()

        return trace

    def record_feedback(
        self, trace_id: str, score: float, comment: Optional[str] = None, user_id: Optional[str] = None
    ) -> bool:
        """Register user rating (thumbs up/down) against a trace."""
        trace = self.get_trace(trace_id, user_id=user_id)
        if not trace:
            return False

        trace.user_feedback_score = score
        trace.user_feedback_comment = comment
        self._store_in_memory_trace(trace_id, trace)
        self._persist_trace_db(trace)

        if self._langfuse_client and not self.mock_mode:
            try:
                self._langfuse_client.score(
                    trace_id=trace_id,
                    name="user_feedback",
                    value=score,
                    comment=comment,
                )
            except Exception as e:
                logger.warning(f"Could not forward score to live Langfuse: {e}")

        return True

    def _row_to_trace(self, row: TraceLogRecord) -> TraceRecord:
        spans = [TraceSpan(**s) for s in (row.stages_json or [])]
        raw_meta = dict(getattr(row, "metadata_json", None) or {})
        raw_tags = list(getattr(row, "tags_json", None) or [])
        mode_tele = raw_meta.pop("mode_telemetry", None)
        policy_comp = raw_meta.pop("policy_compliance", None)
        if isinstance(mode_tele, dict) and not isinstance(policy_comp, dict):
            policy_comp = evaluate_mode_policy_compliance(mode_tele)
        return TraceRecord(
            trace_id=row.id,
            name=row.name,
            session_id=row.session_id,
            user_id=row.owner_id,
            start_time=row.created_at.isoformat(),
            end_time=max((s.end_time for s in spans if s.end_time), default=None),
            status=("completed" if row.status == "success" else row.status if row.status in {"running", "completed", "failed", "cancelled"} else "completed"),
            error_details=row.error_details,
            total_duration_ms=row.total_duration_ms,
            spans=spans,
            tags=raw_tags,
            metadata=raw_meta,
            mode_telemetry=mode_tele if isinstance(mode_tele, dict) else None,
            policy_compliance=policy_comp if isinstance(policy_comp, dict) else None,
            token_usage=TokenUsage(
                prompt_tokens=row.prompt_tokens,
                completion_tokens=row.completion_tokens,
                total_tokens=row.total_tokens,
                estimated_cost_usd=row.estimated_cost_usd,
            ),
            user_feedback_score=row.user_feedback_score,
            user_feedback_comment=row.user_feedback_comment,
        )

    def get_trace(self, trace_id: str, user_id: Optional[str] = None) -> Optional[TraceRecord]:
        """Fetch trace details by ID (enforcing optional tenant user_id check)."""
        mem = self._in_memory_traces.get(trace_id)
        if mem:
            if user_id and mem.user_id != user_id:
                return None
            return mem
        try:
            with SessionLocal() as db:
                q = db.query(TraceLogRecord).filter(TraceLogRecord.id == trace_id)
                if user_id:
                    q = q.filter(TraceLogRecord.owner_id == user_id)
                row = q.first()
                if row:
                    return self._row_to_trace(row)
        except Exception:
            pass
        return None

    @staticmethod
    def _matches_trace_filters(
        trace: TraceRecord,
        *,
        mode: Optional[str] = None,
        compliance: Optional[str] = None,
        evidence_sufficiency: Optional[str] = None,
        fallback_executed: Optional[bool] = None,
    ) -> bool:
        tele = trace.mode_telemetry if isinstance(trace.mode_telemetry, dict) else {}
        comp = trace.policy_compliance if isinstance(trace.policy_compliance, dict) else {}
        if mode:
            wanted = mode.strip().lower()
            actual_sel = str(tele.get("selected_mode") or "").lower()
            actual_can = str(tele.get("canonical_mode") or "").lower()
            if wanted not in (actual_sel, actual_can):
                if wanted in ("strict_docs", "strict_document") and actual_sel != "strict_docs":
                    return False
                if wanted in ("hybrid", "hybrid_knowledge") and actual_sel != "hybrid":
                    return False
                if wanted == "general_ai" and actual_sel != "general_ai":
                    return False
        if compliance:
            if str(comp.get("status") or "").lower() != compliance.strip().lower():
                return False
        if evidence_sufficiency:
            if str(tele.get("evidence_sufficiency") or "").lower() != evidence_sufficiency.strip().lower():
                return False
        if fallback_executed is not None:
            if bool(tele.get("fallback_executed", False)) != bool(fallback_executed):
                return False
        return True

    def list_traces(
        self,
        limit: int = 50,
        user_id: Optional[str] = None,
        mode: Optional[str] = None,
        compliance: Optional[str] = None,
        evidence_sufficiency: Optional[str] = None,
        fallback_executed: Optional[bool] = None,
    ) -> List[TraceRecord]:
        """Return recently recorded traces from DB + active cache with optional mode/compliance filters."""
        has_filters = any(v is not None and v != "" for v in (mode, compliance, evidence_sufficiency, fallback_executed))
        fetch_limit = max(limit * 4, 200) if has_filters else limit
        records: List[TraceRecord] = []
        if user_id:
            try:
                with SessionLocal() as db:
                    rows = (
                        db.query(TraceLogRecord)
                        .filter(TraceLogRecord.owner_id == user_id)
                        .order_by(TraceLogRecord.created_at.desc())
                        .limit(fetch_limit)
                        .all()
                    )
                    if rows:
                        records = [self._row_to_trace(r) for r in reversed(rows)]
            except Exception:
                pass
            if not records:
                records = [t for t in self._in_memory_traces.values() if t.user_id == user_id][-fetch_limit:]
        else:
            try:
                with SessionLocal() as db:
                    rows = (
                        db.query(TraceLogRecord)
                        .order_by(TraceLogRecord.created_at.desc())
                        .limit(fetch_limit)
                        .all()
                    )
                    if rows:
                        records = [self._row_to_trace(r) for r in reversed(rows)]
            except Exception:
                pass
            if not records:
                records = list(self._in_memory_traces.values())[-fetch_limit:]

        if has_filters:
            records = [
                t
                for t in records
                if self._matches_trace_filters(
                    t,
                    mode=mode,
                    compliance=compliance,
                    evidence_sufficiency=evidence_sufficiency,
                    fallback_executed=fallback_executed,
                )
            ]
        return records[-limit:]

    def get_stats(self, user_id: Optional[str] = None) -> ObservabilityStats:
        """Compute aggregated operational metrics scoped optionally by user_id."""
        # Aggregate persisted rows without limiting total-trace counts to the UI's
        # recent-trace window. Only finalized traces contribute to mean latency.
        try:
            with SessionLocal() as db:
                query = db.query(TraceLogRecord)
                if user_id:
                    query = query.filter(TraceLogRecord.owner_id == user_id)
                total = query.count()
                if total:
                    finished_query = query.filter(TraceLogRecord.status != "running")
                    mean_dur = finished_query.with_entities(
                        func.avg(TraceLogRecord.total_duration_ms)
                    ).scalar() or 0.0
                    total_tokens = query.with_entities(
                        func.coalesce(func.sum(TraceLogRecord.total_tokens), 0)
                    ).scalar() or 0
                    total_cost = query.with_entities(
                        func.coalesce(func.sum(TraceLogRecord.estimated_cost_usd), 0.0)
                    ).scalar() or 0.0
                    rated_query = query.filter(TraceLogRecord.user_feedback_score.isnot(None))
                    rated_count = rated_query.count()
                    positive_count = rated_query.filter(
                        TraceLogRecord.user_feedback_score >= 0.5
                    ).count()
                    satisfaction = positive_count / rated_count if rated_count else None
                    return ObservabilityStats(
                        total_traces=total,
                        mean_duration_ms=round(float(mean_dur), 2),
                        total_tokens_consumed=int(total_tokens),
                        total_estimated_cost_usd=round(float(total_cost), 6),
                        feedback_satisfaction_rate=round(satisfaction, 3) if satisfaction is not None else None,
                        active_provider="langfuse",
                        mock_mode=self.mock_mode,
                    )
        except Exception as exc:
            logger.debug(f"Persisted observability aggregation skipped: {exc}")

        traces = self.list_traces(limit=500, user_id=user_id)
        if not traces:
            return ObservabilityStats(
                total_traces=0,
                mean_duration_ms=0.0,
                total_tokens_consumed=0,
                total_estimated_cost_usd=0.0,
                feedback_satisfaction_rate=None,
                active_provider="langfuse",
                mock_mode=self.mock_mode,
            )

        total = len(traces)
        finished = [t for t in traces if t.status != "running"]
        mean_dur = (
            sum(t.total_duration_ms for t in finished) / len(finished)
            if finished
            else 0.0
        )
        total_tokens = sum(t.token_usage.total_tokens for t in traces)
        total_cost = sum(t.token_usage.estimated_cost_usd for t in traces)

        rated = [t for t in traces if t.user_feedback_score is not None]
        positive = sum(1 for t in rated if t.user_feedback_score >= 0.5)
        satisfaction = (positive / len(rated)) if rated else None

        return ObservabilityStats(
            total_traces=total,
            mean_duration_ms=round(mean_dur, 2),
            total_tokens_consumed=total_tokens,
            total_estimated_cost_usd=round(total_cost, 6),
            feedback_satisfaction_rate=round(satisfaction, 3) if satisfaction is not None else None,
            active_provider="langfuse",
            mock_mode=self.mock_mode,
        )

    def _export_to_langfuse(
        self, trace: TraceRecord, prompt: str, output: str, model: Optional[str]
    ) -> None:
        """Push trace hierarchy into Langfuse Cloud API (supports both v2 and v3 client styles)."""
        if not self._langfuse_client:
            return

        if hasattr(self._langfuse_client, "trace"):
            lf_trace = self._langfuse_client.trace(
                id=trace.trace_id,
                name=trace.name,
                session_id=trace.session_id,
                user_id=trace.user_id,
                tags=trace.tags,
                metadata=trace.metadata,
            )
            for s in trace.spans:
                if s.span_type == "generation":
                    lf_trace.generation(
                        name=s.name,
                        model=model or self.settings.GROQ_MODEL,
                        input=s.input_data,
                        output=s.output_data,
                        metadata=s.metadata,
                    )
                else:
                    lf_trace.span(
                        name=s.name,
                        input=s.input_data,
                        output=s.output_data,
                        metadata=s.metadata,
                    )
            if hasattr(self._langfuse_client, "flush"):
                self._langfuse_client.flush()
