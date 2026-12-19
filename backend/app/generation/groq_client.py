"""Groq Cloud LPU Generation Client.

Unified LLM service powering both general conversational chat and grounded RAG
synthesis with:
- Explicit connection/read timeouts and bounded retries.
- Automatic model availability discovery/fallback if a configured model is deprecated (404).
- Reasoning-effort control for gpt-oss models so output tokens stream immediately.
- Multi-turn conversation history injection across both general chat and RAG.
- Explicit error reporting when Groq is unavailable, plus isolated testing mock support.
"""

import asyncio
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import random
import re
import time
from threading import Lock
from typing import Any, AsyncIterator, Callable, Dict, List, Literal, Optional
import weakref
from groq import AsyncGroq
from app.core.config import get_settings
from app.core.errors import LLMInferenceError
from app.core.logging import get_logger
from app.generation.prompt_templates import (
    CONVERSATIONAL_GAP_SYSTEM_PROMPT,
    CONVERSATIONAL_SYSTEM_PROMPT,
    GENERAL_AI_MODE_SYSTEM_PROMPT,
    GENERAL_FALLBACK_SYSTEM_PROMPT,
    HYBRID_GROUNDING_PROMPT,
    STRICT_DOCUMENT_SYSTEM_PROMPT,
    STRICT_INSUFFICIENT_EVIDENCE_PROMPT,
    SYSTEM_GROUNDING_PROMPT,
    build_rag_user_prompt,
    format_context_passages,
)
from app.core.knowledge_mode import resolve_rag_system_prompt
from app.schemas.chat import ChatMessage, RetrievedChunk

logger = get_logger(__name__)
TimingCallback = Optional[Callable[[str, float], None]]

PREFERRED_CHAT_MODELS = (
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "allam-2-7b",
)

_GROQ_SEMAPHORES: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = weakref.WeakKeyDictionary()
_GROQ_PACING_LOCK = Lock()
_GROQ_NEXT_REQUEST_AT = 0.0
_GROQ_COOLDOWN_UNTIL = 0.0

_EVAL_GROQ_SEMAPHORES: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = weakref.WeakKeyDictionary()
_EVAL_GROQ_PACING_LOCK = Lock()
_EVAL_GROQ_NEXT_REQUEST_AT = 0.0
_EVAL_GROQ_COOLDOWN_UNTIL = 0.0
MAX_GROQ_RETRY_AFTER_SECONDS = 300.0
MAX_INTERACTIVE_RETRY_SLEEP_SECONDS = 15.0


def _normalize_workload(workload: str = "interactive") -> Literal["interactive", "evaluation"]:
    return "evaluation" if str(workload).strip().lower() == "evaluation" else "interactive"


def get_groq_cooldown_remaining(workload: str = "interactive") -> float:
    """Return the current provider-directed cooldown for the requested workload."""
    if _normalize_workload(workload) == "evaluation":
        with _EVAL_GROQ_PACING_LOCK:
            return max(0.0, _EVAL_GROQ_COOLDOWN_UNTIL - time.monotonic())
    with _GROQ_PACING_LOCK:
        return max(0.0, _GROQ_COOLDOWN_UNTIL - time.monotonic())


async def _wait_for_groq_request_slot() -> None:
    """Apply process-wide pacing and provider-directed cooldown before every request."""
    global _GROQ_NEXT_REQUEST_AT
    interval = get_settings().GROQ_MIN_REQUEST_INTERVAL_SECONDS
    while True:
        now = time.monotonic()
        with _GROQ_PACING_LOCK:
            start_at = max(now, _GROQ_NEXT_REQUEST_AT, _GROQ_COOLDOWN_UNTIL)
            _GROQ_NEXT_REQUEST_AT = start_at + interval
        delay = start_at - now
        if delay > 0:
            await asyncio.sleep(delay)

        # A cooldown may be extended while this request is waiting. Recheck only
        # for that case; do not reserve another normal pacing slot after waking,
        # or this caller can keep pushing its own slot forward indefinitely.
        with _GROQ_PACING_LOCK:
            remaining_cooldown = _GROQ_COOLDOWN_UNTIL - time.monotonic()
        if remaining_cooldown <= 0:
            return


async def _wait_for_eval_groq_request_slot() -> None:
    """Apply isolated evaluation workload pacing and cooldown separate from interactive chat."""
    global _EVAL_GROQ_NEXT_REQUEST_AT
    interval = get_settings().GROQ_MIN_REQUEST_INTERVAL_SECONDS
    while True:
        now = time.monotonic()
        with _EVAL_GROQ_PACING_LOCK:
            start_at = max(now, _EVAL_GROQ_NEXT_REQUEST_AT, _EVAL_GROQ_COOLDOWN_UNTIL)
            _EVAL_GROQ_NEXT_REQUEST_AT = start_at + interval
        delay = start_at - now
        if delay > 0:
            await asyncio.sleep(delay)

        with _EVAL_GROQ_PACING_LOCK:
            remaining_cooldown = _EVAL_GROQ_COOLDOWN_UNTIL - time.monotonic()
        if remaining_cooldown <= 0:
            return


def _get_groq_semaphore(workload: str = "interactive") -> asyncio.Semaphore:
    """Return a loop-scoped, workload-isolated semaphore so evaluation traffic never starves interactive chat."""
    settings = get_settings()
    loop = asyncio.get_running_loop()
    if _normalize_workload(workload) == "evaluation":
        sem = _EVAL_GROQ_SEMAPHORES.get(loop)
        if sem is None:
            cap = max(1, min(settings.GROQ_MAX_CONCURRENT_REQUESTS, settings.EVALUATION_MAX_CONCURRENCY))
            sem = asyncio.Semaphore(cap)
            _EVAL_GROQ_SEMAPHORES[loop] = sem
        return sem
    sem = _GROQ_SEMAPHORES.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(settings.GROQ_MAX_CONCURRENT_REQUESTS)
        _GROQ_SEMAPHORES[loop] = sem
    return sem


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True if an exception represents an HTTP 429 rate limit."""
    err_str = str(exc).lower()
    if "429" in err_str or "rate_limit" in err_str or "rate limit" in err_str or "too many requests" in err_str:
        return True
    status = getattr(exc, "status_code", None)
    if status == 429:
        return True
    return False


def _extract_retry_after(exc: Exception, default_delay: float) -> float:
    """Read provider retry/reset headers; fall back to bounded exponential backoff."""
    try:
        response = getattr(exc, "response", None)
        if response and hasattr(response, "headers"):
            headers = response.headers
            for header in ("retry-after", "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
                retry_val = headers.get(header)
                if not retry_val:
                    continue
                match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([sm]?)\s*", str(retry_val), re.I)
                if match:
                    seconds = float(match.group(1)) * (60 if match.group(2).lower() == "m" else 1)
                    return max(0.5, min(seconds, MAX_GROQ_RETRY_AFTER_SECONDS))
                if header == "retry-after":
                    retry_at = parsedate_to_datetime(str(retry_val))
                    return max(0.5, min((retry_at - datetime.now(timezone.utc)).total_seconds(), MAX_GROQ_RETRY_AFTER_SECONDS))
    except Exception:
        pass
    return max(0.5, min(default_delay, MAX_GROQ_RETRY_AFTER_SECONDS))


def _is_retryable_provider_error(exc: Exception) -> bool:
    """Retry only transient HTTP, timeout and connection failures."""
    status = getattr(exc, "status_code", None)
    if status == 429 or status in {408, 500, 502, 503, 504}:
        return True
    name = type(exc).__name__.lower()
    message = str(exc).lower()
    return any(token in name or token in message for token in ("timeout", "connectionerror", "connecterror"))


def _register_groq_cooldown(delay: float, workload: str = "interactive") -> None:
    """Pause concurrent requests in the matching workload after a provider throttle response."""
    global _GROQ_COOLDOWN_UNTIL, _EVAL_GROQ_COOLDOWN_UNTIL
    until = time.monotonic() + max(0.0, delay)
    if _normalize_workload(workload) == "evaluation":
        with _EVAL_GROQ_PACING_LOCK:
            _EVAL_GROQ_COOLDOWN_UNTIL = max(_EVAL_GROQ_COOLDOWN_UNTIL, until)
        return
    with _GROQ_PACING_LOCK:
        _GROQ_COOLDOWN_UNTIL = max(_GROQ_COOLDOWN_UNTIL, until)


class GroqLLMClient:
    """Async unified client interface for Groq LPU inference (general chat + RAG)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        workload: str = "interactive",
    ) -> None:
        settings = get_settings()
        self.api_key = api_key if api_key is not None else settings.GROQ_API_KEY
        self.model = model or settings.GROQ_MODEL
        self.temperature = temperature if temperature is not None else settings.GROQ_TEMPERATURE
        self.max_tokens = max_tokens or settings.GROQ_MAX_TOKENS
        self.workload: Literal["interactive", "evaluation"] = _normalize_workload(workload)
        self.allow_offline_mock = settings.APP_ENV == "testing"
        self._resolved_fast_model: Optional[str] = None

        if self.api_key and not self.api_key.startswith("gsk_your_free"):
            self._client: Optional[AsyncGroq] = AsyncGroq(
                api_key=self.api_key,
                timeout=settings.GROQ_REQUEST_TIMEOUT_SECONDS,
                # Retry policy lives below so all clients share the same provider cooldown.
                max_retries=0,
            )
        else:
            self._client = None

    @property
    def client(self) -> Optional[AsyncGroq]:
        """Expose underlying AsyncGroq client safely for helper modules."""
        return self._client

    @property
    def is_live(self) -> bool:
        """Indicate whether the client is configured with a live Groq API key."""
        return self._client is not None

    @property
    def mock_mode(self) -> bool:
        """True if running in offline mode without live API credentials."""
        return not self.is_live

    @property
    def fast_model(self) -> str:
        """Return lightweight model for query rewrites and follow-ups."""
        if self._resolved_fast_model:
            return self._resolved_fast_model
        if "gpt-oss-120b" in self.model:
            return "openai/gpt-oss-20b"
        return self.model

    def _completion_kwargs(self, model_name: str, temperature: float, max_tokens: int) -> Dict[str, Any]:
        kw: Dict[str, Any] = {
            "model": model_name,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if "gpt-oss" in model_name.lower():
            kw["reasoning_effort"] = "low"
        return kw

    async def _create_completion(self, **kwargs: Any) -> Any:
        """Issue a paced Groq request, shared by one-shot and streaming calls."""
        if self._client is None:
            raise LLMInferenceError("Groq LLM service is unavailable.")
        await _wait_for_groq_request_slot()
        return await self._client.chat.completions.create(**kwargs)

    @staticmethod
    def _build_history_messages(history: Optional[List[ChatMessage]], limit: int = 8) -> List[Dict[str, str]]:
        if not history:
            return []
        msgs: List[Dict[str, str]] = []
        for turn in history[-limit:]:
            role = getattr(turn, "role", None) or (turn.get("role") if isinstance(turn, dict) else None)
            content = getattr(turn, "content", None) or (turn.get("content") if isinstance(turn, dict) else None)
            if role in ("user", "assistant") and content and str(content).strip():
                msgs.append({"role": role, "content": str(content).strip()[:2000]})
        return msgs

    @staticmethod
    def _format_groq_error(exc: Exception) -> str:
        raw_msg = str(exc) or type(exc).__name__
        msg = re.sub(r"gsk_[A-Za-z0-9_-]+", "gsk_***", raw_msg)
        low = msg.lower()
        if "timeout" in low or "timed out" in low:
            return "Groq LLM request timed out. Please retry in a moment."
        if "rate_limit" in low or "429" in low:
            return "Groq API rate limit reached temporarily. Please wait a few seconds and retry."
        if "401" in low or "invalid api key" in low or "authentication" in low or "unauthorized" in low:
            return "Groq API authentication failed. Please verify GROQ_API_KEY configuration."
        if "connection" in low or "connect" in low or "network" in low or "dns" in low:
            return "Unable to reach Groq API service. Check network connectivity and retry."
        return f"Groq LLM service error ({type(exc).__name__}): {msg[:240]}"

    def _ensure_live_or_testing(self) -> bool:
        """Return True if live Groq is ready, False if offline testing mock is allowed; else raise."""
        if self.is_live and self._client is not None:
            return True
        if self.allow_offline_mock:
            return False
        raise LLMInferenceError(
            "Groq LLM service is unavailable (GROQ_API_KEY is not configured or invalid)."
        )

    async def _discover_fallback_model(self, failed_model: str) -> Optional[str]:
        if not self._client:
            return None
        try:
            models_page = await self._client.models.list()
            available = {m.id for m in (models_page.data or [])}
            for candidate in PREFERRED_CHAT_MODELS:
                if candidate != failed_model and candidate in available:
                    logger.warning(
                        f"Groq model '{failed_model}' unavailable (404). Switching automatically to '{candidate}'."
                    )
                    return candidate
            for mid in sorted(available):
                low = mid.lower()
                if any(bad in low for bad in ("whisper", "orpheus", "prompt-guard", "tts")):
                    continue
                if mid != failed_model:
                    return mid
        except Exception as exc:
            logger.warning(f"Failed discovering fallback Groq models: {type(exc).__name__}: {exc}")
        return None

    async def _complete_messages(
        self,
        messages: List[Dict[str, str]],
        mode_label: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        assert self._client is not None
        temp = self.temperature if temperature is None else temperature
        mtok = self.max_tokens if max_tokens is None else max_tokens
        t0 = time.perf_counter()
        sem = _get_groq_semaphore()
        max_attempts = get_settings().GROQ_MAX_RETRIES + 1
        max_rate_limit_retries = get_settings().GROQ_MAX_RATE_LIMIT_RETRIES

        for attempt in range(max_attempts):
            try:
                async with sem:
                    response = await self._create_completion(
                        messages=messages,  # type: ignore[arg-type]
                        stream=False,
                        **self._completion_kwargs(self.model, temp, mtok),
                    )
                dur_ms = (time.perf_counter() - t0) * 1000.0
                content = response.choices[0].message.content or ""
                logger.info(
                    f"[groq] completed mode={mode_label} stream=False model={self.model} duration_ms={dur_ms:.1f} chars={len(content)}"
                )
                return content
            except Exception as e:
                if "model_not_found" in str(e).lower() or "404" in str(e):
                    alt = await self._discover_fallback_model(self.model)
                    if alt:
                        self.model = alt
                        async with sem:
                            response = await self._create_completion(
                                messages=messages,  # type: ignore[arg-type]
                                stream=False,
                                **self._completion_kwargs(self.model, temp, mtok),
                            )
                        dur_ms = (time.perf_counter() - t0) * 1000.0
                        logger.info(
                            f"[groq] completed mode={mode_label} stream=False fallback_model={self.model} duration_ms={dur_ms:.1f}"
                        )
                        return response.choices[0].message.content or ""
                if _is_rate_limit_error(e):
                    _register_groq_cooldown(_extract_retry_after(e, 2.0))
                retry_limit = max_rate_limit_retries if _is_rate_limit_error(e) else max_attempts - 1
                if _is_retryable_provider_error(e) and attempt < retry_limit:
                    base_delay = min((2 ** attempt) + random.uniform(0.1, 0.8), 30.0)
                    delay = _extract_retry_after(e, base_delay)
                    if _is_rate_limit_error(e):
                        _register_groq_cooldown(delay)
                    sleep_delay = (
                        min(delay, MAX_INTERACTIVE_RETRY_SLEEP_SECONDS)
                        if _normalize_workload(self.workload) == "interactive"
                        else delay
                    )
                    logger.warning(
                        f"[groq] Transient provider failure on {mode_label} (attempt {attempt + 1}/{retry_limit + 1}). Waiting {sleep_delay:.2f}s..."
                    )
                    await asyncio.sleep(sleep_delay)
                    continue

                dur_ms = (time.perf_counter() - t0) * 1000.0
                formatted = self._format_groq_error(e)
                logger.error(
                    f"[groq] FAILED mode={mode_label} stream=False model={self.model} duration_ms={dur_ms:.1f} err={type(e).__name__}: {formatted}"
                )
                raise LLMInferenceError(formatted) from e

        raise LLMInferenceError("Groq LLM service rate limit exceeded after retries.")

    async def _stream_messages(
        self,
        messages: List[Dict[str, str]],
        mode_label: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timing_callback: TimingCallback = None,
    ) -> AsyncIterator[str]:
        assert self._client is not None
        temp = self.temperature if temperature is None else temperature
        mtok = self.max_tokens if max_tokens is None else max_tokens
        t0 = time.perf_counter()
        emitted_chars = 0
        sem = _get_groq_semaphore()
        max_attempts = get_settings().GROQ_MAX_RETRIES + 1
        max_rate_limit_retries = get_settings().GROQ_MAX_RATE_LIMIT_RETRIES
        stream = None
        first_token_recorded = False

        # Hold the concurrency semaphore for the full lifetime of the active stream.
        async with sem:
            for attempt in range(max_attempts):
                try:
                    stream = await self._create_completion(
                        messages=messages,  # type: ignore[arg-type]
                        stream=True,
                        **self._completion_kwargs(self.model, temp, mtok),
                    )
                    break
                except Exception as e:
                    if "model_not_found" in str(e).lower() or "404" in str(e):
                        alt = await self._discover_fallback_model(self.model)
                        if alt:
                            self.model = alt
                            stream = await self._create_completion(
                                messages=messages,  # type: ignore[arg-type]
                                stream=True,
                                **self._completion_kwargs(self.model, temp, mtok),
                            )
                            break
                    if _is_rate_limit_error(e):
                        _register_groq_cooldown(_extract_retry_after(e, 2.0), self.workload)
                    retry_limit = max_rate_limit_retries if _is_rate_limit_error(e) else max_attempts - 1
                    if _is_retryable_provider_error(e) and attempt < retry_limit:
                        base_delay = min((2 ** attempt) + random.uniform(0.1, 0.8), 30.0)
                        delay = _extract_retry_after(e, base_delay)
                        if _is_rate_limit_error(e):
                            _register_groq_cooldown(delay, self.workload)
                        sleep_delay = (
                            min(delay, MAX_INTERACTIVE_RETRY_SLEEP_SECONDS)
                            if _normalize_workload(self.workload) == "interactive"
                            else delay
                        )
                        logger.warning(
                            f"[groq] Rate limit hit streaming {mode_label} (attempt {attempt + 1}/{retry_limit + 1}). Backing off for {sleep_delay:.2f}s..."
                        )
                        await asyncio.sleep(sleep_delay)
                        continue

                    dur_ms = (time.perf_counter() - t0) * 1000.0
                    formatted = self._format_groq_error(e)
                    logger.error(
                        f"[groq] FAILED mode={mode_label} stream=True model={self.model} duration_ms={dur_ms:.1f} err={type(e).__name__}: {formatted}"
                    )
                    raise LLMInferenceError(formatted) from e

            if stream is None:
                raise LLMInferenceError("Groq streaming connection failed after retries.")

            try:
                async for chunk in stream:
                    delta = chunk.choices[0].delta.content
                    if delta:
                        if not first_token_recorded and timing_callback:
                            timing_callback("llm_ttft_ms", (time.perf_counter() - t0) * 1000.0)
                            first_token_recorded = True
                        emitted_chars += len(delta)
                        yield delta
                dur_ms = (time.perf_counter() - t0) * 1000.0
                logger.info(
                    f"[groq] completed mode={mode_label} stream=True model={self.model} duration_ms={dur_ms:.1f} chars={emitted_chars}"
                )
            except (asyncio.CancelledError, GeneratorExit):
                logger.info(f"[groq] stream cancelled mode={mode_label} chars_emitted={emitted_chars}")
                raise
            except Exception as e:
                dur_ms = (time.perf_counter() - t0) * 1000.0
                formatted = self._format_groq_error(e)
                logger.error(
                    f"[groq] FAILED mode={mode_label} stream=True model={self.model} duration_ms={dur_ms:.1f} err={type(e).__name__}: {formatted}"
                )
                raise LLMInferenceError(formatted) from e
            finally:
                close_fn = getattr(stream, "close", None)
                if callable(close_fn):
                    try:
                        res = close_fn()
                        if asyncio.iscoroutine(res):
                            await res
                    except Exception:
                        pass

    @staticmethod
    def _offline_general_reply(query: str, history: Optional[List[ChatMessage]] = None) -> str:
        low = query.lower().strip()
        if any(k in low for k in ("who are you", "what are you", "your name")):
            return (
                "I'm Ragvion, an AI assistant built to help you have natural conversations, "
                "explore topics, and analyze uploaded documents with grounded citations."
            )
        if any(
            k in low
            for k in (
                "hi",
                "hello",
                "hey",
                "how are you",
                "good morning",
                "good afternoon",
                "good evening",
                "good night",
                "good ragvion",
                "nice ragvion",
                "great ragvion",
                "thank you",
                "thanks",
            )
        ):
            return "Hey! I'm here and ready to help — let me know what you'd like to explore or ask about."
        ctx = f" (continuing from: {history[-2].content[:60]})" if history and len(history) >= 2 else ""
        return f"[Offline Mock Groq Conversational Mode]{ctx}: Here is a general response regarding '{query}'."

    async def generate_general(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        system_prompt_override: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        format_directive: Optional[str] = None,
    ) -> str:
        """Generate a general conversational response using Groq with multi-turn history."""
        if re.fullmatch(r"\s*(?:hi+|hello+|hey+|yo|hola|howdy)[!.,?\s]*", query, re.IGNORECASE):
            return "Hi! What can I help you with?"
        if not self._ensure_live_or_testing():
            return self._offline_general_reply(query, history)

        sys_prompt = system_prompt_override or CONVERSATIONAL_SYSTEM_PROMPT
        if format_directive:
            sys_prompt = f"{sys_prompt}\n\n{format_directive}"
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            *self._build_history_messages(history),
            {"role": "user", "content": query},
        ]
        temp = max(self.temperature, 0.35) if temperature is None else temperature
        return await self._complete_messages(
            messages,
            mode_label="general_chat",
            temperature=temp,
            max_tokens=max_tokens,
        )

    async def generate_general_stream(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        timing_callback: TimingCallback = None,
        system_prompt_override: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        format_directive: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """Stream a general conversational response from Groq with multi-turn history."""
        if re.fullmatch(r"\s*(?:hi+|hello+|hey+|yo|hola|howdy)[!.,?\s]*", query, re.IGNORECASE):
            yield "Hi! What can I help you with?"
            return
        if not self._ensure_live_or_testing():
            mock_text = self._offline_general_reply(query, history)
            for word in mock_text.split(" "):
                yield word + " "
            return

        prompt_started = time.perf_counter()
        sys_prompt = system_prompt_override or CONVERSATIONAL_SYSTEM_PROMPT
        if format_directive:
            sys_prompt = f"{sys_prompt}\n\n{format_directive}"
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            *self._build_history_messages(history),
            {"role": "user", "content": query},
        ]
        if timing_callback:
            timing_callback(
                "prompt_construction_ms", (time.perf_counter() - prompt_started) * 1000.0
            )
        temp = max(self.temperature, 0.35) if temperature is None else temperature
        async for delta in self._stream_messages(
            messages,
            mode_label="general_chat",
            temperature=temp,
            max_tokens=max_tokens,
            timing_callback=timing_callback,
        ):
            yield delta

    @staticmethod
    def _build_fallback_user_message(
        query: str,
        available_filenames: Optional[List[str]] = None,
        fallback_reason: Optional[str] = None,
    ) -> str:
        files_note = (
            f"Uploaded documents checked: {', '.join(available_filenames[:5])}"
            if available_filenames
            else "Uploaded documents in the active workspace were checked."
        )
        reason_note = f"\n[Fallback reason: {fallback_reason}]" if fallback_reason else ""
        return f"[{files_note}]{reason_note}\n\nUser question: {query}"

    async def generate_general_fallback(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        available_filenames: Optional[List[str]] = None,
        fallback_reason: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        format_directive: Optional[str] = None,
    ) -> str:
        """Generate a clearly labeled general AI knowledge answer after insufficient doc retrieval."""
        if not self._ensure_live_or_testing():
            return (
                "General AI knowledge: Your uploaded documents did not contain sufficient verified evidence "
                f"for '{query[:120]}'. The actual organization-specific value or policy cannot be verified "
                "from the uploaded documents."
            )

        user_msg = self._build_fallback_user_message(
            query=query,
            available_filenames=available_filenames,
            fallback_reason=fallback_reason,
        )
        sys_prompt = GENERAL_FALLBACK_SYSTEM_PROMPT
        if format_directive:
            sys_prompt = f"{sys_prompt}\n\n{format_directive}"
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            *self._build_history_messages(history, limit=8),
            {"role": "user", "content": user_msg},
        ]
        temp = max(self.temperature, 0.3) if temperature is None else temperature
        return await self._complete_messages(
            messages,
            mode_label="general_fallback",
            temperature=temp,
            max_tokens=max_tokens,
        )

    async def generate_general_fallback_stream(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        available_filenames: Optional[List[str]] = None,
        fallback_reason: Optional[str] = None,
        timing_callback: TimingCallback = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        format_directive: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """Stream a source-aware general AI knowledge fallback answer after insufficient retrieval."""
        if not self._ensure_live_or_testing():
            text = await self.generate_general_fallback(
                query=query,
                history=history,
                available_filenames=available_filenames,
                fallback_reason=fallback_reason,
            )
            for word in text.split(" "):
                yield word + " "
            return

        prompt_started = time.perf_counter()
        user_msg = self._build_fallback_user_message(
            query=query,
            available_filenames=available_filenames,
            fallback_reason=fallback_reason,
        )
        sys_prompt = GENERAL_FALLBACK_SYSTEM_PROMPT
        if format_directive:
            sys_prompt = f"{sys_prompt}\n\n{format_directive}"
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            *self._build_history_messages(history, limit=8),
            {"role": "user", "content": user_msg},
        ]
        if timing_callback:
            timing_callback(
                "prompt_construction_ms", (time.perf_counter() - prompt_started) * 1000.0
            )
        temp = max(self.temperature, 0.3) if temperature is None else temperature
        async for delta in self._stream_messages(
            messages,
            mode_label="general_fallback",
            temperature=temp,
            max_tokens=max_tokens,
            timing_callback=timing_callback,
        ):
            yield delta

    async def generate_conversational_gap(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        available_filenames: Optional[List[str]] = None,
        strict_mode: bool = False,
    ) -> str:
        """Generate an insufficient-evidence acknowledgment when uploaded docs lack evidence."""
        if not self._ensure_live_or_testing():
            if strict_mode:
                return "INSUFFICIENT_EVIDENCE: Based on the provided documents, I do not have enough relevant information to answer this question."
            return "Based on the provided documents, I do not have enough relevant information to answer this question."

        files_note = (
            f"Uploaded documents checked: {', '.join(available_filenames[:5])}"
            if available_filenames
            else "Uploaded documents in the active workspace were searched."
        )
        user_msg = f"[{files_note}]\n\nUser question: {query}"
        sys_prompt = STRICT_INSUFFICIENT_EVIDENCE_PROMPT if strict_mode else CONVERSATIONAL_GAP_SYSTEM_PROMPT
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            *self._build_history_messages(history, limit=8),
            {"role": "user", "content": user_msg},
        ]
        temp = 0.0 if strict_mode else max(self.temperature, 0.25)
        return await self._complete_messages(messages, mode_label="strict_gap" if strict_mode else "rag_gap", temperature=temp)

    async def generate_conversational_gap_stream(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        available_filenames: Optional[List[str]] = None,
        strict_mode: bool = False,
    ) -> AsyncIterator[str]:
        """Stream an insufficient-evidence acknowledgment when uploaded docs lack evidence."""
        if not self._ensure_live_or_testing():
            if strict_mode:
                yield "INSUFFICIENT_EVIDENCE: Based on the provided documents, I do not have enough relevant information to answer this question."
            else:
                yield "Based on the provided documents, I do not have enough relevant information to answer this question."
            return

        files_note = (
            f"Uploaded documents checked: {', '.join(available_filenames[:5])}"
            if available_filenames
            else "Uploaded documents in the active workspace were searched."
        )
        user_msg = f"[{files_note}]\n\nUser question: {query}"
        sys_prompt = STRICT_INSUFFICIENT_EVIDENCE_PROMPT if strict_mode else CONVERSATIONAL_GAP_SYSTEM_PROMPT
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            *self._build_history_messages(history, limit=8),
            {"role": "user", "content": user_msg},
        ]
        temp = 0.0 if strict_mode else max(self.temperature, 0.25)
        async for delta in self._stream_messages(messages, mode_label="strict_gap" if strict_mode else "rag_gap", temperature=temp):
            yield delta

    async def generate(
        self,
        query: str,
        context_chunks: List[RetrievedChunk],
        history: Optional[List[ChatMessage]] = None,
        hybrid_mode: bool = False,
        allow_hybrid_fallback: bool = False,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        format_directive: Optional[str] = None,
    ) -> str:
        """Generate a grounded RAG text answer for the user query using retrieved context."""
        if not self._ensure_live_or_testing():
            if not context_chunks:
                return "Based on the provided documents, I do not have enough information to answer this question."
            top_source = context_chunks[0]
            excerpt = top_source.text[:200].strip()
            return (
                f"[Offline Mock LLM Mode]: Evidence retrieved from '{top_source.filename}'.\n\n"
                f"{excerpt} [Source 1]"
            )

        context_str = format_context_passages(context_chunks)
        user_content = build_rag_user_prompt(query=query, context=context_str)
        sys_prompt = resolve_rag_system_prompt(
            base_grounding_prompt=SYSTEM_GROUNDING_PROMPT,
            hybrid_grounding_prompt=HYBRID_GROUNDING_PROMPT,
            hybrid_mode=hybrid_mode,
            allow_hybrid_fallback=allow_hybrid_fallback,
            strict_grounding_prompt=STRICT_DOCUMENT_SYSTEM_PROMPT,
        )
        if format_directive:
            sys_prompt = f"{sys_prompt}\n\n{format_directive}"
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            *self._build_history_messages(history, limit=8),
            {"role": "user", "content": user_content},
        ]
        return await self._complete_messages(
            messages,
            mode_label="rag_hybrid" if (hybrid_mode or allow_hybrid_fallback) else "rag",
            temperature=temperature,
            max_tokens=max_tokens,
        )

    async def generate_prompt(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        model_override: Optional[str] = None,
        max_tokens: Optional[int] = None,
        timeout: float = 15.0,
    ) -> str:
        """Generate text directly from raw prompt string for transformations and follow-ups."""
        if not self._ensure_live_or_testing():
            return "[Offline Mock LLM Mode]: Prompt generation evaluated."

        assert self._client is not None
        target_model = model_override or self.model
        eff_max = max_tokens or self.max_tokens
        sys_content = system_prompt or "You are a helpful assistant."
        messages = [
            {"role": "system", "content": sys_content},
            {"role": "user", "content": prompt},
        ]
        sem = _get_groq_semaphore()
        max_attempts = get_settings().GROQ_MAX_RETRIES + 1
        max_rate_limit_retries = get_settings().GROQ_MAX_RATE_LIMIT_RETRIES

        for attempt in range(max_attempts):
            try:
                async with sem:
                    response = await self._create_completion(
                        messages=messages,  # type: ignore[arg-type]
                        stream=False,
                        timeout=timeout,
                        **self._completion_kwargs(target_model, temperature, eff_max),
                    )
                return response.choices[0].message.content or ""
            except Exception as e:
                if "model_not_found" in str(e).lower() or "404" in str(e):
                    alt = await self._discover_fallback_model(target_model)
                    if alt:
                        if model_override:
                            self._resolved_fast_model = alt
                        else:
                            self.model = alt
                        async with sem:
                            response = await self._create_completion(
                                messages=messages,  # type: ignore[arg-type]
                                stream=False,
                                timeout=timeout,
                                **self._completion_kwargs(alt, temperature, eff_max),
                            )
                        return response.choices[0].message.content or ""
                if _is_rate_limit_error(e):
                    _register_groq_cooldown(_extract_retry_after(e, 2.0))
                retry_limit = max_rate_limit_retries if _is_rate_limit_error(e) else max_attempts - 1
                if _is_retryable_provider_error(e) and attempt < retry_limit:
                    base_delay = min((2 ** attempt) + random.uniform(0.1, 0.8), 30.0)
                    delay = _extract_retry_after(e, base_delay)
                    if _is_rate_limit_error(e):
                        _register_groq_cooldown(delay)
                    logger.warning(
                        f"[groq] Rate limit in generate_prompt (attempt {attempt + 1}/{retry_limit + 1}). Backing off for {delay:.2f}s..."
                    )
                    await asyncio.sleep(delay)
                    continue

                raise LLMInferenceError(self._format_groq_error(e)) from e

        raise LLMInferenceError("Groq LLM service rate limit exceeded in prompt generation.")

    async def generate_stream(
        self,
        query: str,
        context_chunks: List[RetrievedChunk],
        history: Optional[List[ChatMessage]] = None,
        timing_callback: TimingCallback = None,
        hybrid_mode: bool = False,
        allow_hybrid_fallback: bool = False,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        format_directive: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """Stream grounded RAG tokens in real time from Groq LPU."""
        if not self._ensure_live_or_testing():
            full_mock = await self.generate(
                query,
                context_chunks,
                history=history,
                hybrid_mode=hybrid_mode,
                allow_hybrid_fallback=allow_hybrid_fallback,
            )
            for word in full_mock.split(" "):
                yield word + " "
            return

        prompt_started = time.perf_counter()
        context_str = format_context_passages(context_chunks)
        user_content = build_rag_user_prompt(query=query, context=context_str)
        sys_prompt = resolve_rag_system_prompt(
            base_grounding_prompt=SYSTEM_GROUNDING_PROMPT,
            hybrid_grounding_prompt=HYBRID_GROUNDING_PROMPT,
            hybrid_mode=hybrid_mode,
            allow_hybrid_fallback=allow_hybrid_fallback,
            strict_grounding_prompt=STRICT_DOCUMENT_SYSTEM_PROMPT,
        )
        if format_directive:
            sys_prompt = f"{sys_prompt}\n\n{format_directive}"
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            *self._build_history_messages(history, limit=8),
            {"role": "user", "content": user_content},
        ]
        if timing_callback:
            timing_callback("prompt_construction_ms", (time.perf_counter() - prompt_started) * 1000.0)
        async for delta in self._stream_messages(
            messages,
            mode_label="rag_hybrid" if (hybrid_mode or allow_hybrid_fallback) else "rag",
            temperature=temperature,
            max_tokens=max_tokens,
            timing_callback=timing_callback,
        ):
            yield delta
