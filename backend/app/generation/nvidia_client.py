"""NVIDIA NIM client for benchmark answer generation and evaluation judging."""

import asyncio
import random
import time
from typing import Any, Dict, Optional
from weakref import WeakKeyDictionary

import httpx

from app.core.config import get_settings
from app.core.errors import LLMInferenceError
from app.generation.prompt_templates import (
    CONVERSATIONAL_GAP_SYSTEM_PROMPT,
    CONVERSATIONAL_SYSTEM_PROMPT,
    GENERAL_FALLBACK_SYSTEM_PROMPT,
    HYBRID_GROUNDING_PROMPT,
    SYSTEM_GROUNDING_PROMPT,
    build_rag_user_prompt,
    format_context_passages,
)
from app.core.knowledge_mode import resolve_rag_system_prompt
from app.schemas.chat import ChatMessage, RetrievedChunk


class NvidiaNemotronClient:
    """Call Nemotron through NVIDIA NIM for evaluation answer generation and judging."""

    provider_name = "nvidia"

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None) -> None:
        settings = get_settings()
        self.api_key = api_key if api_key is not None else settings.NVIDIA_API_KEY
        self.model = model or settings.NVIDIA_NEMOTRON_MODEL
        self.base_url = settings.NVIDIA_NIM_BASE_URL.rstrip("/")
        self.timeout = min(settings.NVIDIA_REQUEST_TIMEOUT_SECONDS, settings.EVALUATION_REQUEST_TIMEOUT)
        self.max_tokens = settings.NVIDIA_EVALUATION_MAX_TOKENS
        self.retry_limit = settings.EVALUATION_RETRY_LIMIT
        self._clients: WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = WeakKeyDictionary()
        self._client: Optional[httpx.AsyncClient] = None
        self._client_loop: Optional[asyncio.AbstractEventLoop] = None

    def _build_http_client(self, timeout_seconds: Optional[float] = None) -> httpx.AsyncClient:
        req_timeout = float(timeout_seconds or self.timeout)
        return httpx.AsyncClient(
            timeout=httpx.Timeout(
                timeout=req_timeout,
                connect=min(10.0, req_timeout),
                read=req_timeout,
                write=min(15.0, req_timeout),
                pool=min(10.0, req_timeout),
            ),
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
        )

    def _get_client(self) -> httpx.AsyncClient:
        """Return a pooled AsyncClient bound to the currently running event loop."""
        loop = asyncio.get_running_loop()
        if self._client is not None and (
            self._client_loop is None or (self._client_loop is loop and not getattr(self._client, "is_closed", False))
        ):
            self._clients[loop] = self._client
            self._client_loop = loop
            return self._client

        existing = self._clients.get(loop)
        if existing is not None and not getattr(existing, "is_closed", False):
            self._client = existing
            self._client_loop = loop
            return existing

        client = self._build_http_client(self.timeout)
        self._clients[loop] = client
        self._client = client
        self._client_loop = loop
        return client

    async def aclose(self) -> None:
        """Close pooled HTTP connections across event loops during service shutdown."""
        seen: set[int] = set()
        clients_to_close = list(self._clients.values())
        if self._client is not None:
            clients_to_close.append(self._client)
        self._clients.clear()
        self._client = None
        self._client_loop = None
        for client in clients_to_close:
            cid = id(client)
            if cid in seen:
                continue
            seen.add(cid)
            try:
                await client.aclose()
            except Exception:
                pass

    @property
    def is_live(self) -> bool:
        return bool(self.api_key)

    @staticmethod
    def _history_messages(history: Optional[list[ChatMessage]]) -> list[Dict[str, str]]:
        messages: list[Dict[str, str]] = []
        for turn in (history or [])[-8:]:
            role = getattr(turn, "role", None)
            content = getattr(turn, "content", None)
            if role in {"user", "assistant"} and content and str(content).strip():
                messages.append({"role": role, "content": str(content).strip()[:2000]})
        return messages

    @staticmethod
    def _build_checked_files_message(
        query: str,
        available_filenames: Optional[list[str]] = None,
        fallback_reason: Optional[str] = None,
    ) -> str:
        files_note = (
            f"Uploaded documents checked: {', '.join(available_filenames[:5])}"
            if available_filenames
            else "Uploaded documents in the active workspace were searched."
        )
        reason_note = f"\n[Fallback reason: {fallback_reason}]" if fallback_reason else ""
        return f"[{files_note}]{reason_note}\n\nUser question: {query}"

    async def generate(
        self,
        query: str,
        context_chunks: list[RetrievedChunk],
        history: Optional[list[ChatMessage]] = None,
        hybrid_mode: bool = False,
        allow_hybrid_fallback: bool = False,
        **_: Any,
    ) -> str:
        """Generate a grounded answer for a RAG benchmark case."""
        user_content = build_rag_user_prompt(
            query=query,
            context=format_context_passages(context_chunks),
        )
        sys_prompt = resolve_rag_system_prompt(
            base_grounding_prompt=SYSTEM_GROUNDING_PROMPT,
            hybrid_grounding_prompt=HYBRID_GROUNDING_PROMPT,
            hybrid_mode=hybrid_mode,
            allow_hybrid_fallback=allow_hybrid_fallback,
        )
        messages: list[Dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            *self._history_messages(history),
            {"role": "user", "content": user_content},
        ]
        return await self._complete_messages(
            messages,
            temperature=0.1,
            max_tokens=self.max_tokens,
        )

    async def generate_general(
        self,
        query: str,
        history: Optional[list[ChatMessage]] = None,
        system_prompt_override: Optional[str] = None,
        **_: Any,
    ) -> str:
        """Generate a conversational answer if a benchmark case routes to general chat."""
        messages: list[Dict[str, str]] = [
            {"role": "system", "content": system_prompt_override or CONVERSATIONAL_SYSTEM_PROMPT},
            *self._history_messages(history),
            {"role": "user", "content": query},
        ]
        return await self._complete_messages(
            messages,
            temperature=0.35,
            max_tokens=self.max_tokens,
        )

    async def generate_general_fallback(
        self,
        query: str,
        history: Optional[list[ChatMessage]] = None,
        available_filenames: Optional[list[str]] = None,
        fallback_reason: Optional[str] = None,
        **_: Any,
    ) -> str:
        """Generate a labeled general AI knowledge answer after insufficient retrieval."""
        user_msg = self._build_checked_files_message(
            query=query,
            available_filenames=available_filenames,
            fallback_reason=fallback_reason,
        )
        messages: list[Dict[str, str]] = [
            {"role": "system", "content": GENERAL_FALLBACK_SYSTEM_PROMPT},
            *self._history_messages(history),
            {"role": "user", "content": user_msg},
        ]
        return await self._complete_messages(
            messages,
            temperature=0.3,
            max_tokens=self.max_tokens,
        )

    async def generate_conversational_gap(
        self,
        query: str,
        history: Optional[list[ChatMessage]] = None,
        available_filenames: Optional[list[str]] = None,
        **_: Any,
    ) -> str:
        """State that retrieval found no support without fabricating document evidence."""
        user_msg = self._build_checked_files_message(
            query=query,
            available_filenames=available_filenames,
        )
        messages: list[Dict[str, str]] = [
            {"role": "system", "content": CONVERSATIONAL_GAP_SYSTEM_PROMPT},
            *self._history_messages(history),
            {"role": "user", "content": user_msg},
        ]
        return await self._complete_messages(
            messages,
            temperature=0.35,
            max_tokens=self.max_tokens,
        )

    async def generate_prompt(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
        **_: Any,
    ) -> str:
        messages: list[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return await self._complete_messages(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )

    async def _complete_messages(
        self,
        messages: list[Dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
    ) -> str:
        if not self.is_live:
            raise LLMInferenceError("NVIDIA NIM is not configured. Set NVIDIA_API_KEY in backend/.env.")

        req_timeout = float(timeout or self.timeout)
        retry_wall_budget = max(req_timeout, min(110.0, req_timeout * 1.75))
        started_mono = time.monotonic()

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens or self.max_tokens,
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": False,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        try:
            client = self._get_client()
            response: Optional[httpx.Response] = None
            for attempt in range(self.retry_limit + 1):
                elapsed = time.monotonic() - started_mono
                remaining_budget = max(5.0, retry_wall_budget - elapsed) if attempt > 0 else req_timeout
                attempt_timeout = min(req_timeout, remaining_budget)
                try:
                    response = await client.post(
                        f"{self.base_url}/chat/completions",
                        headers=headers,
                        json=payload,
                        timeout=attempt_timeout,
                    )
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    delay = min(8.0, 0.5 * (2 ** attempt) + random.uniform(0.0, 0.25))
                    if attempt >= self.retry_limit or (time.monotonic() - started_mono + delay + 5.0) >= retry_wall_budget:
                        raise LLMInferenceError("Unable to reach NVIDIA NIM for evaluation.") from exc
                    await asyncio.sleep(delay)
                    continue
                if response.status_code == 429 or response.status_code >= 500:
                    retry_after = response.headers.get("Retry-After", "")
                    try:
                        delay = min(30.0, max(0.0, float(retry_after)))
                    except ValueError:
                        delay = min(8.0, 0.5 * (2 ** attempt))
                    delay += random.uniform(0.0, 0.25)
                    if attempt >= self.retry_limit or (time.monotonic() - started_mono + delay + 5.0) >= retry_wall_budget:
                        if response.status_code == 429:
                            raise LLMInferenceError("NVIDIA NIM rate limit reached. Check the NVIDIA API limits for this key.")
                        raise LLMInferenceError("NVIDIA NIM is temporarily unavailable. Retry the evaluation later.")
                    await asyncio.sleep(delay)
                    continue
                break
            if response is None:
                raise LLMInferenceError("Unable to reach NVIDIA NIM for evaluation.")
            if response.status_code in {401, 403}:
                raise LLMInferenceError("NVIDIA NIM authentication failed. Verify NVIDIA_API_KEY.")
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"].get("content")
            if not isinstance(content, str) or not content.strip():
                raise LLMInferenceError("NVIDIA NIM returned an empty evaluation response.")
            return content
        except LLMInferenceError:
            raise
        except httpx.HTTPError as exc:
            raise LLMInferenceError("Unable to reach NVIDIA NIM for evaluation.") from exc
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMInferenceError("NVIDIA NIM returned an invalid chat completion response.") from exc
