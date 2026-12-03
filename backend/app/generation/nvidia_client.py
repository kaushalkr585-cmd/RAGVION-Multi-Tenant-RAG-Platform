"""NVIDIA NIM client for benchmark answer generation and evaluation judging."""

import asyncio
import random
from typing import Any, Dict, Optional

import httpx

from app.core.config import get_settings
from app.core.errors import LLMInferenceError
from app.generation.prompt_templates import (
    CONVERSATIONAL_GAP_SYSTEM_PROMPT,
    CONVERSATIONAL_SYSTEM_PROMPT,
    SYSTEM_GROUNDING_PROMPT,
    build_rag_user_prompt,
    format_context_passages,
)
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
        self._client = httpx.AsyncClient(
            timeout=self.timeout,
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
        )

    async def aclose(self) -> None:
        """Close the pooled HTTP connections during service shutdown."""
        await self._client.aclose()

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

    async def generate(
        self,
        query: str,
        context_chunks: list[RetrievedChunk],
        history: Optional[list[ChatMessage]] = None,
    ) -> str:
        """Generate a grounded answer for a RAG benchmark case."""
        prompt = build_rag_user_prompt(
            query=query,
            context=format_context_passages(context_chunks),
        )
        history_text = "\n\n".join(
            f"{message['role'].title()}: {message['content']}"
            for message in self._history_messages(history)
        )
        if history_text:
            prompt = f"Conversation history:\n{history_text}\n\n{prompt}"
        return await self.generate_prompt(
            prompt=prompt,
            system_prompt=SYSTEM_GROUNDING_PROMPT,
            temperature=0.1,
            max_tokens=self.max_tokens,
        )

    async def generate_general(self, query: str, history: Optional[list[ChatMessage]] = None) -> str:
        """Generate a conversational answer if a benchmark case routes to general chat."""
        history_text = "\n\n".join(
            f"{message['role'].title()}: {message['content']}"
            for message in self._history_messages(history)
        )
        prompt = f"{history_text}\n\nUser: {query}" if history_text else query
        return await self.generate_prompt(prompt=prompt, system_prompt=CONVERSATIONAL_SYSTEM_PROMPT)

    async def generate_conversational_gap(
        self,
        query: str,
        history: Optional[list[ChatMessage]] = None,
    ) -> str:
        """State that retrieval found no support without fabricating document evidence."""
        history_text = "\n\n".join(
            f"{message['role'].title()}: {message['content']}"
            for message in self._history_messages(history)
        )
        prompt = f"{history_text}\n\nUser question: {query}" if history_text else query
        return await self.generate_prompt(prompt=prompt, system_prompt=CONVERSATIONAL_GAP_SYSTEM_PROMPT)

    async def generate_prompt(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
        **_: Any,
    ) -> str:
        if not self.is_live:
            raise LLMInferenceError("NVIDIA NIM is not configured. Set NVIDIA_API_KEY in backend/.env.")

        messages: list[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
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
            for attempt in range(self.retry_limit + 1):
                try:
                    response = await self._client.post(
                        f"{self.base_url}/chat/completions",
                        headers=headers,
                        json=payload,
                        timeout=timeout or self.timeout,
                    )
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    if attempt >= self.retry_limit:
                        raise LLMInferenceError("Unable to reach NVIDIA NIM for evaluation.") from exc
                    await asyncio.sleep(min(8.0, 0.5 * (2 ** attempt) + random.uniform(0.0, 0.25)))
                    continue
                if response.status_code == 429 or response.status_code >= 500:
                    if attempt >= self.retry_limit:
                        if response.status_code == 429:
                            raise LLMInferenceError("NVIDIA NIM rate limit reached. Check the NVIDIA API limits for this key.")
                        raise LLMInferenceError("NVIDIA NIM is temporarily unavailable. Retry the evaluation later.")
                    retry_after = response.headers.get("Retry-After", "")
                    try:
                        delay = min(30.0, max(0.0, float(retry_after)))
                    except ValueError:
                        delay = min(8.0, 0.5 * (2 ** attempt))
                    await asyncio.sleep(delay + random.uniform(0.0, 0.25))
                    continue
                break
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
