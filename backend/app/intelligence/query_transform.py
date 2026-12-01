"""Query Intelligence and Transformation Engine.

Implements query rewriting (coreference resolution), query decomposition,
Hypothetical Document Embeddings (HyDE), step-back prompting, and multi-query expansion
using LLM prompting with resilient offline heuristic fallbacks.
"""

import re
from typing import List, Optional
from app.core.logging import get_logger
from app.generation.groq_client import GroqLLMClient
from app.schemas.chat import ChatMessage

logger = get_logger(__name__)


class QueryTransformer:
    """Advanced query transformation and expansion service."""

    def __init__(self, llm_client: Optional[GroqLLMClient] = None) -> None:
        """Initialize query transformer with LLM client."""
        self.llm = llm_client or GroqLLMClient()

    async def rewrite_query(self, query: str, history: Optional[List[ChatMessage]] = None) -> str:
        """Resolve pronouns and contextual references into a self-contained standalone search query.
        
        Args:
            query: The latest user input message.
            history: Preceding conversation turns.
            
        Returns:
            Standalone rewritten search query.
        """
        if not history:
            return query.strip()

        # Format history turns for context
        formatted_history = "\n".join(
            f"{msg.role.upper()}: {msg.content}" for msg in history[-6:]
        )

        prompt = (
            "You are an AI search query optimizer. Given the dialogue history and the latest user query, "
            "reformulate the latest query into an independent, standalone search question that resolves all "
            "pronouns ('it', 'they', 'this', 'that', 'its') and implicit references. "
            "Do NOT answer the question. Return ONLY the rewritten question string with no commentary or quotes.\n\n"
            f"Conversation History:\n{formatted_history}\n\n"
            f"Latest Query: {query}\n\n"
            "Standalone Query:"
        )

        try:
            if not self.llm.is_live or self.llm.client is None:
                return self._heuristic_rewrite(query, history)

            raw = await self.llm.generate_prompt(
                prompt=prompt,
                temperature=0.0,
                model_override=self.llm.fast_model,
                max_tokens=256,
                timeout=12.0,
            )
            rewritten = raw.strip()
            rewritten = re.sub(r'^["\']|["\']$', '', rewritten).strip()
            logger.info(f"Query rewritten: '{query}' -> '{rewritten}'")
            return rewritten or query
        except Exception as e:
            logger.warning(f"Query rewrite LLM call failed ({e}). Using heuristic rewrite.")
            return self._heuristic_rewrite(query, history)

    def _heuristic_rewrite(self, query: str, history: List[ChatMessage]) -> str:
        """Heuristic coreference resolution for test and offline environments."""
        pronouns = {"it", "its", "they", "them", "their", "this", "that", "these", "those"}
        words = set(re.findall(r"\b\w+\b", query.lower()))
        if words.intersection(pronouns) and history:
            # Find the most recent user question or significant nouns from last turn
            last_user_msgs = [m.content for m in history if m.role == "user"]
            if last_user_msgs:
                last_topic = last_user_msgs[-1].strip().rstrip("?")
                return f"{last_topic} - {query}"
        return query

    async def decompose_query(self, query: str) -> List[str]:
        """Decompose a complex or multi-aspect query into 2 to 3 atomic sub-queries.
        
        Args:
            query: Multi-faceted question (e.g. comparison, multi-hop).
            
        Returns:
            List of individual sub-queries.
        """
        prompt = (
            "Decompose the following complex or comparative question into 2 to 3 distinct, atomic sub-questions "
            "that can be searched independently in a document store.\n"
            "Return ONLY the sub-questions, one per line. Do not number them or add preamble.\n\n"
            f"Question: {query}\n\n"
            "Sub-questions:"
        )

        try:
            if not self.llm.is_live or self.llm.client is None:
                return self._heuristic_decompose(query)

            raw = await self.llm.generate_prompt(
                prompt=prompt,
                temperature=0.0,
                model_override=self.llm.fast_model,
                max_tokens=300,
                timeout=12.0,
            )
            lines = [
                re.sub(r"^[-*\d.\s]+", "", line).strip()
                for line in raw.strip().split("\n")
                if line.strip()
            ]
            sub_queries = [l for l in lines if len(l) > 5]
            return sub_queries if sub_queries else [query]
        except Exception as e:
            logger.warning(f"Decomposition failed ({e}). Using heuristic fallback.")
            return self._heuristic_decompose(query)

    def _heuristic_decompose(self, query: str) -> List[str]:
        """Heuristic decomposition splitting on comparison and conjunction delimiters."""
        delimiters = [r"\bvs\b", r"\bversus\b", r"\bcompared to\b", r"\band\b"]
        for delim in delimiters:
            parts = re.split(delim, query, flags=re.IGNORECASE)
            if len(parts) > 1:
                return [p.strip().rstrip("?") + "?" for p in parts if len(p.strip()) > 3]
        return [query]

    async def generate_hyde(self, query: str) -> str:
        """Generate a synthetic hypothetical answering document (HyDE) for dense vector alignment.
        
        Args:
            query: User search query.
            
        Returns:
            Hypothetical passage text that would answer the query.
        """
        prompt = (
            "Write a factual, informative passage that directly answers the question below. "
            "Include technical terminology and specific details as if this was an excerpt from an official manual.\n\n"
            f"Question: {query}\n\n"
            "Passage:"
        )

        try:
            if not self.llm.is_live or self.llm.client is None:
                return f"Detailed technical explanation answering: {query} with architectural mechanisms and components."

            raw = await self.llm.generate_prompt(
                prompt=prompt,
                temperature=0.3,
                model_override=self.llm.fast_model,
                max_tokens=320,
                timeout=12.0,
            )
            passage = raw.strip()
            logger.info(f"HyDE document generated ({len(passage)} chars)")
            return passage or query
        except Exception as e:
            logger.warning(f"HyDE generation failed ({e}). Using heuristic fallback.")
            return f"Detailed technical specifications and architectural details for: {query}"

    async def generate_step_back_query(self, query: str) -> str:
        """Derive a broader, foundational conceptual query from a specific technical question.
        
        Args:
            query: Specific technical question.
            
        Returns:
            Higher-level conceptual question.
        """
        prompt = (
            "You are an expert at problem abstraction. Given a specific technical question, "
            "generate a higher-level, broader 'step-back' question that addresses the foundational "
            "principles, architecture, or underlying concept.\n"
            "Return ONLY the step-back question, nothing else.\n\n"
            f"Specific Question: {query}\n\n"
            "Step-Back Question:"
        )

        try:
            if not self.llm.is_live or self.llm.client is None:
                return f"What are the foundational concepts and underlying architecture of {query}?"

            raw = await self.llm.generate_prompt(
                prompt=prompt,
                temperature=0.0,
                model_override=self.llm.fast_model,
                max_tokens=256,
                timeout=12.0,
            )
            step_back = raw.strip()
            step_back = re.sub(r'^["\']|["\']$', '', step_back).strip()
            logger.info(f"Step-back query generated: '{query}' -> '{step_back}'")
            return step_back or query
        except Exception as e:
            logger.warning(f"Step-back generation failed ({e}). Using fallback.")
            return f"What are the core principles behind {query}?"

    async def generate_multi_queries(self, query: str, count: int = 3) -> List[str]:
        """Generate multiple perspective variations of a query for multi-query retrieval.
        
        Args:
            query: Original user query.
            count: Number of query variations to generate.
            
        Returns:
            List containing original query and generated variations.
        """
        prompt = (
            f"Generate {count} different search query variations or rephrasings for the following question "
            "to maximize retrieval recall from different document viewpoints.\n"
            "Return ONLY the queries, one per line. Do not number them.\n\n"
            f"Question: {query}\n\n"
            "Variations:"
        )

        try:
            if not self.llm.is_live or self.llm.client is None:
                return [query, f"{query} overview", f"{query} technical architecture"]

            raw = await self.llm.generate_prompt(
                prompt=prompt,
                temperature=0.4,
                model_override=self.llm.fast_model,
                max_tokens=300,
                timeout=12.0,
            )
            lines = [
                re.sub(r"^[-*\d.\s]+", "", line).strip()
                for line in raw.strip().split("\n")
                if line.strip()
            ]
            queries = [query] + [l for l in lines if l and l != query]
            return queries[: count + 1]
        except Exception as e:
            logger.warning(f"Multi-query generation failed ({e}). Using fallback.")
            return [query, f"{query} details", f"{query} architecture"]
