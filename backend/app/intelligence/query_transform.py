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

_COMPARISON_TRIGGER_RE = re.compile(
    r"\b(?:compar(?:e|ed|ing|ison)|contrast|differ(?:ence|ences)?|versus|vs\.?)\b"
    r"|\bbetween\s+.{3,80}?\s+and\s+.{3,80}",
    flags=re.IGNORECASE,
)


def detect_comparison_or_compound_query(query: str) -> bool:
    """Return True if a query explicitly compares multiple concepts/docs or asks multi-part questions."""
    cleaned = (query or "").strip()
    if not cleaned:
        return False
    if _COMPARISON_TRIGGER_RE.search(cleaned):
        return True
    # Count distinct interrogative clauses (ignore emphatic double/triple question marks like "page number ??")
    question_clauses = [q.strip() for q in re.findall(r"[^?]+\?+", cleaned) if len(re.findall(r"\b\w+\b", q)) >= 2]
    if len(question_clauses) >= 2:
        return True
    return False


def heuristic_decompose_query(query: str) -> List[str]:
    """Deterministically split comparison or compound queries without breaking '&' titles."""
    cleaned = (query or "").strip()
    if not cleaned:
        return []

    # 1. Explicit comparison connectors (preserve '&' inside document titles like 'Security & Data Handling')
    primary_delimiters = [
        r"\s+\bcompar(?:e|ed|ing)\s+(?:to|with)\b\s+",
        r"\s+\bversus\b\s+",
        r"\s+\bvs\.?\b\s+",
        r"\s+\brelative\s+to\b\s+",
        r"\s+\bdiffers?\s+from\b\s+",
    ]
    for delim in primary_delimiters:
        parts = re.split(delim, cleaned, flags=re.IGNORECASE)
        if len(parts) > 1:
            normalized_parts: List[str] = []
            for p in parts:
                trimmed = re.sub(
                    r"^(?:how\s+(?:does|do|is|are)|what\s+(?:is|are)|please\s+|can\s+you\s+|compare\s+)+",
                    "",
                    p.strip(),
                    flags=re.IGNORECASE,
                ).strip(" ?.,;:-")
                if len(trimmed) > 3:
                    normalized_parts.append(trimmed + "?")
            if len(normalized_parts) >= 2:
                return normalized_parts

    # 2. "difference between X and Y"
    between_match = re.search(
        r"\b(?:differences?|contrast|compare|comparison)\s+between\s+(.+)",
        cleaned,
        flags=re.IGNORECASE,
    )
    if between_match:
        tail = between_match.group(1).strip().rstrip("?")
        and_parts = re.split(r"\s+\band\b\s+", tail, flags=re.IGNORECASE)
        if len(and_parts) == 2 and all(len(p.strip()) > 3 for p in and_parts):
            return [p.strip().rstrip("?") + "?" for p in and_parts]

    # 3. General "X and Y" only when each side is substantive and does not look like a title noun phrase
    and_parts = re.split(r"\s+\band\b\s+", cleaned, flags=re.IGNORECASE)
    if len(and_parts) >= 2:
        substantive = [
            p.strip().rstrip("?") + "?"
            for p in and_parts
            if len(re.findall(r"\b\w+\b", p)) >= 3
        ]
        if len(substantive) >= 2:
            return substantive

    return [cleaned]


class QueryTransformer:
    """Advanced query transformation and expansion service."""

    def __init__(self, llm_client: Optional[GroqLLMClient] = None) -> None:
        """Initialize query transformer with LLM client."""
        self.llm = llm_client or GroqLLMClient()

    async def rewrite_query(self, query: str, history: Optional[List[ChatMessage]] = None) -> str:
        """Resolve pronouns/follow-ups and strip formatting directives into a focused retrieval query.

        Args:
            query: The latest user input message.
            history: Preceding conversation turns.

        Returns:
            Standalone rewritten search query.
        """
        from app.intelligence.conversation_context import resolve_conversation_context
        from app.intelligence.response_intelligence import analyze_response_intent

        raw_query = (query or "").strip()
        spec = analyze_response_intent(raw_query)
        subject_query = spec.retrieval_query or raw_query

        if history:
            resolution = resolve_conversation_context(query=raw_query, history=history)
            if resolution.reference_type == "historical_citation_lookup":
                return (
                    resolution.rewritten_standalone_query
                    or "Identify the original source document and page number cited in the immediately preceding assistant response."
                )

        if not history:
            return subject_query if subject_query and subject_query != raw_query else raw_query

        # Format history turns for context
        formatted_history = "\n".join(
            f"{msg.role.upper()}: {msg.content[:500]}" for msg in history[-6:]
        )

        prompt = (
            "You are an AI search query optimizer for a Retrieval-Augmented Generation system. "
            "Given the dialogue history and the latest user follow-up message, produce a concise, standalone "
            "document search query containing the core topic, entities, and factual question.\n"
            "Rules:\n"
            "- Resolve pronouns ('it', 'they', 'this', 'that', 'its') AND implicit follow-ups "
            "(e.g., 'Give me a detailed explanation', 'Why do we need it?', 'Give an example in Python', 'Return as JSON') "
            "using the main topic discussed in the previous conversation turns.\n"
            "- Strip output formatting instructions (such as 'in JSON format', 'in detail', 'with Python code', "
            "'in simple words', 'in a markdown table') so the search query matches document content cleanly.\n"
            "- Do NOT answer the question. Return ONLY the rewritten search query with no commentary or quotes.\n\n"
            f"Conversation History:\n{formatted_history}\n\n"
            f"Latest User Message: {raw_query}\n\n"
            "Standalone Search Query:"
        )

        try:
            if not self.llm.is_live or self.llm.client is None:
                return self._heuristic_rewrite(raw_query, history)

            raw = await self.llm.generate_prompt(
                prompt=prompt,
                temperature=0.0,
                model_override=self.llm.fast_model,
                max_tokens=256,
                timeout=12.0,
            )
            rewritten = raw.strip()
            rewritten = re.sub(r'^["\']|["\']$', '', rewritten).strip()
            # Production safety net: if the LLM echoed an unresolved follow-up without domain nouns,
            # recover the topic deterministically from conversation history.
            rewritten_spec = analyze_response_intent(rewritten)
            if rewritten and history:
                from app.guardrails.relevance import STOPWORDS
                domain_tokens = [
                    t for t in re.findall(r"\b\w+\b", rewritten.lower())
                    if len(t) >= 3 and t not in STOPWORDS and t not in {"it", "its", "this", "that", "they", "them", "their"}
                ]
                if not domain_tokens or rewritten_spec.is_follow_up_instruction and rewritten.lower() == raw_query.lower():
                    rewritten = self._heuristic_rewrite(raw_query, history)
            logger.info(f"Query rewritten: '{query}' -> '{rewritten}'")
            return rewritten or subject_query or raw_query
        except Exception as e:
            logger.warning(f"Query rewrite LLM call failed ({e}). Using heuristic rewrite.")
            return self._heuristic_rewrite(raw_query, history)

    def _heuristic_rewrite(self, query: str, history: List[ChatMessage]) -> str:
        """Heuristic coreference and implicit follow-up resolution for test and offline environments."""
        from app.intelligence.response_intelligence import analyze_response_intent

        hist_dicts = [{"role": m.role, "content": m.content} for m in history]
        spec = analyze_response_intent(query, hist_dicts)
        pronouns = {"it", "its", "they", "them", "their", "theirs", "this", "that", "these", "those"}
        words = set(re.findall(r"\b\w+\b", query.lower()))
        needs_topic_carryover = bool(words.intersection(pronouns)) or spec.is_follow_up_instruction

        if needs_topic_carryover and history:
            from app.intelligence.conversation_context import resolve_conversation_context

            resolution = resolve_conversation_context(query=query, history=history)
            if resolution.reference_type == "historical_citation_lookup":
                return (
                    resolution.rewritten_standalone_query
                    or "Identify the original source document and page number cited in the immediately preceding assistant response."
                )

            # Find most recent substantive user topic (skipping pure follow-up directives like "Elaborate")
            user_msgs = [m.content.strip() for m in history if m.role == "user" and m.content.strip()]
            chosen_topic = ""
            for prev in reversed(user_msgs):
                prev_spec = analyze_response_intent(prev)
                if not prev_spec.is_follow_up_instruction or len(prev_spec.retrieval_query.split()) >= 2:
                    chosen_topic = prev_spec.retrieval_query.strip().rstrip("?")
                    if chosen_topic:
                        break
            if not chosen_topic and user_msgs:
                chosen_topic = user_msgs[-1].strip().rstrip("?")
            assistant_anchor = ""
            if resolution.referenced_message_text:
                assistant_anchor = resolution.referenced_message_text.strip().rstrip("?")[:140]
            if chosen_topic:
                subj = (spec.retrieval_query or "").strip().rstrip("?")
                if not subj or subj.lower() == query.lower() and spec.is_follow_up_instruction:
                    # Pure meta instruction like "Give me a detailed explanation"
                    if len(subj.split()) <= 5 and not set(re.findall(r"\b[a-z]{4,}\b", subj.lower())) - {"give", "detailed", "explanation", "explain", "detail", "more", "example", "examples", "python", "json", "simple", "words", "summary", "summarize", "why", "need"}:
                        return f"{chosen_topic} ({assistant_anchor})" if assistant_anchor else chosen_topic
                combined_topic = f"{chosen_topic} ({assistant_anchor})" if assistant_anchor else chosen_topic
                return f"{combined_topic} - {subj or query}".strip()
            if assistant_anchor:
                return f"{assistant_anchor} - {spec.retrieval_query or query}".strip()
        return spec.retrieval_query or query

    async def decompose_query(self, query: str) -> List[str]:
        """Decompose a complex or multi-aspect query into 2 to 3 atomic sub-queries.
        
        Args:
            query: Multi-faceted question (e.g. comparison, multi-hop).
            
        Returns:
            List of individual sub-queries.
        """
        prompt = (
            "Decompose the following complex or comparative question into 2 to 3 distinct, atomic sub-questions "
            "that can be searched independently in a document store. "
            "Preserve all specific numbers, timeframes, policy names, and document names verbatim in their matching sub-question.\n"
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
            if len(sub_queries) >= 2:
                return sub_queries
            if detect_comparison_or_compound_query(query):
                heuristic_parts = self._heuristic_decompose(query)
                if len(heuristic_parts) >= 2:
                    return heuristic_parts
            return sub_queries if sub_queries else [query]
        except Exception as e:
            logger.warning(f"Decomposition failed ({e}). Using heuristic fallback.")
            return self._heuristic_decompose(query)

    def _heuristic_decompose(self, query: str) -> List[str]:
        """Heuristic decomposition splitting on comparison and conjunction delimiters."""
        return heuristic_decompose_query(query)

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
