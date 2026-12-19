"""Conversation Memory and Context Window Management (with DB Hydration).

Maintains multi-turn conversation sessions, hydrates from PostgreSQL/SQLite when needed,
applies sliding window context truncation, and synthesizes context-aware follow-up questions.
"""

from collections import OrderedDict
import re
from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.database import SessionLocal
from app.db.models import Conversation, MessageRecord
from app.generation.groq_client import GroqLLMClient
from app.schemas.chat import ChatMessage, RetrievedChunk
from app.schemas.guardrails import CitationItem

logger = get_logger(__name__)


class ConversationMemoryManager:
    """Thread-safe dialogue memory with automatic DB hydration and sliding window truncation."""

    _MEMORY_SCAN_LIMIT = 1000
    _MEMORY_EXCHANGE_LIMIT = 2
    _MEMORY_MESSAGE_LIMIT = 900
    _STOP_WORDS = {
        "a",
        "about",
        "after",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "being",
        "but",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "here",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "ours",
        "she",
        "so",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
    _MEMORY_CUES = {
        "ago",
        "ask",
        "before",
        "chat",
        "conversation",
        "day",
        "discuss",
        "earlier",
        "mention",
        "plan",
        "previous",
        "previously",
        "remember",
        "said",
        "talk",
        "told",
        "today",
        "yesterday",
    }

    @classmethod
    def _memory_terms(cls, text: str) -> set[str]:
        terms = set()
        for raw in re.findall(r"[a-z0-9']+", text.lower()):
            word = raw.strip("'")
            if len(word) < 3 or word in cls._STOP_WORDS:
                continue
            if word.endswith("ies") and len(word) > 5:
                word = word[:-3] + "y"
            elif word.endswith("ing") and len(word) > 5:
                word = word[:-3]
                if len(word) > 2 and word[-1] == word[-2]:
                    word = word[:-1]
            elif word.endswith("ed") and len(word) > 4:
                word = word[:-2]
                if len(word) > 2 and word[-1] == word[-2]:
                    word = word[:-1]
            elif word.endswith("s") and len(word) > 4:
                word = word[:-1]
            terms.add(word)
        return terms

    def get_relevant_memory_message(
        self,
        owner_id: str,
        query: str,
        exclude_conversation_id: str,
    ) -> Optional[ChatMessage]:
        """Retrieve a small, relevant excerpt from this user's other saved conversations."""
        query_terms = self._memory_terms(query)
        if not query_terms:
            return None

        try:
            with SessionLocal() as db:
                rows = (
                    db.query(MessageRecord, Conversation.title)
                    .join(
                        Conversation, MessageRecord.conversation_id == Conversation.id
                    )
                    .filter(
                        MessageRecord.owner_id == owner_id,
                        MessageRecord.conversation_id != exclude_conversation_id,
                        Conversation.owner_id == owner_id,
                        Conversation.is_deleted.is_(False),
                        MessageRecord.role.in_(("user", "assistant")),
                    )
                    .order_by(MessageRecord.created_at.desc(), MessageRecord.id.desc())
                    .limit(self._MEMORY_SCAN_LIMIT)
                    .all()
                )
        except Exception as exc:
            logger.debug(f"Cross-conversation memory lookup skipped ({exc}).")
            return None

        if not rows:
            return None

        grouped: Dict[str, List[tuple[MessageRecord, str]]] = {}
        for message, title in reversed(rows):
            grouped.setdefault(message.conversation_id, []).append((message, title))

        query_has_memory_cue = bool(query_terms & self._MEMORY_CUES)
        ranked: List[tuple[float, datetime, str, str, str]] = []
        now = datetime.now(timezone.utc)
        for messages in grouped.values():
            for index, (user_message, title) in enumerate(messages):
                if user_message.role != "user":
                    continue
                assistant_message = None
                for candidate, _ in messages[index + 1 :]:
                    if candidate.role == "user":
                        break
                    if candidate.role == "assistant":
                        assistant_message = candidate
                        break
                if assistant_message is None:
                    continue

                user_terms = self._memory_terms(user_message.content)
                assistant_terms = self._memory_terms(assistant_message.content)
                overlap = query_terms & user_terms
                answer_overlap = query_terms & assistant_terms
                if not overlap and not answer_overlap and not query_has_memory_cue:
                    continue

                age = user_message.created_at
                if age.tzinfo is None:
                    age = age.replace(tzinfo=timezone.utc)
                days_old = max(
                    0.0, (now - age.astimezone(timezone.utc)).total_seconds() / 86400
                )
                recency = max(0.0, 1.0 - days_old / 90.0)
                relevance = (len(overlap) * 2.0) + len(answer_overlap) * 0.5
                if overlap or answer_overlap:
                    relevance /= max(1, len(query_terms))
                elif query_has_memory_cue:
                    relevance = 0.05
                score = relevance + recency * 0.1
                if not overlap and not answer_overlap and score < 0.2:
                    continue
                if score < 0.25:
                    continue
                ranked.append(
                    (
                        score,
                        age,
                        title or "Earlier conversation",
                        user_message.content[: self._MEMORY_MESSAGE_LIMIT],
                        assistant_message.content[: self._MEMORY_MESSAGE_LIMIT],
                    )
                )

        if not ranked:
            return None

        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        selected = ranked[: self._MEMORY_EXCHANGE_LIMIT]
        selected.sort(key=lambda item: item[1])

        from xml.sax.saxutils import escape

        exchanges = []
        for _, created_at, title, user_text, assistant_text in selected:
            date_label = created_at.strftime("%Y-%m-%d")
            safe_title = escape(title, {'"': "&quot;"})
            exchanges.append(
                f'<exchange date="{date_label}" conversation="{safe_title}">\n'
                f"<user_message>{escape(user_text)}</user_message>\n"
                f"<ragvion_reply>{escape(assistant_text)}</ragvion_reply>\n"
                "</exchange>"
            )

        return ChatMessage(
            role="user",
            content=(
                "<saved_conversation_memory>\n"
                "Relevant excerpts from the user's earlier Ragvion conversations. "
                "Use only when they help answer the current question.\n"
                + "\n".join(exchanges)
                + "\n</saved_conversation_memory>"
            ),
        )

    _MAX_CACHED_SESSIONS = 512

    def __init__(self, max_turns: Optional[int] = None) -> None:
        settings = get_settings()
        self.max_turns = max_turns or settings.MAX_CONVERSATION_TURNS
        self._sessions: OrderedDict[str, List[ChatMessage]] = OrderedDict()
        self._session_modes: OrderedDict[str, Literal["general_chat", "rag"]] = OrderedDict()

    def _evict_lru(self, mapping: OrderedDict) -> None:
        while len(mapping) > self._MAX_CACHED_SESSIONS:
            mapping.popitem(last=False)

    def set_last_mode(
        self, conversation_id: str, mode: Literal["general_chat", "rag"]
    ) -> None:
        """Record the routing mode used in the latest completed turn."""
        self._session_modes[conversation_id] = mode
        self._session_modes.move_to_end(conversation_id)
        self._evict_lru(self._session_modes)

    def get_last_mode(
        self, conversation_id: str
    ) -> Optional[Literal["general_chat", "rag"]]:
        """Return cached routing mode, hydrating from persisted DB metadata when needed."""
        if conversation_id in self._session_modes:
            return self._session_modes[conversation_id]
        try:
            with SessionLocal() as db:
                last_row = (
                    db.query(MessageRecord.guardrails_json)
                    .filter(
                        MessageRecord.conversation_id == conversation_id,
                        MessageRecord.role == "assistant",
                    )
                    .order_by(MessageRecord.created_at.desc(), MessageRecord.id.desc())
                    .first()
                )
                if last_row and isinstance(last_row.guardrails_json, dict):
                    stored = last_row.guardrails_json.get("conversation_mode")
                    if stored in ("general_chat", "rag"):
                        self._session_modes[conversation_id] = stored
                        return stored
        except Exception:
            pass
        return None

    def _hydrate_chat_message(self, row: MessageRecord) -> Optional[ChatMessage]:
        """Convert a persisted MessageRecord row into a structured ChatMessage with citations."""
        content = getattr(row, "content", None)
        role = getattr(row, "role", None)
        if not role or not content or not str(content).strip():
            return None

        citations: List[CitationItem] = []
        for raw_cit in (getattr(row, "citations_json", None) or []):
            if isinstance(raw_cit, CitationItem):
                citations.append(raw_cit)
            elif isinstance(raw_cit, dict):
                try:
                    citations.append(CitationItem.model_validate(raw_cit))
                except Exception:
                    continue

        sources: List[RetrievedChunk] = []
        for raw_src in (getattr(row, "sources_json", None) or []):
            if isinstance(raw_src, RetrievedChunk):
                sources.append(raw_src)
            elif isinstance(raw_src, dict):
                try:
                    sources.append(RetrievedChunk.model_validate(raw_src))
                except Exception:
                    continue

        g_meta = getattr(row, "guardrails_json", None) or {}
        if not isinstance(g_meta, dict):
            g_meta = {}
        knowledge_mode = g_meta.get("knowledge_mode_used")
        if knowledge_mode not in ("strict_document", "hybrid_knowledge", "general_ai"):
            knowledge_mode = None
        response_mode = g_meta.get("response_mode")
        if not isinstance(response_mode, str) or not response_mode:
            provenance = g_meta.get("provenance")
            if isinstance(provenance, dict):
                response_mode = provenance.get("answer_source")

        created_at_val = getattr(row, "created_at", None)
        created_iso = created_at_val.isoformat() if hasattr(created_at_val, "isoformat") else None

        return ChatMessage(
            role=role,  # type: ignore[arg-type]
            content=str(content),
            message_id=getattr(row, "id", None),
            citations=citations,
            sources=sources,
            knowledge_mode=knowledge_mode,  # type: ignore[arg-type]
            response_mode=response_mode if isinstance(response_mode, str) else None,
            created_at=created_iso,
        )

    def load_conversation_history(
        self,
        conversation_id: str,
        *,
        owner_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        exclude_message_id: Optional[str] = None,
        max_messages: Optional[int] = None,
        db: Optional[Session] = None,
    ) -> List[ChatMessage]:
        """Load ordered structured conversation turns scoped to tenant/workspace & excluding unfinished turns."""
        if not conversation_id:
            return []
        limit = max_messages or (self.max_turns * 2)

        def _query_rows(session: Session) -> List[MessageRecord]:
            query = (
                session.query(MessageRecord)
                .join(Conversation, MessageRecord.conversation_id == Conversation.id)
                .filter(
                    MessageRecord.conversation_id == conversation_id,
                    Conversation.is_deleted.is_(False),
                    MessageRecord.role.in_(("user", "assistant", "system")),
                )
            )
            if owner_id:
                query = query.filter(
                    Conversation.owner_id == owner_id,
                    MessageRecord.owner_id == owner_id,
                )
            if workspace_id:
                query = query.filter(Conversation.workspace_id == workspace_id)

            return (
                query.order_by(MessageRecord.created_at.desc(), MessageRecord.id.desc())
                .limit(limit + 8)
                .all()
            )

        try:
            if db is not None:
                rows = _query_rows(db)
            else:
                with SessionLocal() as session:
                    rows = _query_rows(session)
            if rows:
                rows.reverse()
                if exclude_message_id:
                    trimmed: List[MessageRecord] = []
                    for r in rows:
                        if r.id == exclude_message_id:
                            break
                        trimmed.append(r)
                    rows = trimmed
                hydrated = [
                    msg
                    for row in rows[-limit:]
                    if (msg := self._hydrate_chat_message(row)) is not None
                ]
                if hydrated:
                    self._sessions[conversation_id] = hydrated
                    return list(hydrated)
        except Exception as exc:
            logger.debug(f"DB structured history load skipped ({exc}).")
        return list(self._sessions.get(conversation_id, []))[-limit:]

    def get_history(
        self,
        conversation_id: str,
        *,
        owner_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        db: Optional[Session] = None,
    ) -> List[ChatMessage]:
        """Retrieve stored dialogue turns with structured citation metadata."""
        if owner_id or workspace_id or db is not None:
            db_history = self.load_conversation_history(
                conversation_id,
                owner_id=owner_id,
                workspace_id=workspace_id,
                db=db,
            )
            if db_history:
                return db_history
        cached = self._sessions.get(conversation_id)
        if cached:
            return list(cached)
        return self.load_conversation_history(conversation_id, db=db)

    def add_turn(
        self,
        conversation_id: str,
        user_message: str,
        assistant_message: str,
        *,
        citations: Optional[List[CitationItem]] = None,
        sources: Optional[List[RetrievedChunk]] = None,
        knowledge_mode: Optional[str] = None,
        response_mode: Optional[str] = None,
        assistant_message_id: Optional[str] = None,
    ) -> List[ChatMessage]:
        """Record a completed exchange in memory cache including citation provenance."""
        if conversation_id not in self._sessions:
            self._sessions[conversation_id] = []

        history = self._sessions[conversation_id]
        history.append(ChatMessage(role="user", content=user_message))
        history.append(
            ChatMessage(
                role="assistant",
                content=assistant_message,
                message_id=assistant_message_id,
                citations=list(citations or []),
                sources=list(sources or []),
                knowledge_mode=knowledge_mode if knowledge_mode in ("strict_document", "hybrid_knowledge", "general_ai") else None,  # type: ignore[arg-type]
                response_mode=response_mode,
            )
        )

        max_messages = self.max_turns * 2
        if len(history) > max_messages:
            self._sessions[conversation_id] = history[-max_messages:]

        return self._sessions[conversation_id]

    def attach_last_turn_metadata(
        self,
        conversation_id: str,
        *,
        citations: Optional[List[CitationItem]] = None,
        sources: Optional[List[RetrievedChunk]] = None,
        knowledge_mode: Optional[str] = None,
        response_mode: Optional[str] = None,
        assistant_message_id: Optional[str] = None,
    ) -> None:
        """Attach validated citations, sources, and response provenance to the latest cached assistant turn."""
        turns = self._sessions.get(conversation_id)
        if not turns:
            return
        for msg in reversed(turns):
            if msg.role == "assistant":
                if citations is not None:
                    msg.citations = list(citations)
                if sources is not None:
                    msg.sources = list(sources)
                if knowledge_mode in ("strict_document", "hybrid_knowledge", "general_ai"):
                    msg.knowledge_mode = knowledge_mode  # type: ignore[assignment]
                if response_mode is not None:
                    msg.response_mode = response_mode
                if assistant_message_id is not None:
                    msg.message_id = assistant_message_id
                break

    def clear(self, conversation_id: str) -> None:
        """Purge dialogue history cache for a session."""
        if conversation_id in self._sessions:
            del self._sessions[conversation_id]
        self._session_modes.pop(conversation_id, None)

    async def suggest_follow_ups(
        self,
        query: str,
        answer: str,
        context_chunks: List[RetrievedChunk],
        llm_client: Optional[GroqLLMClient] = None,
        count: int = 3,
    ) -> List[str]:
        """Generate context-aware follow-up question suggestions when naturally appropriate.

        Avoids spamming repetitive generic questions after short, conversational, or refusal turns.
        """
        # Never append follow-ups on refusals, errors, or trivial responses
        low_ans = answer.lower()
        if (
            "do not have enough relevant information" in low_ans
            or "i cannot process" in low_ans
            or len(answer.strip()) < 40
        ):
            return []

        llm = llm_client or GroqLLMClient()
        if not llm.is_live or llm._client is None:
            return []

        context_snippet = (
            " ".join(
                f"[{c.filename}] {c.text[:160]}"
                for c in context_chunks[:3]
            )
            if context_chunks
            else "No document context is active. Base suggestions ONLY on general concepts from the user's question and assistant's answer; never invent or assume uploaded documents."
        )
        prompt = (
            "Given the user's question, the assistant's answer, and optional document context, "
            "suggest 2 or 3 short, distinct follow-up questions (maximum 12 words each). "
            "Rules:\n"
            "- Directly continue the user's actual question with a logical next angle.\n"
            "- When document context is provided, anchor questions strictly in entities or topics present in that context.\n"
            "- Never invent facts, company names, or assumptions not supported by the question/context.\n"
            "- Never claim or imply documents contain facts that were just reported as missing.\n"
            "- Return ONLY the questions, one per line, without numbering or bullets.\n\n"
            f"User Question: {query}\n"
            f"Answer Summary: {answer[:300]}\n"
            f"Context: {context_snippet}\n\n"
            "Suggested Follow-ups:"
        )

        try:
            raw = (
                await llm.generate_prompt(
                    prompt=prompt,
                    temperature=0.6,
                    model_override=llm.fast_model,
                    max_tokens=160,
                    timeout=6.0,
                )
            ).strip()
            questions: List[str] = []
            seen = set()
            for line in raw.splitlines():
                question = line.strip().lstrip("-*123456789. ").strip('"\' ')
                normalized = re.sub(r"\W+", " ", question.lower()).strip()
                if (
                    question
                    and "?" in question
                    and len(question.split()) <= 12
                    and normalized not in seen
                ):
                    questions.append(question)
                    seen.add(normalized)
                if len(questions) >= count:
                    break
            return questions
        except Exception as e:
            logger.debug(
                f"Follow-up generation skipped or failed ({e}). Returning empty list."
            )
            return []
