"""Conversation Memory and Context Window Management (with DB Hydration).

Maintains multi-turn conversation sessions, hydrates from PostgreSQL/SQLite when needed,
applies sliding window context truncation, and synthesizes context-aware follow-up questions.
"""

from collections import OrderedDict
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.database import SessionLocal
from app.db.models import Conversation, MessageRecord
from app.generation.groq_client import GroqLLMClient
from app.schemas.chat import ChatMessage, RetrievedChunk
from app.schemas.guardrails import CitationItem

logger = get_logger(__name__)


_CONVERSATIONAL_SUGGESTION_RE = re.compile(
    r"(?:"
    r"\?|"
    r"\bwhat\s+(?:can|could|should|would)\s+(?:i|we)\s+(?:help|do|assist|explore|start|work)\b|"
    r"\bwhat\s+(?:topic|task|question|concept|file|document|code|issue)\s+(?:would\s+you|do\s+you|are\s+you)\b|"
    r"\b(?:do|would|could|did)\s+you\s+(?:need|want|like|prefer|have\s+a\s+specific|have\s+any)\b|"
    r"\bis\s+there\s+(?:a|any|anything|something)\b|"
    r"\b(?:can|could|may|shall)\s+i\s+(?:help|assist|clarify|explain|start|suggest)\b|"
    r"\bhow\s+(?:can|may|could|should)\s+i\s+(?:help|assist)\b|"
    r"\b(?:let\s+me\s+know|tell\s+me\s+what|anything\s+else|which\s+(?:one|topic)\s+would)\b|"
    r"\b(?:struggling\s+to\s+understand|specific\s+code\s+snippet|particular\s+task|help\s+you\s+with)\b|"
    r"\b(?:like\s+to\s+start|explore\s+first|happy\s+to\s+help|need\s+assistance|assist\s+you)\b|"
    r"\b(?:feel\s+free\s+to|got\s+any\s+questions|questions\s+about\s+your)\b"
    r")",
    flags=re.IGNORECASE,
)

_CLOSING_COURTESY_RE = re.compile(
    r"^\s*(?:"
    r"thanks?(?:\s+(?:a\s+lot|so\s+much|ragvion|again))?|thank\s+you(?:\s+(?:very\s+much|so\s+much|ragvion))?|thx|ty|"
    r"bye|goodbye|see\s+(?:you|ya)(?:\s+later)?|cya|have\s+a\s+(?:good|great|nice)\s+day|"
    r"ok(?:ay)?|k|cool|great|awesome|got\s+it|understood|makes\s+sense|sounds\s+good|perfect|nice(?:\s+one)?|well\s+done"
    r")[!.,?\s]*$",
    flags=re.IGNORECASE,
)

_META_CHATBOT_PROMPT_RE = re.compile(
    r"^\s*(?:"
    r"what\s+can\s+(?:i|you)\s+(?:help|do)(?:\s+(?:you|me))?\s*(?:with)?(?:\s+today)?|"
    r"what\s+topic\s+would\s+you\s+like\s+to\s+explore(?:\s+first)?|"
    r"do\s+you\s+need\s+(?:help|assistance)\s+with\s+(?:any\s+)?specific\s+(?:files?|documents?|code(?:\s+snippet)?)|"
    r"is\s+there\s+a\s+(?:particular\s+task|concept)\s+you(?:'d|\s+would|\s+are)"
    r")[!.,?\s]*$",
    flags=re.IGNORECASE,
)

_ACTION_VERB_START_RE = re.compile(
    r"^(?:"
    r"upload|connect|explore|browse|open|summarize|summarise|extract|generate|create|build|"
    r"compare|contrast|find|verify|check|trace|list|show|explain|walk|break|map|outline|"
    r"convert|format|export|draft|write|add|run|test|benchmark|debug|refactor|optimize|optimise|"
    r"review|analyze|analyse|audit|highlight|distill|simplify|expand|deepen|calculate|validate|"
    r"derive|apply|implement|visualize|visualise|turn|identify|translate|rewrite|shorten|clarify|"
    r"inspect|prepare|produce|cite|cross[- ]?check|diagram|troubleshoot|estimate"
    r")\b",
    flags=re.IGNORECASE,
)

_SUGGESTION_STOPWORDS = frozenset({
    "a", "an", "the", "this", "that", "these", "those", "your", "my", "our",
    "for", "to", "in", "on", "of", "with", "and", "or", "from", "into", "about",
    "as", "by", "at", "is", "are", "me", "it",
})


def _suggestion_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {w for w in words if w not in _SUGGESTION_STOPWORDS and len(w) > 1}


def _is_duplicate_suggestion(candidate: str, prior_texts: List[str]) -> bool:
    cand_norm = re.sub(r"\W+", " ", (candidate or "").lower()).strip()
    if not cand_norm:
        return True
    cand_toks = _suggestion_tokens(candidate)
    for prior in prior_texts:
        prior_norm = re.sub(r"\W+", " ", (prior or "").lower()).strip()
        if not prior_norm:
            continue
        if cand_norm == prior_norm:
            return True
        prior_toks = _suggestion_tokens(prior)
        if cand_toks and prior_toks:
            overlap = len(cand_toks & prior_toks) / len(cand_toks | prior_toks)
            if overlap >= 0.72:
                return True
    return False


def is_conversational_suggestion(text: str) -> bool:
    """Return True if a candidate suggestion is a conversational/meta question instead of an action."""
    cleaned = (text or "").strip()
    if not cleaned:
        return True
    return bool(_CONVERSATIONAL_SUGGESTION_RE.search(cleaned))


def _is_valid_action_suggestion(text: str) -> bool:
    cleaned = (text or "").strip()
    if not cleaned or cleaned.upper() in {"NONE", "N/A", "NULL"}:
        return False
    if is_conversational_suggestion(cleaned):
        return False
    word_count = len(cleaned.split())
    if word_count < 2 or word_count > 10:
        return False
    if len(cleaned) > 68:
        return False
    if not _ACTION_VERB_START_RE.match(cleaned):
        return False
    return True


def _extract_history_user_texts(history: Optional[List[Any]]) -> List[str]:
    texts: List[str] = []
    if not history:
        return texts
    for item in history[-10:]:
        if isinstance(item, dict):
            role = str(item.get("role", "")).lower()
            content = str(item.get("content", "") or "")
        else:
            role = str(getattr(item, "role", "")).lower()
            content = str(getattr(item, "content", "") or "")
        if role == "user" and content.strip():
            texts.append(content.strip())
    return texts


def build_workspace_action_suggestions(
    *,
    document_count: int = 0,
    is_guest: bool = False,
    prior_texts: Optional[List[str]] = None,
    limit: int = 3,
) -> List[str]:
    """Return workspace-state-aware actionable suggestions for greetings without calling an LLM."""
    if limit <= 0:
        return []
    priors = list(prior_texts or [])
    if document_count >= 2:
        pool = [
            "Compare documents",
            "Summarize documents",
            "Extract key insights",
            "Generate a structured report",
        ]
    elif document_count == 1:
        pool = [
            "Summarize document",
            "Extract key insights",
            "Generate FAQs",
            "Generate a structured report",
        ]
    elif is_guest:
        pool = [
            "Upload a document",
            "Explore workspace",
        ]
    else:
        pool = [
            "Upload a document",
            "Connect Google Drive",
            "Explore workspace",
        ]
    results: List[str] = []
    for candidate in pool:
        if not _is_duplicate_suggestion(candidate, priors + results):
            results.append(candidate)
        if len(results) >= min(limit, 3):
            break
    return results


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
        history: Optional[List[Any]] = None,
        document_count: int = 0,
        is_casual: bool = False,
        is_guest: bool = False,
    ) -> List[str]:
        """Generate up to 3 concise, actionable next-step tasks (never conversational questions).

        - For closings, thanks, refusals, or errors: returns [] (zero suggestions).
        - For pure greetings / legacy meta-questions: returns deterministic workspace actions
          without making an unnecessary LLM call.
        - For substantive document or technical turns: asks the LLM for 0-3 imperative,
          context-anchored next actions, strictly rejecting questions, conversational loops,
          and duplicates of prior user prompts.
        """
        max_items = min(max(0, count), 3)
        if max_items == 0:
            return []

        raw_query = (query or "").strip()
        raw_answer = (answer or "").strip()
        low_ans = raw_answer.lower()

        if (
            "do not have enough relevant information" in low_ans
            or "i cannot process" in low_ans
            or "could not verify" in low_ans
            or len(raw_answer) < 20
        ):
            return []

        if _CLOSING_COURTESY_RE.match(raw_query):
            return []

        distinct_chunk_docs = {
            c.filename for c in (context_chunks or []) if getattr(c, "filename", None)
        }
        effective_doc_count = max(int(document_count or 0), len(distinct_chunk_docs))
        history_user_texts = _extract_history_user_texts(history)
        prior_texts = [raw_query, *history_user_texts]

        # Greeting or legacy meta-question clicked from old threads -> zero LLM calls, pure actionable tasks.
        from app.intelligence.router import is_pure_casual_conversation

        is_greeting_or_meta = (
            is_casual
            or is_pure_casual_conversation(raw_query)
            or bool(_META_CHATBOT_PROMPT_RE.match(raw_query))
        )
        if is_greeting_or_meta:
            return build_workspace_action_suggestions(
                document_count=effective_doc_count,
                is_guest=is_guest,
                prior_texts=prior_texts,
                limit=max_items,
            )

        if len(raw_answer) < 40:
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
            else (
                f"No document passages were retrieved for this turn "
                f"(workspace has {effective_doc_count} uploaded document(s)). "
                "Base actions strictly on the actual concepts discussed in the query and answer; "
                "do NOT invent uploaded document contents."
            )
        )
        recent_actions_text = (
            "; ".join(history_user_texts[-4:]) if history_user_texts else "None"
        )
        prompt = (
            "Suggest 0 to 3 concise, ACTIONABLE next tasks the user can click to execute immediately "
            "after this turn. Every item MUST be a short imperative command (2 to 8 words).\n"
            "STRICT RULES:\n"
            "- NEVER write questions or include '?'.\n"
            "- NEVER write conversational filler (no 'What can I help you with', 'Do you need help', "
            "'Would you like', 'Is there a', 'Let me know', etc.).\n"
            "- Start every item with a strong action verb (e.g. Summarize, Extract, Generate, Find, "
            "Compare, Show, Create, Build, Outline, Verify, Convert, List, Explain, Map).\n"
            "- When document passages are present, suggest document-grounded tasks (e.g. 'Find supporting "
            "evidence for <topic>', 'Extract key insights', 'Generate a structured report', "
            "'Compare documents' only if 2+ documents exist).\n"
            "- When answering a technical/conceptual question, suggest practical follow-through "
            "(e.g. 'Generate code example', 'Show implementation steps', 'Create a practical example').\n"
            "- Do NOT repeat or paraphrase the current request or recent user actions.\n"
            "- If no genuinely useful next action exists, output ONLY: NONE\n"
            "- Output ONLY the action labels, one per line, without numbering, bullets, or quotes.\n\n"
            f"Workspace Documents: {effective_doc_count}\n"
            f"Recent User Actions: {recent_actions_text}\n"
            f"Current User Message: {raw_query}\n"
            f"Assistant Answer Excerpt: {raw_answer[:360]}\n"
            f"Context: {context_snippet}\n\n"
            "Actionable Next Steps:"
        )

        try:
            raw = (
                await llm.generate_prompt(
                    prompt=prompt,
                    temperature=0.35,
                    model_override=llm.fast_model,
                    max_tokens=120,
                    timeout=6.0,
                )
            ).strip()
            if not raw or raw.upper() == "NONE":
                return []
            actions: List[str] = []
            for line in raw.splitlines():
                candidate = line.strip().lstrip("-*•123456789.) ").strip('"\' ')
                if candidate.upper() == "NONE":
                    continue
                candidate = candidate.rstrip(".;:")
                if not _is_valid_action_suggestion(candidate):
                    continue
                if _is_duplicate_suggestion(candidate, prior_texts + actions):
                    continue
                actions.append(candidate)
                if len(actions) >= max_items:
                    break
            return actions
        except Exception as e:
            logger.debug(
                f"Follow-up generation skipped or failed ({e}). Returning empty list."
            )
            return []
