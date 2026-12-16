"""Intelligent Query Intent Router for General Conversation vs Grounded RAG.

Routes greetings, identity questions, casual dialogue, and general conceptual
queries directly to Groq conversational AI without unnecessary vector searches,
while preserving strict RAG retrieval, relevance gating, and citations for
document-specific requests and corpus-backed follow-ups.
"""

from dataclasses import dataclass
import re
from typing import Any, List, Literal, Optional

from app.core.logging import get_logger
from app.core.knowledge_mode import normalize_knowledge_mode
from app.core.mode_policy import resolve_mode_policy
from app.schemas.chat import ChatMessage, KnowledgeModeType

logger = get_logger(__name__)

ConversationModeType = Literal["general_chat", "rag"]
IntentCategoryType = Literal["document", "general", "followup", "mixed"]

_FORMAT_PHRASE_STRIP_RE = re.compile(
    r"\b("
    r"(?:in|as)\s+(?:a\s+)?(?:markdown\s+|comparison\s+)?tables?|"
    r"markdown\s+table|tabular\s+format|"
    r"in\s+markdown|in\s+json(?:\s+format)?|as\s+(?:a\s+)?json(?:\s+(?:object|array))?"
    r")\b",
    flags=re.IGNORECASE,
)

_EXPLICIT_DOC_PATTERN = re.compile(
    r"\b("
    r"document|documents|doc|docs|pdf|docx|csv|xlsx|txt|"
    r"markdown\s+(?:file|doc|document)|"
    r"file|files|uploaded|upload|attachments?|attached|"
    r"chapters?|pages?|paragraphs?|appendices|appendix|"
    r"according\s+to|based\s+on\s+the|"
    r"in\s+this\s+(?:text|paper|article|report|guide|notes)|"
    r"from\s+(?:this|the)\s+(?:document|doc|pdf|file|text|paper|report)|"
    r"(?:summarize|summary|summarise|recap)\s+(?:the|this|that|my|it|uploaded|attached|document|doc|pdf|file|paper|report)|"
    r"main\s+subject|main\s+concepts?|important\s+(?:facts|topics)|"
    r"who\s+(?:published|wrote|authored)\s+(?:this|the)|"
    r"cite|citations?|cited|sources?|passage|passages|excerpt|excerpts"
    r")\b",
    flags=re.IGNORECASE,
)

# Mixed query pattern: asks about document content AND compares/synthesizes with external or industry context
_MIXED_INTENT_PATTERN = re.compile(
    r"\b("
    r"(?:compare|contrast|versus|vs\.?)\b.*?\b(?:modern|industry|current|traditional|standard|outside|real[- ]world)\b|"
    r"\b(?:modern|industry|current|standard|real[- ]world)\b.*?\b(?:compare|contrast|versus|vs\.?)\b|"
    r"(?:how\s+(?:is|does)\s+(?:it|this|the\s+document)\s+different\s+from\s+(?:current|modern|industry|standard))|"
    r"(?:limitations?\s+and\s+(?:suggest|recommend|modern|industry|improve))"
    r")",
    flags=re.IGNORECASE,
)

# Platform/demo corpus questions (matched cleanly against public demo knowledge in guest mode)
_RAGVION_CORPUS_PATTERN = re.compile(
    r"\b("
    r"hybrid\s+(?:retrieval|search)|reciprocal\s+rank\s+fusion|rrf|cross[- ]encoder|"
    r"guardrails?|hallucination|"
    r"ragvion(?:'s|s)?\s+(?:architecture|pipeline|retrieval|guardrail|document\s+intelligence|capabilit(?:y|ies)|features?)|"
    r"how\s+can\s+ragvion\s+help|"
    r"document[- ]grounded\s+question\s+answering|"
    r"supported\s+(?:document|file)\s+formats?|(?:document|file)\s+formats?\s+(?:supported|accepted)|"
    r"chunking\s+(?:methods?|strateg(?:y|ies)|approaches|algorithms?)|"
    r"(?:fixed|recursive|semantic|agentic)\s+chunking|chunk\s+(?:size|overlap)"
    r")\b",
    flags=re.IGNORECASE,
)

_EXPLICIT_USER_DOCUMENT_REFERENCE_PATTERN = re.compile(
    r"\b(?:according\s+to|based\s+on|in|from|within)\s+"
    r"(?:my|this|that|the|these|those|selected|uploaded|attached|provided)\s+"
    r"(?:uploaded\s+|attached\s+|selected\s+)?"
    r"(?:documents?|docs?|files?|pdfs?|docx|spreadsheets?|attachments?)\b|"
    r"\b(?:summari[sz]e|recap|quote|extract)\s+"
    r"(?:my|this|that|the|these|those|selected|uploaded|attached|provided)\s+"
    r"(?:uploaded\s+|attached\s+|selected\s+)?"
    r"(?:documents?|docs?|files?|pdfs?|docx|spreadsheets?|attachments?)\b|"
    r"\bwhat\s+(?:does|do|did)\s+"
    r"(?:my|this|that|the|these|those|selected|uploaded|attached|provided)\s+"
    r"(?:uploaded\s+|attached\s+|selected\s+)?"
    r"(?:documents?|docs?|files?|pdfs?|docx|spreadsheets?)\s+"
    r"(?:say|state|mention|describe|contain|cover|recommend|use|specify|include|discuss)\b|"
    r"\b(?:what|which|how|where|when|why)\b.{0,100}\b(?:does|do|did|is|are)\s+"
    r"(?:my|this|that|the|selected|uploaded|attached|provided)\s+"
    r"(?:uploaded\s+|attached\s+|selected\s+)?"
    r"(?:documents?|docs?|files?|pdfs?|docx|spreadsheets?)\s+"
    r"(?:say|state|mention|describe|contain|cover|recommend|use|specify|include|discuss)\b",
    flags=re.IGNORECASE,
)

_GREETING_OR_CASUAL_PATTERN = re.compile(
    r"^\s*("
    r"(?:hi+|hello+|hey+|yo+|hola|howdy|greetings|gm)(?:\s+(?:there|everyone|guys|team|ragvion|assistant|friend|bot|buddy|ai))?|"
    r"(?:good|nice|great|awesome|cool|welcome)(?:\s+(?:job|work))?\s+(?:ragvion|assistant|bot|friend|team)|"
    r"ragvion[!.,?\s]*|"
    r"(?:good\s+(?:morning|afternoon|evening|night)|morning|afternoon|evening)(?:\s+(?:there|everyone|guys|team|ragvion|assistant|ai))?|"
    r"good\s+(?:one|job)|nice\s+one|well\s+done|"
    r"how\s+(?:are\s+you|are\s+u|is\s+it\s+going|r\s+u)(?:\s+(?:doing|today|ragvion))?|"
    r"how(?:'s|\s+is)\s+(?:everything|your\s+day)|"
    r"what(?:'s|\s+is)\s+up|sup|"
    r"nice\s+to\s+meet\s+you|"
    r"thanks(?:\s+(?:a\s+lot|ragvion))?|thank\s+you(?:\s+(?:very\s+much|ragvion))?|thx|"
    r"you(?:'re|\s+are)\s+(?:so\s+|very\s+|really\s+)?(?:helpful|awesome|great|amazing|cool)|"
    r"ok(?:ay)?|cool|great|awesome|got\s+it|"
    r"bye|goodbye|see\s+(?:you|ya)(?:\s+later)?"
    r")[!.,?\s]*$",
    flags=re.IGNORECASE,
)


def is_pure_casual_conversation(query: str) -> bool:
    """Return True only when the full message is a casual greeting, courtesy, or closing."""
    cleaned = (query or "").strip()
    if not cleaned:
        return False
    if _EXPLICIT_DOC_PATTERN.search(_FORMAT_PHRASE_STRIP_RE.sub(" ", cleaned)):
        return False
    if _EXPLICIT_USER_DOCUMENT_REFERENCE_PATTERN.search(cleaned):
        return False
    return bool(_GREETING_OR_CASUAL_PATTERN.match(cleaned))

_IDENTITY_PATTERN = re.compile(
    r"\b("
    r"who\s+are\s+you|what\s+are\s+you|what(?:'s|\s+is)\s+your\s+name|"
    r"tell\s+me\s+about\s+yourself|introduce\s+yourself|"
    r"are\s+you\s+(?:an?\s+)?(?:ai|bot|assistant|chatbot|llm|human)|"
    r"what\s+(?:can\s+you|do\s+you)\s+do|how\s+can\s+you\s+help(?:\s+me)?"
    r")\b",
    flags=re.IGNORECASE,
)

_ANAPHORIC_FOLLOWUP_PATTERN = re.compile(
    r"\b("
    r"he|him|his|she|her|hers|it|its|they|them|their|theirs|"
    r"this\s+(?:answer|response|reply|explanation|statement|claim|point|info|information)|"
    r"that\s+(?:answer|response|reply|explanation|statement|claim|point|info|information)|"
    r"above|previous|earlier|preceding|elaborate|another|more|further|simpler|rephrase|clarify"
    r")\b|"
    r"\b(?:which|what)\s+(?:page(?:\s+number)?s?|pages?|document|file|source|citation)s?\b.*?\b(?:this|that|previous|earlier|you|used?|cited?|retrieved?)\b|"
    r"\bwhere\s+(?:did|do)\s+you\s+(?:get|find|retrieve|pull|cite)\b|"
    r"^\s*(?:and|also|what\s+about|how\s+about|how\s+so|why\s+is\s+(?:that|it|this)|why\s+do\s+we\s+need|"
    r"what\s+are\s+(?:its|their|the)\s+(?:limitations|benefits|advantages|disadvantages|pros|cons)|"
    r"can\s+you\s+(?:expand|elaborate|explain\s+(?:it|this|that|in\s+detail|in\s+simpler|more|the\s+(?:first|second|third))|summarize\s+(?:it|this|that)|convert\s+(?:it|this|that))|"
    r"give\s+(?:me\s+)?(?:a\s+)?(?:detailed\s+explanation|an?\s+(?:practical\s+)?example|more\s+details?|json|summary)|"
    r"explain\s+(?:it|this|that|your\s+previous|in\s+detail|more|further|in\s+simple|in\s+simpler)|"
    r"(?:return|output|convert|format|show)\s+(?:it|this|that|the\s+above)\b|"
    r"did\s+(?:he|she|they|it))\b",
    flags=re.IGNORECASE,
)

# Specific policy, compliance, SLA, pricing, retention, quota, or entity-bound fact queries
# that must NEVER silently invent generic industry estimates when uploaded documents are checked.
_SPECIFIC_FACT_OR_POLICY_PATTERN = re.compile(
    r"\b("
    r"retention\s+(?:period|policy|window|duration|limit|schedule|days?|months?|years?)|"
    r"sla|service\s+level|uptime|response\s+time|resolution\s+time|"
    r"(?:maximum|minimum|max|min)\s+(?:retention|size|limit|quota|timeout|duration|storage|attachments?|days?|users?|seats?|price|cost)|"
    r"support[- ]attachments?|refund\s+policy|privacy\s+policy|data\s+handling|encryption\s+(?:key|policy|standard)|"
    r"compliance|soc\s*2|gdpr|hipaa|iso\s*27001|audit\s+log|"
    r"pricing\s+(?:plan|tier|model)|subscription\s+tier|purchase[- ]order|approval\s+workflow|"
    r"what\s+(?:is|are)\s+(?:the|our)\s+(?:deadline|cap|limit|threshold|fee|budget|headcount|target|forecast)"
    r")\b",
    flags=re.IGNORECASE,
)

# Broad general knowledge query indicators (technical, concepts, algorithms, programming, world knowledge)
_GENERAL_KNOWLEDGE_PATTERN = re.compile(
    r"\b("
    r"(?:what|who|where|when|why|how)\s+(?:is|are|was|were|does|do|did|can|would)\s+(?:a|an|the)?\s*("
    r"quantum\s+computing|python|javascript|typescript|golang|rust|c\+\+|java|docker|kubernetes|linux|"
    r"tcp|udp|http|rest|graphql|decorators?|generators?|concurrency|multithreading|asyncio|"
    r"transformers?|attention\s+mechanism|backpropagation|gradient\s+descent|neural\s+networks?|"
    r"retrieval[- ]augmented\s+generation|large\s+language\s+models?|llms?|"
    r"quicksort|mergesort|binary\s+search|dijkstra|dynamic\s+programming|hash\s+tables?|b-tree|"
    r"photosynthesis|mitochondria|relativity|gravity|black\s+holes?|big\s+bang|speed\s+of\s+light|"
    r"logistic\s+regression|random\s+forest|k-means|overfitting|regularization|cross\s+validation|"
    r"capital\s+of|distance\s+between|invented|created|discovered|developed"
    r")|"
    r"explain\s+(?:python\s+decorators?|quantum\s+computing|how\s+tcp\s+works|the\s+difference\s+between|docker|kubernetes|backpropagation|transformers?)|"
    r"write\s+(?:a\s+)?(?:python|javascript|typescript|sql|bash|c\+\+|code|function|script|regex|query)|"
    r"difference\s+between\s+(?:tcp\s+and\s+udp|process\s+and\s+thread|rest\s+and\s+graphql|const\s+and\s+let|list\s+and\s+tuple|embeddings?\s+and\s+tokens?|tokens?\s+and\s+embeddings?)|"
    r"ai\s+agents?\s+(?:differ\s+from|vs\.?)\s+(?:a\s+)?(?:traditional\s+)?chatbots?"
    r")\b",
    flags=re.IGNORECASE,
)


_GENERAL_FOLLOWUP_CONTINUATION_CUE = re.compile(
    r"^\s*(?:yes|yeah|sure|please|okay|ok)\b|"
    r"\b(?:explain\s+(?:it|its|that|those|more|some\s+common)|common\s+recommendations?|practical\s+example|more\s+detail)\b",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class RouteDecision:
    """Routing decision determining whether to answer via Groq general chat or RAG."""

    mode: ConversationModeType
    reason: str
    skip_retrieval: bool
    explicit_doc_intent: bool
    allow_general_fallback: bool = False
    intent_category: IntentCategoryType = "general"
    confidence: float = 1.0
    uses_conversation_context: bool = False
    explicit_user_doc_reference: bool = False
    is_policy_or_specific_fact: bool = False
    is_open_domain_general: bool = False
    is_casual_conversation: bool = False


class QueryRouter:
    """Route empty workspaces to chat and document-backed queries through RAG."""

    @staticmethod
    def infer_last_mode(
        history: Optional[List[ChatMessage]],
        cached_last_mode: Optional[ConversationModeType] = None,
    ) -> Optional[ConversationModeType]:
        """Determine the mode of the preceding turn from memory or stateless history cues."""
        if cached_last_mode in ("general_chat", "rag"):
            return cached_last_mode
        if not history:
            return None

        last_assistant = next((m.content for m in reversed(history) if m.role == "assistant"), "")
        last_user = next((m.content for m in reversed(history) if m.role == "user"), "")
        if re.search(r"\[(?:Source\s*)?\d+|【(?:Source\s*)?\d+|Based on the provided documents", last_assistant, re.IGNORECASE):
            return "rag"
        low_last = last_assistant.lower()
        if any(
            gap in low_last
            for gap in ("couldn't find", "could not find", "not mentioned in the uploaded", "general knowledge")
        ):
            return "general_chat"
        if last_assistant and re.search(r"\[Source\s+\d+", last_assistant, flags=re.IGNORECASE):
            return "rag"
        if last_user and _EXPLICIT_DOC_PATTERN.search(_FORMAT_PHRASE_STRIP_RE.sub(" ", last_user)):
            return "rag"
        if last_assistant:
            return "general_chat"
        return None

    @staticmethod
    def needs_conversation_context(
        query: str,
        history: Optional[List[ChatMessage]] = None,
    ) -> bool:
        """Return True for explicit anaphora or implicit instructional follow-up cues."""
        cleaned = (query or "").strip()
        if _ANAPHORIC_FOLLOWUP_PATTERN.search(cleaned):
            return True
        if history:
            from app.intelligence.response_intelligence import analyze_response_intent

            spec = analyze_response_intent(
                cleaned,
                [{"role": getattr(m, "role", ""), "content": getattr(m, "content", "")} for m in history],
            )
            if spec.is_follow_up_instruction:
                return True
        return False

    def classify(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        has_user_documents: bool = False,
        selected_document: bool = False,
        cached_last_mode: Optional[ConversationModeType] = None,
        is_llm_live: bool = True,
        knowledge_mode: Optional[KnowledgeModeType] = None,
        resolution: Optional[Any] = None,
    ) -> RouteDecision:
        """Route a query deterministically honoring Strict, Hybrid Knowledge, General AI modes, and resolved context."""
        cleaned = (query or "").strip()
        policy = resolve_mode_policy(
            knowledge_mode, omitted_default="hybrid_knowledge"
        )
        effective_mode: KnowledgeModeType = policy.mode
        ref_type = getattr(resolution, "reference_type", None) if resolution is not None else None
        if ref_type in ("historical_citation_lookup", "ambiguous_reference"):
            return RouteDecision(
                mode="rag" if ref_type == "historical_citation_lookup" else "general_chat",
                reason=(
                    "historical_citation_lookup"
                    if ref_type == "historical_citation_lookup"
                    else "ambiguous_reference_clarification"
                ),
                skip_retrieval=True,
                explicit_doc_intent=bool(ref_type == "historical_citation_lookup"),
                allow_general_fallback=False,
                intent_category="followup",
                confidence=1.0,
                uses_conversation_context=True,
            )

        cleaned_for_doc_check = _FORMAT_PHRASE_STRIP_RE.sub(" ", cleaned)
        explicit_doc_pattern_match = bool(_EXPLICIT_DOC_PATTERN.search(cleaned_for_doc_check))
        explicit_document_request = selected_document or explicit_doc_pattern_match
        has_corpus_cue = bool(_RAGVION_CORPUS_PATTERN.search(cleaned))
        has_followup_cue = bool(
            (resolution is not None and getattr(resolution, "reference_detected", False))
            or self.needs_conversation_context(cleaned, history=history)
        )
        has_general_knowledge_cue = bool(_GENERAL_KNOWLEDGE_PATTERN.search(cleaned))
        has_explicit_user_document_reference = bool(
            _EXPLICIT_USER_DOCUMENT_REFERENCE_PATTERN.search(cleaned)
        )
        is_policy_fact = bool(
            _SPECIFIC_FACT_OR_POLICY_PATTERN.search(cleaned)
            and not has_corpus_cue
            and not has_general_knowledge_cue
        )
        is_open_general = bool(has_corpus_cue or has_general_knowledge_cue)
        is_casual_greeting = is_pure_casual_conversation(cleaned)

        # 0. Casual greetings & social courtesies ALWAYS route directly to conversational response
        #    across all modes without unnecessary vector retrieval or false document-grounded claims.
        if is_casual_greeting:
            return RouteDecision(
                mode="general_chat",
                reason="greeting_casual_or_identity",
                skip_retrieval=True,
                explicit_doc_intent=False,
                allow_general_fallback=False,
                intent_category="general",
                confidence=1.0,
                uses_conversation_context=has_followup_cue,
                is_casual_conversation=True,
            )

        # 1. Explicit General AI Mode: ALWAYS bypass document retrieval & evidence validation,
        #    even when files are uploaded/selected or query mentions document keywords.
        if not policy.retrieval_enabled:
            if _IDENTITY_PATTERN.search(cleaned) and not has_general_knowledge_cue:
                return RouteDecision(
                    mode="general_chat",
                    reason="greeting_casual_or_identity",
                    skip_retrieval=True,
                    explicit_doc_intent=False,
                    allow_general_fallback=True,
                    intent_category="general",
                    confidence=1.0,
                    uses_conversation_context=has_followup_cue,
                    is_open_domain_general=True,
                    is_casual_conversation=True,
                )
            return RouteDecision(
                mode="general_chat",
                reason="user_selected_general_ai_mode",
                skip_retrieval=True,
                explicit_doc_intent=False,
                allow_general_fallback=True,
                intent_category="general",
                confidence=1.0,
                uses_conversation_context=has_followup_cue,
                is_open_domain_general=True,
            )

        # 2. Strict Document Mode: ALWAYS run retrieval/reranking/evidence verification even with 0 documents
        #    or general-world questions, and NEVER permit General AI fallback or supplementation.
        if not policy.general_ai_enabled:
            return RouteDecision(
                mode="rag",
                reason="strict_document_mode",
                skip_retrieval=False,
                explicit_doc_intent=True,
                allow_general_fallback=False,
                intent_category="document",
                confidence=1.0,
                uses_conversation_context=has_followup_cue,
                explicit_user_doc_reference=has_explicit_user_document_reference,
                is_policy_or_specific_fact=is_policy_fact,
            )

        # 3. Hybrid Mode identity short-circuit (only when General AI is allowed)
        if _IDENTITY_PATTERN.search(cleaned):
            return RouteDecision(
                mode="general_chat",
                reason="greeting_casual_or_identity",
                skip_retrieval=True,
                explicit_doc_intent=False,
                allow_general_fallback=False,
                intent_category="general",
                confidence=1.0,
                uses_conversation_context=has_followup_cue,
                is_casual_conversation=True,
            )

        # 4. Hybrid Mode with no active workspace documents:
        #    Explicit document analysis prompts still verify/refuse on missing files;
        #    general questions answer directly via general chat without pointless retrieval.
        if not has_user_documents:
            requires_missing_doc_check = bool(
                selected_document
                or has_explicit_user_document_reference
                or (explicit_document_request and not has_corpus_cue and not has_general_knowledge_cue)
            )
            if requires_missing_doc_check:
                return RouteDecision(
                    mode="rag",
                    reason="explicit_document_request_without_workspace_documents",
                    skip_retrieval=False,
                    explicit_doc_intent=True,
                    allow_general_fallback=False,
                    intent_category="document",
                    confidence=1.0,
                    explicit_user_doc_reference=has_explicit_user_document_reference,
                )
            return RouteDecision(
                mode="general_chat",
                reason="no_workspace_documents",
                skip_retrieval=True,
                explicit_doc_intent=False,
                allow_general_fallback=True,
                intent_category="general",
                confidence=1.0,
                uses_conversation_context=has_followup_cue,
                is_open_domain_general=is_open_general,
            )

        # 5. Hybrid Knowledge Mode with active documents:
        #    Follow-ups continuing an active general-chat exchange (anaphora or accepting a gap prompt)
        #    keep conversational continuity without breaking multi-turn pronouns.
        last_mode = self.infer_last_mode(history=history, cached_last_mode=cached_last_mode)
        if (
            last_mode == "general_chat"
            and not explicit_doc_pattern_match
            and not has_explicit_user_document_reference
            and (has_followup_cue or bool(_GENERAL_FOLLOWUP_CONTINUATION_CUE.search(cleaned)))
        ):
            return RouteDecision(
                mode="general_chat",
                reason="general_chat_followup_continuity",
                skip_retrieval=True,
                explicit_doc_intent=False,
                allow_general_fallback=True,
                intent_category="followup" if has_followup_cue else "general",
                confidence=0.95,
                uses_conversation_context=True,
                is_open_domain_general=True,
            )

        # Mixed queries comparing active files with external/industry context always run retrieval
        # first and enable labeled hybrid/general synthesis.
        if explicit_document_request and _MIXED_INTENT_PATTERN.search(cleaned):
            return RouteDecision(
                mode="rag",
                reason="mixed_document_and_general_intent",
                skip_retrieval=False,
                explicit_doc_intent=True,
                allow_general_fallback=True,
                intent_category="mixed",
                confidence=0.95,
                uses_conversation_context=has_followup_cue,
                explicit_user_doc_reference=has_explicit_user_document_reference,
                is_open_domain_general=is_open_general,
            )

        # Explicit requests asking strictly what an uploaded file says/contains/summarizes
        # refuse honestly if missing from those files. However, when UI merely has 1 file active
        # (selected_document=True) and user asks an ordinary non-doc question in Hybrid Mode,
        # keep retrieval-first AND allow General AI fallback when docs lack evidence.
        if has_explicit_user_document_reference or (explicit_doc_pattern_match and not is_policy_fact):
            return RouteDecision(
                mode="rag",
                reason="explicit_document_intent",
                skip_retrieval=False,
                explicit_doc_intent=True,
                allow_general_fallback=False,
                intent_category="document",
                confidence=1.0,
                uses_conversation_context=has_followup_cue,
                explicit_user_doc_reference=has_explicit_user_document_reference,
                is_policy_or_specific_fact=is_policy_fact,
            )

        if selected_document and not is_policy_fact:
            return RouteDecision(
                mode="rag",
                reason="selected_document_hybrid",
                skip_retrieval=False,
                explicit_doc_intent=True,
                allow_general_fallback=bool(is_llm_live or is_open_general),
                intent_category="document",
                confidence=0.95,
                uses_conversation_context=has_followup_cue,
                is_policy_or_specific_fact=is_policy_fact,
                is_open_domain_general=is_open_general,
            )

        # Document-context follow-ups in Hybrid Mode still run retrieval first, but allow
        # General AI fallback when retrieved chunks lack evidence and no explicit doc-only cue exists.
        if last_mode == "rag" and has_followup_cue:
            allow_followup_fb = bool(
                (is_llm_live or is_open_general)
                and not has_explicit_user_document_reference
                and not explicit_doc_pattern_match
                and (not is_policy_fact or is_llm_live)
            )
            return RouteDecision(
                mode="rag",
                reason="rag_followup_continuity",
                skip_retrieval=False,
                explicit_doc_intent=False,
                allow_general_fallback=allow_followup_fb,
                intent_category="followup",
                confidence=0.95,
                uses_conversation_context=True,
                is_policy_or_specific_fact=is_policy_fact,
                is_open_domain_general=is_open_general,
            )

        # RETRIEVAL-FIRST ARCHITECTURE for Hybrid Knowledge Mode:
        # Never bypass document retrieval when documents are active! Run Dense + BM25 + RRF + Rerank
        # first, evaluate evidence sufficiency, and allow clearly labeled General AI fallback if docs
        # lack sufficient evidence (keeping offline test policy probes safe when no live LLM exists).
        allow_fallback_after_retrieval = bool(
            is_llm_live or (is_open_general and not is_policy_fact)
        )
        return RouteDecision(
            mode="rag",
            reason=(
                "retrieval_first_policy_with_hybrid_fallback"
                if is_policy_fact
                else "retrieval_first_hybrid_knowledge"
            ),
            skip_retrieval=False,
            explicit_doc_intent=False,
            allow_general_fallback=allow_fallback_after_retrieval,
            intent_category="document",
            confidence=0.9,
            uses_conversation_context=has_followup_cue,
            is_policy_or_specific_fact=is_policy_fact,
            is_open_domain_general=is_open_general,
        )
