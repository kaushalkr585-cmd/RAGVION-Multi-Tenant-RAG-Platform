"""Intelligent Query Intent Router for General Conversation vs Grounded RAG.

Routes greetings, identity questions, casual dialogue, and general conceptual
queries directly to Groq conversational AI without unnecessary vector searches,
while preserving strict RAG retrieval, relevance gating, and citations for
document-specific requests and corpus-backed follow-ups.
"""

from dataclasses import dataclass
import re
from typing import List, Literal, Optional

from app.core.logging import get_logger
from app.schemas.chat import ChatMessage

logger = get_logger(__name__)

ConversationModeType = Literal["general_chat", "rag"]
IntentCategoryType = Literal["document", "general", "followup", "mixed"]

_EXPLICIT_DOC_PATTERN = re.compile(
    r"\b("
    r"document|documents|doc|docs|pdf|docx|csv|xlsx|txt|markdown|"
    r"file|files|uploaded|upload|attachments?|attached|"
    r"chapters?|sections?|pages?|paragraphs?|appendices|appendix|tables?|figures?|"
    r"summarize|summary|summarise|recap|"
    r"according\s+to|based\s+on\s+the|"
    r"in\s+this\s+(?:text|paper|article|report|guide|notes)|"
    r"from\s+(?:this|the)\s+(?:document|doc|pdf|file|text|paper|report)|"
    r"main\s+subject|main\s+concepts?|important\s+(?:facts|topics)|"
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
    r"(?:hi+|hello+|hey+|yo+|hola|howdy|greetings)(?:\s+(?:there|everyone|guys|team|ragvion|assistant|friend|bot|buddy))?|"
    r"good\s+(?:morning|afternoon|evening|night)|"
    r"how\s+(?:are\s+you|are\s+u|is\s+it\s+going|r\s+u)(?:\s+(?:doing|today))?|"
    r"how(?:'s|\s+is)\s+(?:everything|your\s+day)|"
    r"what(?:'s|\s+is)\s+up|sup|"
    r"nice\s+to\s+meet\s+you|"
    r"thanks(?:\s+a\s+lot)?|thank\s+you(?:\s+very\s+much)?|thx|"
    r"ok(?:ay)?|cool|great|awesome|got\s+it|"
    r"bye|goodbye|see\s+(?:you|ya)(?:\s+later)?"
    r")[!.,?\s]*$",
    flags=re.IGNORECASE,
)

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
    r"\b(it|its|they|them|their|above|previous|earlier|elaborate|another|example|examples|more|further)\b|"
    r"^\s*(?:and|also|what about|how so|why is that|can you expand)\b",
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
        if last_user and _EXPLICIT_DOC_PATTERN.search(last_user):
            return "rag"
        if last_assistant:
            return "general_chat"
        return None

    @staticmethod
    def needs_conversation_context(query: str) -> bool:
        """Return True for explicit anaphora or follow-up discourse cues."""
        return bool(_ANAPHORIC_FOLLOWUP_PATTERN.search((query or "").strip()))

    def classify(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        has_user_documents: bool = False,
        selected_document: bool = False,
        cached_last_mode: Optional[ConversationModeType] = None,
        is_llm_live: bool = True,
    ) -> RouteDecision:
        """Route a query deterministically with 4-tier classification and confidence."""
        cleaned = (query or "").strip()
        explicit_document_request = selected_document or bool(
            _EXPLICIT_DOC_PATTERN.search(cleaned)
        )
        has_corpus_cue = bool(_RAGVION_CORPUS_PATTERN.search(cleaned))
        has_followup_cue = self.needs_conversation_context(cleaned)
        has_general_knowledge_cue = bool(_GENERAL_KNOWLEDGE_PATTERN.search(cleaned))
        has_doc_cues = explicit_document_request
        has_explicit_user_document_reference = bool(
            _EXPLICIT_USER_DOCUMENT_REFERENCE_PATTERN.search(cleaned)
        )

        # 1. Greetings, casual small talk & assistant identity NEVER trigger vector search
        if _GREETING_OR_CASUAL_PATTERN.match(cleaned) or _IDENTITY_PATTERN.search(cleaned):
            return RouteDecision(
                mode="general_chat",
                reason="greeting_casual_or_identity",
                skip_retrieval=True,
                explicit_doc_intent=False,
                allow_general_fallback=False,
                intent_category="general",
                confidence=1.0,
                uses_conversation_context=has_followup_cue,
            )

        # Questions about Ragvion's supported formats or chunking capabilities are
        # product questions, even though they contain the word "document". Keep
        # them on the verified general-knowledge path unless the user explicitly
        # asks what a selected/uploaded document says.
        if (
            has_corpus_cue
            and not selected_document
            and not has_explicit_user_document_reference
        ):
            return RouteDecision(
                mode="general_chat",
                reason="ragvion_capability_or_general_knowledge",
                skip_retrieval=True,
                explicit_doc_intent=False,
                allow_general_fallback=False,
                intent_category="general",
                confidence=0.95,
                uses_conversation_context=has_followup_cue,
            )

        # With no available workspace documents, ordinary questions—including
        # questions about Ragvion's public concepts—must not be forced through RAG.
        # Preserve an honest missing-file response only for requests that explicitly
        # require analysis of an uploaded/attached document.
        if not has_user_documents:
            if explicit_document_request:
                return RouteDecision(
                    mode="rag",
                    reason="explicit_document_request_without_workspace_documents",
                    skip_retrieval=False,
                    explicit_doc_intent=True,
                    allow_general_fallback=False,
                    intent_category="document",
                    confidence=1.0,
                )
            return RouteDecision(
                mode="general_chat",
                reason="no_workspace_documents",
                skip_retrieval=True,
                explicit_doc_intent=False,
                allow_general_fallback=False,
                intent_category="general",
                confidence=1.0,
                uses_conversation_context=has_followup_cue,
            )

        # 2. Mixed queries explicitly compare user-provided material with general context.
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
            )

        # 3. Explicit references to user files stay strictly document-grounded.
        if explicit_document_request:
            return RouteDecision(
                mode="rag",
                reason="explicit_document_intent",
                skip_retrieval=False,
                explicit_doc_intent=True,
                allow_general_fallback=False,
                intent_category="document",
                confidence=1.0,
                uses_conversation_context=has_followup_cue,
            )

        # 4. Conversation-mode continuity for multi-turn follow-ups
        last_mode = self.infer_last_mode(history=history, cached_last_mode=cached_last_mode)

        if last_mode == "general_chat" and not explicit_document_request:
            return RouteDecision(
                mode="general_chat",
                reason="general_chat_followup_continuity",
                skip_retrieval=True,
                explicit_doc_intent=False,
                allow_general_fallback=False,
                intent_category="followup" if has_followup_cue else "general",
                confidence=0.95,
                uses_conversation_context=has_followup_cue,
            )
        if last_mode == "rag" and has_followup_cue:
            return RouteDecision(
                mode="rag",
                reason="rag_followup_continuity",
                skip_retrieval=False,
                explicit_doc_intent=True,
                allow_general_fallback=False,
                intent_category="followup",
                confidence=0.95,
                uses_conversation_context=True,
            )

        # Specific policy/retention/SLA/threshold/entity fact queries must stay evidence-first
        # and report insufficient evidence cleanly instead of falling back to generic estimates.
        if (
            _SPECIFIC_FACT_OR_POLICY_PATTERN.search(cleaned)
            and not has_corpus_cue
            and not has_general_knowledge_cue
        ):
            return RouteDecision(
                mode="rag",
                reason="document_fact_or_policy_query",
                skip_retrieval=False,
                explicit_doc_intent=True,
                allow_general_fallback=False,
                intent_category="document",
                confidence=0.95,
                uses_conversation_context=has_followup_cue,
            )

        # Product-architecture and common open-domain questions are answered from
        # the verified assistant knowledge base. Probe workspace files only when
        # the user explicitly asks about those files.
        if has_corpus_cue or has_general_knowledge_cue:
            return RouteDecision(
                mode="general_chat",
                reason=("ragvion_architecture_general_knowledge" if has_corpus_cue else "general_knowledge_query"),
                skip_retrieval=True,
                explicit_doc_intent=False,
                allow_general_fallback=False,
                intent_category="general",
                confidence=0.9,
                uses_conversation_context=has_followup_cue,
            )

        # Open-domain queries with workspace documents probe the current workspace,
        # and permit graceful general fallback if retrieval is irrelevant.
        if is_llm_live:
            return RouteDecision(
                mode="rag",
                reason="domain_probe_with_general_fallback",
                skip_retrieval=False,
                explicit_doc_intent=False,
                allow_general_fallback=True,
                intent_category="document",
                confidence=0.75,
                uses_conversation_context=has_followup_cue,
            )

        # Offline testing mode preserves strict document-scoped refusal semantics on non-greeting queries
        return RouteDecision(
            mode="rag",
            reason="offline_default_rag",
            skip_retrieval=False,
            explicit_doc_intent=True,
            allow_general_fallback=False,
            intent_category="document",
            confidence=0.8,
        )
