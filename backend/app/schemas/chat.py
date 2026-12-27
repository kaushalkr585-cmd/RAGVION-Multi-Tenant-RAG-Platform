"""Chat and Retrieval Data Contracts.

Defines Pydantic schemas for queries, retrieved context chunks, and LLM responses.
"""

from typing import Any, Dict, List, Literal, Optional
from uuid import uuid4
from pydantic import BaseModel, Field, field_validator

from app.core.knowledge_mode import normalize_optional_knowledge_mode

from app.schemas.guardrails import (
    CitationItem,
    GroundingStatusType,
    GuardrailReport,
    KnowledgeModeType,
    ResponseProvenance,
    ResponseType,
    SelectedKnowledgeModeType,
)

RetrievalStrategyType = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]
QueryModeType = Literal[
    "direct", "rewrite", "decompose", "hyde", "step_back", "multi_query"
]
ConversationModeType = Literal["general_chat", "rag"]
SourceType = Literal["document", "general_knowledge", "conversation_context"]
ResponseFormatType = Literal["markdown", "json"]
ResponseIntentCategory = Literal[
    "explanation",
    "teaching",
    "summarization",
    "comparison",
    "code_generation",
    "question_answering",
    "explicit_json",
    "casual_conversation",
]


class RetrievedChunk(BaseModel):
    """Context chunk returned by retrieval with relevance score and attribution."""

    chunk_id: str = Field(..., description="Unique chunk UUID")
    document_id: str = Field(..., description="Originating document UUID")
    text: str = Field(..., description="Sanitized text passage")
    score: float = Field(
        ...,
        description="Relevance score (Cosine similarity, BM25, RRF, or Cross-Encoder logit)",
    )
    dense_score: Optional[float] = Field(
        default=None,
        description="Preserved underlying Qdrant cosine similarity score across fusion/reranking",
    )
    filename: str = Field(..., description="Source document filename")
    page_number: Optional[int] = Field(
        default=None, description="Page number where passage originates"
    )
    chunk_index: int = Field(
        ..., description="Position index of chunk within the original document"
    )
    retrieval_method: Optional[str] = Field(
        default="dense",
        description="Method that produced or finalized the score: 'dense', 'bm25', 'rrf', or 'cross_encoder'",
    )
    section: Optional[str] = Field(
        default=None,
        description="Detected semantic document section/breadcrumb label (e.g. 'Projects', 'Experience', 'Education')",
    )
    original_rank: Optional[int] = Field(
        default=None,
        description="1-based candidate rank prior to reranking",
    )
    rrf_score: Optional[float] = Field(
        default=None,
        description="Reciprocal Rank Fusion score prior to reranking",
    )
    rerank_score: Optional[float] = Field(
        default=None,
        description="Calibrated cross-encoder score in [0, 1]",
    )
    final_rank: Optional[int] = Field(
        default=None,
        description="1-based final rank returned after fusion/reranking",
    )
    source_url: Optional[str] = Field(
        default=None,
        description="Original web page URL when chunk originates from Web Knowledge Import",
    )
    page_title: Optional[str] = Field(
        default=None,
        description="Extracted webpage title when available",
    )
    source_type: Optional[str] = Field(
        default=None,
        description="Origin source type (e.g. 'local', 'google_drive', 'github', 'web')",
    )
    crawl_collection_id: Optional[str] = Field(
        default=None,
        description="Parent web crawl collection ID when ingested via crawler",
    )


class AssistantResponse(BaseModel):
    """Standardized response contract separating user-facing content from internal orchestration state."""

    content: str = Field(..., description="Validated user-facing content rendered in the UI")
    format: ResponseFormatType = Field(
        default="markdown",
        description="Explicit presentation format: 'markdown' or 'json'",
    )
    intent: str = Field(
        default="question_answering",
        description="Classified conversational intent guiding structure and tone",
    )
    sources: List[RetrievedChunk] = Field(
        default_factory=list,
        description="Retrieved source passages supporting the answer",
    )
    citations: List[CitationItem] = Field(
        default_factory=list,
        description="Verified source citations referenced inside content",
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Internal normalization, provenance, and quality metadata (never raw-rendered to user)",
    )


class ChatMessage(BaseModel):
    """Dialogue turn in a multi-turn conversation session with optional citation inheritance."""

    role: Literal["user", "assistant", "system"] = Field(
        ..., description="Speaker role"
    )
    content: str = Field(..., min_length=1, description="Text message content")
    message_id: Optional[str] = Field(
        default=None, description="Persisted message UUID when available"
    )
    citations: List[CitationItem] = Field(
        default_factory=list,
        description="Structured historical citations associated with this message",
    )
    sources: List[RetrievedChunk] = Field(
        default_factory=list,
        description="Persisted retrieved passages associated with this message",
    )
    knowledge_mode: Optional[KnowledgeModeType] = Field(
        default=None, description="Effective knowledge mode used for this message"
    )
    response_mode: Optional[str] = Field(
        default=None, description="Response classification e.g. DOCUMENT_GROUNDED or GENERAL_KNOWLEDGE"
    )
    created_at: Optional[str] = Field(
        default=None, description="ISO timestamp when the message was persisted"
    )


    @field_validator("citations", mode="before")
    @classmethod
    def _coerce_historical_citations(cls, value: Any) -> List[Any]:
        """Accept both complete CitationItem objects and compact guest/client citation dicts."""
        if not value:
            return []
        normalized: List[Any] = []
        for idx, item in enumerate(value, start=1):
            if isinstance(item, CitationItem):
                normalized.append(item)
            elif isinstance(item, dict):
                if not str(item.get("filename") or "").strip():
                    normalized.append(item)
                    continue
                patched = dict(item)
                patched.setdefault("citation_index", idx)
                patched.setdefault("chunk_id", f"hist-chunk-{patched['citation_index']}")
                patched.setdefault("document_id", "historical-doc")
                patched.setdefault("quote_snippet", str(patched.get("text") or ""))
                if patched.get("score") is None:
                    patched["score"] = 0.85
                normalized.append(patched)
            else:
                normalized.append(item)
        return normalized


class GenerationConfig(BaseModel):
    """Settings needed to reproduce a prior generation request."""

    document_id: Optional[str] = None
    selected_context: Optional[str] = None
    top_k: int = Field(default=4, ge=1, le=20)
    strategy: Optional[RetrievalStrategyType] = None
    query_mode: Optional[QueryModeType] = None
    knowledge_mode: Optional[KnowledgeModeType] = None

    @field_validator("knowledge_mode", mode="before")
    @classmethod
    def _normalize_knowledge_mode(cls, value: Optional[str]) -> Optional[KnowledgeModeType]:
        return normalize_optional_knowledge_mode(value)


class SuggestionProvenanceInput(BaseModel):
    """Evidence provenance attached when a user submits a grounded suggestion."""

    document_ids: List[str] = Field(default_factory=list)
    chunk_ids: List[str] = Field(default_factory=list)
    components: List[str] = Field(default_factory=list)


class ChatRequest(BaseModel):
    """Incoming user query payload."""

    message: str = Field(
        ..., min_length=1, max_length=4096, description="User question or prompt"
    )
    selected_context: Optional[str] = Field(
        default=None,
        max_length=12000,
        description="Optional text selection supplied as untrusted context, separate from the question.",
    )
    context_type: Optional[Literal["text_selection"]] = Field(default=None)
    conversation_id: Optional[str] = Field(
        default_factory=lambda: str(uuid4()),
        description="Unique session/conversation thread identifier",
    )
    replace_message_id: Optional[str] = Field(
        default=None,
        description="Existing user message being regenerated; prevents a duplicate persisted user turn.",
    )
    top_k: int = Field(
        default=4, ge=1, le=20, description="Number of candidate chunks to retrieve"
    )
    document_id: Optional[str] = Field(
        default=None,
        description="Optional filter to restrict retrieval to a single document",
    )
    document_ids: Optional[List[str]] = Field(
        default=None,
        description="Optional filter to restrict retrieval to active selected documents",
    )
    suggestion_evidence: Optional[SuggestionProvenanceInput] = Field(
        default=None,
        description="Optional provenance metadata captured when clicking a validated suggestion",
    )
    workspace_id: Optional[str] = Field(
        default=None,
        description="Optional workspace ID to scope retrieval",
    )
    user_id: str = Field(
        default="default",
        description="Tenant/user identifier enforcing strict document access isolation",
    )
    strategy: Optional[RetrievalStrategyType] = Field(
        default=None,
        description="Optional manual strategy override (defaults to active A/B variant if omitted)",
    )
    query_mode: Optional[QueryModeType] = Field(
        default=None,
        description="Optional manual query mode override (defaults to active A/B variant if omitted)",
    )
    knowledge_mode: Optional[KnowledgeModeType] = Field(
        default=None,
        description="Response knowledge policy: 'strict_document', 'hybrid_knowledge', or 'general_ai'",
    )

    @field_validator("knowledge_mode", mode="before")
    @classmethod
    def _normalize_knowledge_mode(cls, value: Optional[str]) -> Optional[KnowledgeModeType]:
        return normalize_optional_knowledge_mode(value)
    history: Optional[List[ChatMessage]] = Field(
        default=None,
        description="Optional client-provided conversation history for multi-turn sessions",
    )
    score_threshold: Optional[float] = Field(
        default=None,
        description="Optional minimum relevance score cutoff",
    )
    enable_guardrails: bool = Field(
        default=True,
        description="Enable Milestone 5 input/output guardrails and unsupported-question detection",
    )
    experiment_id: Optional[str] = Field(
        default=None,
        description="Optional A/B experiment to participate in (defaults to active experiment)",
    )
    variant_override: Optional[str] = Field(
        default=None,
        description="Optional manual variant override for QA and A/B verification",
    )


class ChatResponse(BaseModel):
    """Completed question-answering response containing synthesized text, sources, and intelligence trace."""

    answer: str = Field(..., description="Synthesized answer generated by the LLM")
    conversation_id: str = Field(..., description="Active session identifier")
    sources: List[RetrievedChunk] = Field(
        default_factory=list,
        description="Grounded context passages retrieved from the vector store",
    )
    citations: List[CitationItem] = Field(
        default_factory=list,
        description="Clickable inline source citations verified against retrieved chunks",
    )
    guardrails: Optional[GuardrailReport] = Field(
        default=None,
        description="Security, grounding, and hallucination risk verification summary",
    )
    model: str = Field(..., description="LLM model identifier used for generation")
    conversation_mode: ConversationModeType = Field(
        default="rag",
        description="Selected routing mode: 'general_chat' (direct Groq) or 'rag' (document-grounded)",
    )
    source_types: List[SourceType] = Field(
        default_factory=list,
        description="Actual sources used by generation; document and general knowledge may both be present for a hybrid answer.",
    )
    knowledge_mode_used: KnowledgeModeType = Field(
        default="hybrid_knowledge",
        description="Effective knowledge mode applied for this response",
    )
    selected_knowledge_mode: Optional[SelectedKnowledgeModeType] = Field(
        default=None,
        description="Normalized selected user preference: 'document_grounded', 'hybrid_ai', or 'general_ai'",
    )
    response_type: Optional[ResponseType] = Field(
        default=None,
        description="Actual execution provenance classification: general_conversation | document_grounded | hybrid_grounded | general_ai | insufficient_evidence",
    )
    grounding_status: Optional[GroundingStatusType] = Field(
        default=None,
        description="Grounding verification status: not_required | grounded | hybrid | insufficient",
    )
    retrieval_performed: Optional[bool] = Field(
        default=None,
        description="Whether document retrieval actually executed during generation",
    )
    response_format: Optional[ResponseFormatType] = Field(
        default=None,
        description="Validated presentation format ('markdown' or 'json')",
    )
    response_intent: Optional[str] = Field(
        default=None,
        description="Detected user intent category",
    )
    quality_evaluation: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Independent response-quality evaluation summary",
    )
    provenance: Optional[ResponseProvenance] = Field(
        default=None,
        description="Structured provenance metadata identifying answer source, checked documents, evidence availability, and fallback reason.",
    )
    retrieval_count: int = Field(
        ..., ge=0, description="Total chunks retrieved and considered"
    )
    strategy_used: str = Field(
        default="hybrid", description="Retrieval strategy applied"
    )
    query_mode_used: str = Field(
        default="rewrite", description="Query transformation mode applied"
    )
    rewritten_query: Optional[str] = Field(
        default=None, description="Condensation / reformulated search query"
    )
    sub_queries: List[str] = Field(
        default_factory=list, description="Sub-queries generated for multi-search"
    )
    execution_trace: List[str] = Field(
        default_factory=list, description="LangGraph pipeline execution nodes"
    )
    suggested_follow_ups: List[str] = Field(
        default_factory=list,
        description="Context-aware follow-up question suggestions",
    )
    execution_time_ms: float = Field(
        ..., ge=0.0, description="Total pipeline latency in milliseconds"
    )
    trace_id: Optional[str] = Field(
        default=None,
        description="Langfuse distributed trace identifier for observability deep-linking",
    )
    experiment_id: Optional[str] = Field(
        default=None,
        description="A/B experiment ID associated with this turn",
    )
    variant_name: Optional[str] = Field(
        default=None,
        description="Assigned A/B experiment variant name (e.g. 'control_hybrid', 'challenger_rerank')",
    )
    mode_telemetry: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Actual per-turn knowledge-mode execution telemetry for observability",
    )
    policy_compliance: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Evaluated knowledge-mode policy compliance and violation summary",
    )


class ConversationCreateRequest(BaseModel):
    title: str = Field(default="New Conversation", min_length=1, max_length=255)
    workspace_id: Optional[str] = None


class ConversationUpdateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=255)


class ConversationOut(BaseModel):
    id: str
    workspace_id: str
    title: str
    message_count: int = 0
    created_at: str
    updated_at: str
    is_pinned: bool = False
    is_unread: bool = False
    is_archived: bool = False
    pinned_at: Optional[str] = None


class ConversationStateUpdateRequest(BaseModel):
    is_pinned: Optional[bool] = None
    is_unread: Optional[bool] = None
    is_archived: Optional[bool] = None


class EditMessageRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=4096)


DocumentEditActionType = Literal[
    "improve_writing",
    "make_shorter",
    "make_longer",
    "change_tone",
    "fix_grammar",
    "simplify_language",
    "make_more_professional",
    "custom",
]


class DocumentEditRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=40000)
    action: DocumentEditActionType = "improve_writing"
    instruction: Optional[str] = Field(default=None, max_length=1000)
    title: Optional[str] = Field(default=None, max_length=255)
    tone: Optional[str] = Field(default=None, max_length=64)
    selected_text: Optional[str] = Field(default=None, max_length=8000)


class DocumentEditResponse(BaseModel):
    content: str
    title: Optional[str] = None
    action: DocumentEditActionType
    model: Optional[str] = None


class MessageOut(BaseModel):
    id: str
    conversation_id: str
    role: str
    content: str
    sources: List[RetrievedChunk] = Field(default_factory=list)
    citations: List[CitationItem] = Field(default_factory=list)
    guardrails: Optional[GuardrailReport] = None
    execution_trace: List[str] = Field(default_factory=list)
    strategy_used: Optional[str] = None
    query_mode_used: Optional[str] = None
    conversation_mode: Optional[ConversationModeType] = None
    source_types: List[SourceType] = Field(default_factory=list)
    knowledge_mode_used: Optional[KnowledgeModeType] = None
    selected_knowledge_mode: Optional[SelectedKnowledgeModeType] = None
    response_type: Optional[ResponseType] = None
    grounding_status: Optional[GroundingStatusType] = None
    retrieval_performed: Optional[bool] = None
    response_format: Optional[ResponseFormatType] = None
    response_intent: Optional[str] = None
    quality_evaluation: Optional[Dict[str, Any]] = None
    provenance: Optional[ResponseProvenance] = None
    tokens_used: Optional[int] = None
    latency_ms: Optional[float] = None
    trace_id: Optional[str] = None
    generation_config: Optional[GenerationConfig] = None
    created_at: str
