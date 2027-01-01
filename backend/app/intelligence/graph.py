"""LangGraph RAG Workflow Orchestrator with Citations and Guardrails.

Constructs an observable, stateful Directed Acyclic Graph (DAG) with conditional
guardrail routing:
START -> input_guard -> (refuse | query_intelligence) -> retrieval -> relevance_gate
-> (unsupported_refusal | generation -> output_guard) -> END
"""

import asyncio
import inspect
from typing import Any, Dict, List, Optional, TypedDict
import anyio
from langgraph.graph import END, START, StateGraph

from app.core.logging import get_logger
from app.generation.groq_client import GroqLLMClient
from app.generation.prompt_templates import (
    CASUAL_CONVERSATION_SYSTEM_PROMPT,
    GENERAL_AI_MODE_SYSTEM_PROMPT,
    build_selected_context_query,
)
from app.guardrails.input_guard import InputGuardrail
from app.guardrails.output_guard import (
    OutputGuardrail,
    sanitize_non_document_citations,
    strip_suppressed_citations_from_text,
)
from app.guardrails.relevance import (
    EvidenceAssessment,
    RelevanceGate,
    UNSUPPORTED_REFUSAL_MESSAGE,
    is_document_overview_query,
)
from app.intelligence.memory import ConversationMemoryManager
from app.core.knowledge_mode import (
    append_knowledge_mode_trace,
    filter_history_for_general_ai,
    is_pure_insufficient_evidence_answer,
    log_knowledge_mode_decision,
    normalize_knowledge_mode,
)
from app.core.mode_policy import (
    build_mode_telemetry,
    resolve_mode_policy,
    sanitize_history_for_mode,
    strip_general_knowledge_from_strict_answer,
    to_selected_knowledge_mode,
)
from app.intelligence.multi_retrieval import MultiQueryRetriever
from app.intelligence.conversation_context import (
    ConversationResolutionResult,
    build_historical_provenance_payload,
    merge_structured_history,
    resolve_conversation_context,
)
from app.intelligence.provenance import (
    has_general_knowledge_marker,
    resolve_response_classification,
    resolve_response_mode,
    resolve_response_provenance,
    resolve_source_types,
)
from app.intelligence.query_transform import (
    QueryTransformer,
    detect_comparison_or_compound_query,
)
from app.evaluation.response_quality import ResponseQualityEvaluator
from app.intelligence.response_intelligence import (
    ResponseIntentSpec,
    analyze_response_intent,
    build_format_directive,
    resolve_response_intent_with_llm,
    validate_or_repair_json,
)
from app.intelligence.response_normalizer import normalize_response
from app.intelligence.router import (
    QueryRouter,
    RouteDecision,
    is_pure_casual_conversation,
)
from app.observability.langfuse import LangfuseObservabilityService
from app.retrieval.hybrid import HybridRetriever
from app.schemas.chat import (
    ChatMessage,
    KnowledgeModeType,
    RetrievedChunk,
    SuggestionProvenanceInput,
)
from app.schemas.guardrails import (
    CitationItem,
    GuardrailReport,
    ResponseProvenance,
)
from app.services.evidence_verification import (
    build_comparison_generation_query,
    merge_verified_and_retrieved_chunks,
    verify_live_suggestion_evidence_auth,
)

logger = get_logger(__name__)


class RAGGraphState(TypedDict):
    """Explicit shared state schema passed across LangGraph nodes."""

    # Initial Inputs
    query: str
    selected_context: Optional[str]
    conversation_id: str
    replace_message_id: Optional[str]
    history: List[ChatMessage]
    strategy: str
    query_mode: str
    top_k: int
    document_id: Optional[str]
    document_ids: Optional[List[str]]
    suggestion_evidence: Optional[SuggestionProvenanceInput]
    evidence_stale_note: Optional[str]
    workspace_id: Optional[str]
    user_id: str
    score_threshold: Optional[float]
    enable_guardrails: bool

    # Input Guardrail State
    input_safe: bool
    sanitized_query: str
    blocked_reason: Optional[str]
    violations: List[str]

    # Conversation Resolution & Citation Inheritance State
    conversation_resolution: Optional[ConversationResolutionResult]
    historical_citations: List[CitationItem]
    historical_sources: List[RetrievedChunk]
    is_previous_answer_elaboration: bool

    # Query Transformation Intermediates
    transformed_query: str
    sub_queries: List[str]
    hypothetical_doc: Optional[str]
    step_back_query: Optional[str]

    # Retrieved & Gated Context
    retrieved_chunks: List[RetrievedChunk]
    candidate_filenames: List[str]
    unsupported_question: bool
    unsupported_reason: Optional[str]

    # Outputs & Verification
    answer: str
    citations: List[CitationItem]
    guardrail_report: Optional[GuardrailReport]
    suggested_follow_ups: List[str]
    execution_trace: List[str]
    trace_id: Optional[str]

    # Query Routing State
    knowledge_mode: KnowledgeModeType
    has_user_documents: bool
    cached_last_mode: Optional[str]
    conversation_mode: str
    route_reason: Optional[str]
    skip_retrieval: bool
    is_casual_conversation: bool
    explicit_doc_intent: bool
    allow_general_fallback: bool
    uses_conversation_context: bool
    force_rag: bool
    skip_follow_up_generation: bool
    generation_llm: Optional[Any]
    checked_chunks: List[RetrievedChunk]
    evidence_assessment: Optional[EvidenceAssessment]
    fallback_reason: Optional[str]
    response_provenance: Optional[ResponseProvenance]

    # Mode-Routing Execution Telemetry & Compliance
    retrieval_executed: bool
    dense_search_executed: bool
    bm25_executed: bool
    reranking_executed: bool
    document_context_injected: bool
    evidence_gate_executed: bool
    fallback_executed: bool
    fallback_type: str
    generation_route: str
    response_format: str
    response_contract_format: str
    response_intent: str
    quality_evaluation: Optional[Dict[str, Any]]
    general_ai_leak_detected: bool
    mode_telemetry: Optional[Dict[str, Any]]
    policy_compliance: Optional[Dict[str, Any]]


class RAGWorkflowOrchestrator:
    """Encapsulates LangGraph graph definition, guardrail routing, and execution."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm: GroqLLMClient,
        transformer: Optional[QueryTransformer] = None,
        memory: Optional[ConversationMemoryManager] = None,
        input_guard: Optional[InputGuardrail] = None,
        relevance_gate: Optional[RelevanceGate] = None,
        output_guard: Optional[OutputGuardrail] = None,
        observability: Optional[LangfuseObservabilityService] = None,
        router: Optional[QueryRouter] = None,
    ) -> None:
        """Initialize workflow orchestrator with domain and guardrail services."""
        self.retriever = retriever
        self.llm = llm
        self.transformer = transformer or QueryTransformer(llm_client=llm)
        self.memory = memory or ConversationMemoryManager()
        self.multi_retriever = MultiQueryRetriever(hybrid_retriever=retriever)
        self.input_guard = input_guard or InputGuardrail()
        self.relevance_gate = relevance_gate or RelevanceGate()
        self.output_guard = output_guard or OutputGuardrail()
        self.observability = observability or LangfuseObservabilityService()
        self.router = router or QueryRouter()
        self.graph = self._build_graph()

    def _build_graph(self):
        """Construct and compile the LangGraph StateGraph with conditional guardrail routing."""
        builder = StateGraph(RAGGraphState)

        # Register nodes
        builder.add_node("input_guard", self._node_input_guard)
        builder.add_node("guardrail_refusal", self._node_guardrail_refusal)
        builder.add_node("conversation_resolution", self._node_conversation_resolution)
        builder.add_node("query_router", self._node_query_router)
        builder.add_node("historical_citation_response", self._node_historical_citation_response)
        builder.add_node("ambiguous_clarification", self._node_ambiguous_clarification)
        builder.add_node("general_generation", self._node_general_generation)
        builder.add_node("general_fallback", self._node_general_fallback)
        builder.add_node("query_intelligence", self._node_query_intelligence)
        builder.add_node("retrieval", self._node_retrieval)
        builder.add_node("relevance_gate", self._node_relevance_gate)
        builder.add_node("unsupported_refusal", self._node_unsupported_refusal)
        builder.add_node("generation", self._node_generation)
        builder.add_node("output_guard", self._node_output_guard)

        # Wire entry and conditional edges
        builder.add_edge(START, "input_guard")
        builder.add_conditional_edges(
            "input_guard",
            self._route_after_input_guard,
            {
                "blocked": "guardrail_refusal",
                "proceed": "conversation_resolution",
            },
        )
        builder.add_edge("guardrail_refusal", END)
        builder.add_edge("conversation_resolution", "query_router")

        builder.add_conditional_edges(
            "query_router",
            self._route_after_query_router,
            {
                "historical_citation": "historical_citation_response",
                "clarification": "ambiguous_clarification",
                "general_chat": "general_generation",
                "rag": "query_intelligence",
            },
        )
        builder.add_edge("historical_citation_response", END)
        builder.add_edge("ambiguous_clarification", END)
        builder.add_edge("general_generation", END)

        builder.add_edge("query_intelligence", "retrieval")
        builder.add_edge("retrieval", "relevance_gate")
        builder.add_conditional_edges(
            "relevance_gate",
            self._route_after_relevance_gate,
            {
                "unsupported": "unsupported_refusal",
                "general_fallback": "general_fallback",
                "supported": "generation",
            },
        )
        builder.add_edge("unsupported_refusal", END)
        builder.add_edge("general_fallback", END)

        builder.add_edge("generation", "output_guard")
        builder.add_conditional_edges(
            "output_guard",
            self._route_after_output_guard,
            {
                "general_fallback": "general_fallback",
                "done": END,
            },
        )

        return builder.compile()

    @staticmethod
    def _route_after_input_guard(state: RAGGraphState) -> str:
        return "proceed" if state.get("input_safe", True) else "blocked"

    @staticmethod
    def _route_after_query_router(state: RAGGraphState) -> str:
        if state.get("force_rag", False):
            return "rag"
        reason = state.get("route_reason")
        if reason == "historical_citation_lookup":
            return "historical_citation"
        if reason == "ambiguous_reference_clarification":
            return "clarification"
        return "general_chat" if state.get("skip_retrieval", False) else "rag"

    @staticmethod
    def _route_after_relevance_gate(state: RAGGraphState) -> str:
        policy = resolve_mode_policy(
            state.get("knowledge_mode"), omitted_default="hybrid_knowledge"
        )
        if state.get("unsupported_question", False):
            if (
                policy.general_ai_fallback_allowed
                and state.get("allow_general_fallback", False)
                and not state.get("evidence_stale_note")
            ):
                return "general_fallback"
            return "unsupported"
        return "supported"

    @staticmethod
    def _route_after_output_guard(state: RAGGraphState) -> str:
        policy = resolve_mode_policy(
            state.get("knowledge_mode"), omitted_default="hybrid_knowledge"
        )
        if (
            state.get("unsupported_question", False)
            and policy.general_ai_fallback_allowed
            and state.get("allow_general_fallback", False)
            and not state.get("force_rag", False)
            and not state.get("evidence_stale_note")
        ):
            return "general_fallback"
        return "done"

    async def _node_input_guard(self, state: RAGGraphState) -> Dict[str, Any]:
        """Validate input length, prompt injection signatures, and restricted topics."""
        query = state["query"]
        trace = list(state.get("execution_trace", []))
        tid = state.get("trace_id")

        if not state.get("enable_guardrails", True):
            trace.append("input_guard:bypassed")
            return {
                "input_safe": True,
                "sanitized_query": query.strip(),
                "blocked_reason": None,
                "violations": [],
                "execution_trace": trace,
            }

        if tid:
            with self.observability.span(tid, "input_guard"):
                res = self.input_guard.validate(query)
        else:
            res = self.input_guard.validate(query)

        trace.append(f"input_guard:{'pass' if res.is_safe else 'blocked'}")
        return {
            "input_safe": res.is_safe,
            "sanitized_query": res.sanitized_query,
            "blocked_reason": res.blocked_reason,
            "violations": res.violations,
            "execution_trace": trace,
        }

    async def _node_guardrail_refusal(self, state: RAGGraphState) -> Dict[str, Any]:
        """Return safe refusal immediately when input guardrail rejects the query."""
        trace = list(state.get("execution_trace", []))
        trace.append("guardrail_refusal")
        reason = state.get("blocked_reason") or "Request violated safety policy."
        report = GuardrailReport(
            input_safe=False,
            unsupported_question=False,
            is_grounded=False,
            hallucination_risk="low",
            grounding_score=1.0,
            violations=state.get("violations", []),
            warnings=[reason],
            tenant_user_id=state.get("user_id", "default"),
        )
        return {
            "answer": f"I cannot process this request: {reason}",
            "retrieved_chunks": [],
            "citations": [],
            "guardrail_report": report,
            "suggested_follow_ups": [],
            "execution_trace": trace,
        }

    async def _node_conversation_resolution(self, state: RAGGraphState) -> Dict[str, Any]:
        """Resolve conversational references and load scoped persisted historical citations."""
        query = state.get("sanitized_query") or state["query"]
        conv_id = state.get("conversation_id", "default")
        user_id = state.get("user_id", "default")
        ws_id = state.get("workspace_id")
        tid = state.get("trace_id")
        trace = list(state.get("execution_trace", []))

        policy = resolve_mode_policy(
            state.get("knowledge_mode"), omitted_default="hybrid_knowledge"
        )

        if state.get("force_rag", False):
            return {
                "conversation_resolution": None,
                "historical_citations": [],
                "historical_sources": [],
                "is_previous_answer_elaboration": False,
                "execution_trace": trace,
            }

        db_history = self.memory.load_conversation_history(
            conv_id,
            owner_id=user_id if user_id not in ("default", "guest") else None,
            workspace_id=ws_id,
            exclude_message_id=state.get("replace_message_id"),
        )
        merged_history = merge_structured_history(db_history, state.get("history"))

        if tid:
            with self.observability.span(tid, "conversation_resolution"):
                resolution = resolve_conversation_context(
                    query=query,
                    history=merged_history,
                    owner_id=user_id,
                    workspace_id=ws_id,
                    knowledge_mode=policy.mode,
                )
        else:
            resolution = resolve_conversation_context(
                query=query,
                history=merged_history,
                owner_id=user_id,
                workspace_id=ws_id,
                knowledge_mode=policy.mode,
            )

        trace.extend(resolution.trace_events)
        return {
            "history": merged_history,
            "conversation_resolution": resolution,
            "historical_citations": list(resolution.historical_citations),
            "historical_sources": list(resolution.historical_sources),
            "is_previous_answer_elaboration": bool(resolution.is_previous_answer_elaboration),
            "uses_conversation_context": bool(resolution.uses_conversation_context),
            "execution_trace": trace,
        }

    async def _node_historical_citation_response(self, state: RAGGraphState) -> Dict[str, Any]:
        """Answer provenance lookups deterministically from verified persisted citation metadata without retrieval."""
        query = state.get("sanitized_query") or state["query"]
        conv_id = state.get("conversation_id", "default")
        user_id = state.get("user_id", "default")
        trace = list(state.get("execution_trace", []))
        policy = resolve_mode_policy(
            state.get("knowledge_mode"), omitted_default="hybrid_knowledge"
        )
        resolution = state.get("conversation_resolution")
        if resolution is None:
            resolution = resolve_conversation_context(
                query=query,
                history=state.get("history", []),
                owner_id=user_id,
                workspace_id=state.get("workspace_id"),
                knowledge_mode=policy.mode,
            )

        answer, srcs, cits, report, prov, gen_route, resp_mode = build_historical_provenance_payload(
            resolution=resolution,
            knowledge_mode=policy.mode,
            owner_id=user_id,
        )
        append_knowledge_mode_trace(
            trace,
            knowledge_mode=policy.mode,
            execution_path=gen_route,
            validation_executed=False,
            response_classification=resp_mode,
        )
        conv_mode = "rag" if cits else ("general_chat" if resp_mode == "GENERAL_KNOWLEDGE" else "rag")
        self.memory.add_turn(
            conv_id,
            query,
            answer,
            citations=cits,
            sources=srcs,
            knowledge_mode=policy.mode,
            response_mode=resp_mode,
        )
        self.memory.set_last_mode(conv_id, conv_mode)  # type: ignore[arg-type]

        return {
            "answer": answer,
            "retrieved_chunks": srcs,
            "checked_chunks": srcs,
            "citations": cits,
            "guardrail_report": report,
            "response_provenance": prov,
            "conversation_mode": conv_mode,
            "uses_conversation_context": True,
            "skip_retrieval": True,
            "retrieval_executed": False,
            "dense_search_executed": False,
            "bm25_executed": False,
            "reranking_executed": False,
            "document_context_injected": bool(cits),
            "evidence_gate_executed": False,
            "fallback_executed": False,
            "fallback_type": "none",
            "generation_route": gen_route,
            "response_format": "text",
            "general_ai_leak_detected": False,
            "suggested_follow_ups": [],
            "execution_trace": trace,
        }

    async def _node_ambiguous_clarification(self, state: RAGGraphState) -> Dict[str, Any]:
        """Ask a concise clarification question when multiple earlier answers match ambiguously."""
        return await self._node_historical_citation_response(state)

    async def _node_query_router(self, state: RAGGraphState) -> Dict[str, Any]:
        """Classify user intent between general conversational AI and grounded RAG."""
        query = state.get("sanitized_query") or state["query"]
        history = state.get("history", [])
        conv_id = state.get("conversation_id", "default")
        last_mode = state.get("cached_last_mode") or self.memory.get_last_mode(conv_id)
        tid = state.get("trace_id")
        resolution = state.get("conversation_resolution")

        policy = resolve_mode_policy(
            state.get("knowledge_mode"), omitted_default="hybrid_knowledge"
        )
        knowledge_mode: KnowledgeModeType = policy.mode
        effective_llm = state.get("generation_llm") or self.llm
        # General AI Mode ignores active document filters/provenance to guarantee strict context isolation
        selected_doc = (
            False
            if not policy.retrieval_enabled
            else bool(state.get("document_id") or state.get("document_ids")) or (state.get("suggestion_evidence") is not None)
        )

        if state.get("force_rag", False):
            if tid:
                with self.observability.span(
                    tid, "query_router", metadata={"forced": "evaluation"}
                ):
                    decision = RouteDecision(
                        mode="rag",
                        reason="evaluation_forced_document_retrieval",
                        skip_retrieval=False,
                        explicit_doc_intent=True,
                        allow_general_fallback=False,
                        intent_category="document",
                        confidence=1.0,
                    )
            else:
                decision = RouteDecision(
                    mode="rag",
                    reason="evaluation_forced_document_retrieval",
                    skip_retrieval=False,
                    explicit_doc_intent=True,
                    allow_general_fallback=False,
                    intent_category="document",
                    confidence=1.0,
                )
        elif tid:
            with self.observability.span(tid, "query_router"):
                decision = self.router.classify(
                    query=query,
                    history=history,
                    has_user_documents=bool(state.get("has_user_documents", False)),
                    selected_document=selected_doc,
                    cached_last_mode=last_mode,  # type: ignore[arg-type]
                    is_llm_live=effective_llm.is_live,
                    knowledge_mode=knowledge_mode,
                    resolution=resolution,
                )
        else:
            decision = self.router.classify(
                query=query,
                history=history,
                has_user_documents=bool(state.get("has_user_documents", False)),
                selected_document=selected_doc,
                cached_last_mode=last_mode,  # type: ignore[arg-type]
                is_llm_live=effective_llm.is_live,
                knowledge_mode=knowledge_mode,
                resolution=resolution,
            )

        trace = list(state.get("execution_trace", []))
        trace.append(f"route:{decision.mode}:{decision.reason}")
        uses_ctx = bool(
            decision.uses_conversation_context
            or (resolution is not None and resolution.uses_conversation_context)
        )
        trace.append("conversation_context:used" if uses_ctx else "conversation_context:omitted")
        skip_ret = (
            True
            if (
                not policy.retrieval_enabled
                or decision.skip_retrieval
                or decision.reason in ("historical_citation_lookup", "ambiguous_reference_clarification")
            )
            else False
        )
        is_casual = bool(
            not state.get("force_rag", False)
            and getattr(decision, "is_casual_conversation", False)
        )
        return {
            "knowledge_mode": knowledge_mode,
            "conversation_mode": decision.mode,
            "route_reason": decision.reason,
            "skip_retrieval": skip_ret,
            "is_casual_conversation": is_casual,
            "explicit_doc_intent": False if (not policy.retrieval_enabled and decision.reason != "historical_citation_lookup") else decision.explicit_doc_intent,
            "allow_general_fallback": False if not policy.general_ai_fallback_allowed else decision.allow_general_fallback,
            "uses_conversation_context": uses_ctx,
            "execution_trace": trace,
        }

    async def _node_general_generation(self, state: RAGGraphState) -> Dict[str, Any]:
        """Generate natural multi-turn conversational response directly via Groq without RAG constraints."""
        query = state.get("sanitized_query") or state["query"]
        history = state.get("history", [])
        conv_id = state.get("conversation_id", "default")
        tid = state.get("trace_id")
        trace = list(state.get("execution_trace", []))
        generation_llm = state.get("generation_llm") or self.llm
        policy = resolve_mode_policy(
            state.get("knowledge_mode"), omitted_default="hybrid_knowledge"
        )
        knowledge_mode: KnowledgeModeType = policy.mode
        is_casual = bool(
            state.get("is_casual_conversation", False)
            or is_pure_casual_conversation(query)
        )
        if not policy.general_ai_enabled and not is_casual:
            return await self._node_unsupported_refusal(state)

        trace.append(
            "generation:casual_conversation" if is_casual else "generation:general_chat"
        )
        response_history = (
            sanitize_history_for_mode(history, policy)
            if state.get("uses_conversation_context", False)
            else []
        )
        generation_query = build_selected_context_query(
            query, state.get("selected_context")
        )
        sys_override = (
            CASUAL_CONVERSATION_SYSTEM_PROMPT
            if (is_casual and knowledge_mode != "general_ai")
            else (GENERAL_AI_MODE_SYSTEM_PROMPT if knowledge_mode == "general_ai" else None)
        )
        intent_spec = await resolve_response_intent_with_llm(
            query,
            [{"role": getattr(m, "role", ""), "content": getattr(m, "content", "")} for m in response_history],
            llm_client=generation_llm,
        )
        fmt_directive = build_format_directive(intent_spec, knowledge_mode=knowledge_mode)
        gen_kwargs: Dict[str, Any] = {
            "query": generation_query,
            "history": response_history,
        }
        sig_params = inspect.signature(generation_llm.generate_general).parameters
        if "system_prompt_override" in sig_params:
            gen_kwargs["system_prompt_override"] = sys_override
        if fmt_directive and "format_directive" in sig_params:
            gen_kwargs["format_directive"] = fmt_directive
        if "temperature" in sig_params:
            gen_kwargs["temperature"] = intent_spec.recommended_temperature(knowledge_mode)
        if "max_tokens" in sig_params:
            gen_kwargs["max_tokens"] = intent_spec.recommended_max_tokens

        if tid:
            with self.observability.span(tid, "general_generation"):
                answer = await generation_llm.generate_general(**gen_kwargs)
        else:
            answer = await generation_llm.generate_general(**gen_kwargs)

        if intent_spec.strict_json_only:
            json_res = await validate_or_repair_json(
                raw_text=answer,
                query=query,
                spec=intent_spec,
                llm_client=generation_llm,
            )
            if json_res.is_valid:
                answer = json_res.normalized_text
                trace.append("json_validated:valid")
        else:
            answer = sanitize_non_document_citations(answer)

        assistant_resp = normalize_response(
            answer,
            intent_spec,
            query=query,
            sources=[],
            citations=[],
        )
        answer = assistant_resp.content
        if assistant_resp.metadata.get("normalized"):
            trace.append(f"response_normalized:{assistant_resp.metadata.get('normalization_reason', 'ok')}")

        follow_ups: List[str] = []
        if not state.get("skip_follow_up_generation", False):
            follow_ups = await self.memory.suggest_follow_ups(
                query=query,
                answer=answer,
                context_chunks=[],
                llm_client=generation_llm,
                history=history,
                document_count=1 if state.get("has_user_documents", False) else 0,
                is_casual=is_casual,
                is_guest=state.get("user_id", "").startswith("guest_"),
            )

        self.memory.add_turn(
            conversation_id=conv_id, user_message=query, assistant_message=answer
        )
        self.memory.set_last_mode(conv_id, "general_chat")

        fallback_reason = (
            "casual_conversation"
            if is_casual
            else (state.get("route_reason") or "general_chat")
        )
        gen_route = (
            "casual_conversation"
            if is_casual
            else ("general_ai_direct" if knowledge_mode == "general_ai" else "hybrid_no_docs_general")
        )
        resp_type, ground_status, resp_mode = resolve_response_classification(
            knowledge_mode=knowledge_mode,
            conversation_mode="general_chat",
            unsupported_question=False,
            source_types=resolve_source_types(
                conversation_mode="general_chat",
                answer=answer,
                verified_document_citations=[],
                conversation_context_used=state.get("uses_conversation_context", False),
                execution_trace=trace,
            ),
            verified_document_citations=[],
            answer=answer,
            evidence_available=False,
            execution_trace=trace,
            route_reason=state.get("route_reason"),
            retrieval_performed=False,
            is_casual_conversation=is_casual,
        )
        append_knowledge_mode_trace(
            trace,
            knowledge_mode=knowledge_mode,
            execution_path=gen_route,
            validation_executed=False,
            response_classification=resp_mode,
        )
        provenance = resolve_response_provenance(
            answer_source=resp_mode,
            knowledge_mode=knowledge_mode,
            checked_chunks=[],
            evidence_available=False,
            general_knowledge_used=not is_casual,
            fallback_reason=fallback_reason,
            selected_knowledge_mode=to_selected_knowledge_mode(knowledge_mode),
            response_type=resp_type,
            grounding_status=ground_status,
            retrieval_performed=False,
        )
        report = GuardrailReport(
            input_safe=state.get("input_safe", True),
            unsupported_question=False,
            is_grounded=True,
            response_mode=resp_mode,
            hallucination_risk="low",
            grounding_score=1.0,
            violations=state.get("violations", []),
            warnings=["mode:casual_conversation"] if is_casual else ["mode:general_chat"],
            tenant_user_id=state.get("user_id", "default"),
            provenance=provenance,
        )
        quality_report = ResponseQualityEvaluator().evaluate_response(
            query=query,
            content=answer,
            response_format=assistant_resp.format,
            intent_spec=intent_spec,
            knowledge_mode=knowledge_mode,
            citations_count=0,
            is_insufficient_evidence=False,
            response_type=resp_type,
            general_ai_leak_detected=False,
        )
        return {
            "answer": answer,
            "conversation_mode": "general_chat",
            "uses_conversation_context": state.get("uses_conversation_context", False),
            "retrieved_chunks": [],
            "citations": [],
            "guardrail_report": report,
            "response_provenance": provenance,
            "fallback_reason": fallback_reason,
            "suggested_follow_ups": follow_ups,
            "execution_trace": trace,
            "retrieval_executed": False,
            "dense_search_executed": False,
            "bm25_executed": False,
            "reranking_executed": False,
            "document_context_injected": False,
            "evidence_gate_executed": False,
            "fallback_executed": False,
            "fallback_type": "none",
            "generation_route": gen_route,
            "response_format": intent_spec.format_kind,
            "response_contract_format": assistant_resp.format,
            "response_intent": assistant_resp.intent,
            "quality_evaluation": quality_report.model_dump(),
            "general_ai_leak_detected": False,
        }

    async def _node_general_fallback(self, state: RAGGraphState) -> Dict[str, Any]:
        """Invoke source-aware General AI fallback after retrieval finds insufficient evidence."""
        policy = resolve_mode_policy(
            state.get("knowledge_mode"), omitted_default="hybrid_knowledge"
        )
        if not policy.general_ai_enabled:
            # Strict defense-in-depth: Strict Docs can NEVER run general fallback
            return await self._node_unsupported_refusal(state)
        query = state.get("sanitized_query") or state["query"]
        history = state.get("history", [])
        conv_id = state.get("conversation_id", "default")
        tid = state.get("trace_id")
        trace = list(state.get("execution_trace", []))
        fallback_reason = state.get("unsupported_reason") or "insufficient_document_evidence"
        trace.append(f"route_fallback:general_fallback:{fallback_reason}")
        trace.append("generation:general_fallback")
        generation_llm = state.get("generation_llm") or self.llm
        knowledge_mode: KnowledgeModeType = normalize_knowledge_mode(
            state.get("knowledge_mode"), default="hybrid_knowledge"
        )
        response_history = (
            filter_history_for_general_ai(history)
            if state.get("uses_conversation_context", False)
            else []
        )
        generation_query = build_selected_context_query(
            query, state.get("selected_context")
        )
        candidate_filenames = state.get("candidate_filenames") or []
        checked_chunks = state.get("checked_chunks") or []
        assessment = state.get("evidence_assessment")
        intent_spec = await resolve_response_intent_with_llm(
            query,
            [{"role": getattr(m, "role", ""), "content": getattr(m, "content", "")} for m in response_history],
            llm_client=generation_llm,
        )
        fmt_directive = build_format_directive(intent_spec, knowledge_mode=knowledge_mode)
        fb_kwargs: Dict[str, Any] = {
            "query": generation_query,
            "history": response_history,
            "available_filenames": candidate_filenames or None,
            "fallback_reason": fallback_reason,
        }
        fb_sig = inspect.signature(generation_llm.generate_general_fallback).parameters
        if fmt_directive and "format_directive" in fb_sig:
            fb_kwargs["format_directive"] = fmt_directive
        if "temperature" in fb_sig:
            fb_kwargs["temperature"] = intent_spec.recommended_temperature(knowledge_mode)
        if "max_tokens" in fb_sig:
            fb_kwargs["max_tokens"] = intent_spec.recommended_max_tokens

        if tid:
            with self.observability.span(tid, "general_fallback"):
                answer = await generation_llm.generate_general_fallback(**fb_kwargs)
        else:
            answer = await generation_llm.generate_general_fallback(**fb_kwargs)

        if intent_spec.strict_json_only:
            json_res = await validate_or_repair_json(
                raw_text=answer,
                query=query,
                spec=intent_spec,
                llm_client=generation_llm,
                context_chunks=checked_chunks,
            )
            if json_res.is_valid:
                answer = json_res.normalized_text
                trace.append("json_validated:valid")
        else:
            answer = sanitize_non_document_citations(answer)

        assistant_resp = normalize_response(
            answer,
            intent_spec,
            query=query,
            sources=[],
            citations=[],
        )
        answer = assistant_resp.content
        if assistant_resp.metadata.get("normalized"):
            trace.append(f"response_normalized:{assistant_resp.metadata.get('normalization_reason', 'ok')}")

        follow_ups: List[str] = []
        if not state.get("skip_follow_up_generation", False):
            follow_ups = await self.memory.suggest_follow_ups(
                query=query,
                answer=answer,
                context_chunks=[],
                llm_client=generation_llm,
                history=history,
                document_count=1 if state.get("has_user_documents", False) else 0,
                is_casual=False,
                is_guest=state.get("user_id", "").startswith("guest_"),
            )

        self.memory.add_turn(
            conversation_id=conv_id, user_message=query, assistant_message=answer
        )
        self.memory.set_last_mode(conv_id, "general_chat")
        append_knowledge_mode_trace(
            trace,
            knowledge_mode=knowledge_mode,
            execution_path="hybrid_fallback",
            validation_executed=True,
            response_classification="GENERAL_KNOWLEDGE",
        )

        provenance = resolve_response_provenance(
            answer_source="GENERAL_KNOWLEDGE",
            knowledge_mode=knowledge_mode,
            checked_chunks=checked_chunks,
            evidence_available=False,
            general_knowledge_used=True,
            fallback_reason=fallback_reason,
            evidence_assessment=assessment,
            selected_knowledge_mode=to_selected_knowledge_mode(knowledge_mode),
            response_type="general_ai",
            grounding_status="not_required",
            retrieval_performed=bool(state.get("retrieval_executed", False)),
        )
        report = GuardrailReport(
            input_safe=state.get("input_safe", True),
            unsupported_question=False,
            is_grounded=False,
            response_mode="GENERAL_KNOWLEDGE",
            hallucination_risk="low",
            grounding_score=1.0,
            violations=state.get("violations", []),
            warnings=[f"fallback:{fallback_reason}"],
            tenant_user_id=state.get("user_id", "default"),
            provenance=provenance,
        )
        quality_report = ResponseQualityEvaluator().evaluate_response(
            query=query,
            content=answer,
            response_format=assistant_resp.format,
            intent_spec=intent_spec,
            knowledge_mode=knowledge_mode,
            citations_count=0,
            is_insufficient_evidence=False,
            response_type="general_ai",
            general_ai_leak_detected=False,
        )
        return {
            "answer": answer,
            "conversation_mode": "general_chat",
            "uses_conversation_context": state.get("uses_conversation_context", False),
            "retrieved_chunks": [],
            "citations": [],
            "guardrail_report": report,
            "response_provenance": provenance,
            "fallback_reason": fallback_reason,
            "suggested_follow_ups": follow_ups,
            "execution_trace": trace,
            "document_context_injected": False,
            "fallback_executed": True,
            "fallback_type": "general_ai",
            "generation_route": "hybrid_general_fallback",
            "response_format": intent_spec.format_kind,
            "response_contract_format": assistant_resp.format,
            "response_intent": assistant_resp.intent,
            "quality_evaluation": quality_report.model_dump(),
            "general_ai_leak_detected": False,
        }

    async def _node_query_intelligence(self, state: RAGGraphState) -> Dict[str, Any]:
        """Apply the selected query transformation technique on the sanitized query."""
        query = state.get("sanitized_query") or state["query"]
        history = (
            state.get("history", [])
            if state.get("uses_conversation_context", False)
            else []
        )
        mode = state.get("query_mode", "rewrite")
        tid = state.get("trace_id")

        trace = list(state.get("execution_trace", []))
        trace.append(f"query_intelligence:{mode}")

        transformed_query = query
        sub_queries: List[str] = []
        hypothetical_doc: Optional[str] = None
        step_back_query: Optional[str] = None

        async def _run_transform():
            nonlocal transformed_query, sub_queries, hypothetical_doc, step_back_query
            if mode == "direct":
                transformed_query = query
            elif mode == "rewrite":
                transformed_query = await self.transformer.rewrite_query(
                    query=query, history=history
                )
                if detect_comparison_or_compound_query(transformed_query):
                    sub_queries = await self.transformer.decompose_query(
                        query=transformed_query
                    )
                    if len(sub_queries) > 1:
                        trace.append(f"comparison_decompose:{len(sub_queries)}")
            elif mode == "decompose":
                sub_queries = await self.transformer.decompose_query(query=query)
            elif mode == "hyde":
                hypothetical_doc = await self.transformer.generate_hyde(query=query)
            elif mode == "step_back":
                step_back_query = await self.transformer.generate_step_back_query(
                    query=query
                )
            elif mode == "multi_query":
                sub_queries = await self.transformer.generate_multi_queries(
                    query=query, count=3
                )

        if tid:
            with self.observability.span(tid, f"query_transform:{mode}"):
                await _run_transform()
        else:
            await _run_transform()

        return {
            "transformed_query": transformed_query,
            "sub_queries": sub_queries,
            "hypothetical_doc": hypothetical_doc,
            "step_back_query": step_back_query,
            "execution_trace": trace,
        }

    async def _node_retrieval(self, state: RAGGraphState) -> Dict[str, Any]:
        """Execute tenant-isolated retrieval matching the transformed query."""
        policy = resolve_mode_policy(
            state.get("knowledge_mode"), omitted_default="hybrid_knowledge"
        )
        if not policy.retrieval_enabled and not state.get("force_rag"):
            return {
                "retrieved_chunks": [],
                "evidence_stale_note": None,
                "execution_trace": [*list(state.get("execution_trace", [])), "retrieval:blocked_by_general_ai_policy"],
                "retrieval_executed": False,
                "dense_search_executed": False,
                "bm25_executed": False,
                "reranking_executed": False,
            }

        mode = state.get("query_mode", "rewrite")
        strategy = state.get("strategy", "hybrid")
        top_k = state.get("top_k", 4)
        doc_id = state.get("document_id")
        doc_ids = state.get("document_ids")
        ws_id = state.get("workspace_id")
        user_id = state.get("user_id", "default")
        threshold = state.get("score_threshold")
        tid = state.get("trace_id")
        provenance = state.get("suggestion_evidence")

        trace = list(state.get("execution_trace", []))
        trace.append(f"retrieval:{strategy}:user={user_id}")

        retrieved_chunks: List[RetrievedChunk] = []
        dense_exec = strategy in ("dense", "hybrid", "hybrid_rerank")
        bm25_exec = strategy in ("bm25", "hybrid", "hybrid_rerank")
        rerank_exec = strategy == "hybrid_rerank" and bool(getattr(self.retriever, "reranker", None))
        sub_queries = state.get("sub_queries") or []
        eff_multi_k = top_k

        async def _do_search() -> List[RetrievedChunk]:
            nonlocal dense_exec, bm25_exec, rerank_exec
            orig_q = state.get("sanitized_query") or state["query"]
            # Exhaustive / multi-record / page-scoped queries bypass top_k truncation safely
            # by reading all tenant-scoped matching chunks in true document/page/row order.
            from app.retrieval.exhaustive import retrieve_exhaustive_chunks

            ex_chunks, ex_spec, ex_note = await anyio.to_thread.run_sync(
                lambda: retrieve_exhaustive_chunks(
                    self.retriever.bm25_index,
                    query=orig_q,
                    user_id=user_id,
                    workspace_id=ws_id,
                    document_id=doc_id,
                    document_ids=doc_ids,
                )
            )
            if ex_spec.is_exhaustive and ex_chunks:
                dense_exec = False
                bm25_exec = True
                rerank_exec = False
                trace.append(
                    f"retrieval:exhaustive:chunks={len(ex_chunks)}:pages={ex_spec.target_pages or 'all'}"
                )
                if ex_note:
                    trace.append("exhaustive_completeness_note:attached")
                return ex_chunks

            if (mode in ("decompose", "multi_query") or len(sub_queries) >= 2) and sub_queries:
                return await self.multi_retriever.execute_multi_search(
                    queries=sub_queries,
                    top_k=eff_multi_k,
                    strategy=strategy,
                    document_id=doc_id,
                    document_ids=doc_ids,
                    user_id=user_id,
                    workspace_id=ws_id,
                    score_threshold=threshold,
                    original_query=orig_q,
                )
            elif mode == "hyde" and state.get("hypothetical_doc"):
                return await self.multi_retriever.execute_multi_search(
                    queries=[
                        orig_q,
                        state["hypothetical_doc"],
                    ],
                    top_k=top_k,
                    strategy=strategy,
                    document_id=doc_id,
                    document_ids=doc_ids,
                    user_id=user_id,
                    workspace_id=ws_id,
                    score_threshold=threshold,
                    original_query=orig_q,
                )
            elif mode == "step_back" and state.get("step_back_query"):
                return await self.multi_retriever.execute_multi_search(
                    queries=[
                        orig_q,
                        state["step_back_query"],
                    ],
                    top_k=top_k,
                    strategy=strategy,
                    document_id=doc_id,
                    document_ids=doc_ids,
                    user_id=user_id,
                    workspace_id=ws_id,
                    score_threshold=threshold,
                    original_query=orig_q,
                )
            else:
                active_q = (
                    state.get("transformed_query")
                    or state.get("sanitized_query")
                    or state["query"]
                )
                eff_k = max(top_k, 8) if is_document_overview_query(active_q) else top_k

                def record_retrieval_stage(**stage: Any) -> None:
                    if tid:
                        self.observability.record_span(
                            trace_id=tid,
                            name=stage["name"],
                            start_time=stage["start_time"],
                            end_time=stage["end_time"],
                            duration_ms=stage["duration_ms"],
                            metadata=stage.get("metadata"),
                            status=stage.get("status", "completed"),
                            status_message=stage.get("status_message"),
                        )

                def search_with_stage_metrics():
                    return self.retriever.search_with_metrics(
                        query=active_q,
                        top_k=eff_k,
                        strategy=strategy,
                        document_id=doc_id,
                        document_ids=doc_ids,
                        user_id=user_id,
                        workspace_id=ws_id,
                        score_threshold=threshold,
                        stage_callback=record_retrieval_stage,
                    )

                ret_resp = await anyio.to_thread.run_sync(search_with_stage_metrics)
                dense_exec = bool(getattr(ret_resp.metrics, "dense_search_executed", dense_exec))
                bm25_exec = bool(getattr(ret_resp.metrics, "bm25_executed", bm25_exec))
                rerank_exec = bool(getattr(ret_resp.metrics, "reranking_executed", rerank_exec))
                return ret_resp.results

        if tid:
            with self.observability.span(tid, f"retrieval:{strategy}"):
                retrieved_chunks = await _do_search()
        else:
            retrieved_chunks = await _do_search()

        # Section-aware semantic evidence organization for structured profile/resume queries
        # (non-exhaustive path, strictly tenant-scoped via BM25Index.get_chunks_for_user).
        if "retrieval:exhaustive:" not in " ".join(trace):
            from app.intelligence.evidence_organizer import expand_section_evidence

            sec_chunks, sec_plan, sec_applied = await anyio.to_thread.run_sync(
                lambda: expand_section_evidence(
                    self.retriever.bm25_index,
                    query=state.get("sanitized_query") or state["query"],
                    retrieved_chunks=retrieved_chunks,
                    user_id=user_id,
                    workspace_id=ws_id,
                    document_id=doc_id,
                    document_ids=doc_ids,
                )
            )
            if sec_applied and sec_chunks:
                retrieved_chunks = sec_chunks
                trace.append(
                    f"evidence:section_organized:{sec_plan.intent}:chunks={len(sec_chunks)}"
                )

        hist_sources = list(state.get("historical_sources") or [])
        if state.get("is_previous_answer_elaboration") and hist_sources:
            retrieved_chunks = merge_verified_and_retrieved_chunks(
                hist_sources,
                retrieved_chunks,
                limit=max(eff_multi_k, 8),
            )
            trace.append(f"historical_sources:retained={len(hist_sources)}")

        stale_note: Optional[str] = None
        if provenance is not None:
            ev_check = await anyio.to_thread.run_sync(
                lambda: verify_live_suggestion_evidence_auth(
                    provenance=provenance,
                    owner_id=user_id,
                    workspace_id=ws_id,
                    active_document_id=doc_id,
                    active_document_ids=doc_ids,
                )
            )
            stale_note = ev_check.stale_explanation
            if stale_note:
                trace.append("suggestion_evidence:stale_or_missing")
            if ev_check.verified_chunks:
                retrieved_chunks = merge_verified_and_retrieved_chunks(
                    ev_check.verified_chunks,
                    retrieved_chunks,
                    limit=max(eff_multi_k, 8),
                )
                trace.append(f"suggestion_evidence:verified={len(ev_check.verified_chunks)}")

        return {
            "retrieved_chunks": retrieved_chunks,
            "evidence_stale_note": stale_note,
            "execution_trace": trace,
            "retrieval_executed": True,
            "dense_search_executed": dense_exec,
            "bm25_executed": bm25_exec,
            "reranking_executed": rerank_exec,
        }

    async def _node_relevance_gate(self, state: RAGGraphState) -> Dict[str, Any]:
        """Enforce relevance score thresholds and detect unsupported questions."""
        trace = list(state.get("execution_trace", []))
        chunks = state.get("retrieved_chunks", [])
        tid = state.get("trace_id")

        if not state.get("enable_guardrails", True):
            trace.append("relevance_gate:bypassed")
            assessment = self.relevance_gate.assess_evidence(
                query=state.get("sanitized_query") or state["query"],
                chunks=chunks,
                score_threshold=state.get("score_threshold"),
                sub_queries=list(state.get("sub_queries") or []) or None,
            )
            return {
                "retrieved_chunks": chunks,
                "checked_chunks": chunks,
                "evidence_assessment": assessment,
                "candidate_filenames": list(
                    dict.fromkeys(c.filename for c in chunks if getattr(c, "filename", None))
                ),
                "unsupported_question": False,
                "unsupported_reason": None,
                "execution_trace": trace,
            }

        query_for_check = (
            state.get("transformed_query")
            or state.get("sanitized_query")
            or state["query"]
        )
        provenance = state.get("suggestion_evidence")
        comp_sub_queries = list(state.get("sub_queries") or [])
        if provenance and provenance.components and not comp_sub_queries:
            comp_sub_queries = list(provenance.components)
        if tid:
            with self.observability.span(tid, "relevance_gate"):
                assessment = self.relevance_gate.assess_evidence(
                    query=query_for_check,
                    chunks=chunks,
                    score_threshold=state.get("score_threshold"),
                    sub_queries=comp_sub_queries or None,
                )
        else:
            assessment = self.relevance_gate.assess_evidence(
                query=query_for_check,
                chunks=chunks,
                score_threshold=state.get("score_threshold"),
                sub_queries=comp_sub_queries or None,
            )

        if not assessment.is_supported and hasattr(self.retriever, "search_secondary_targeted"):
            sec_hits = await anyio.to_thread.run_sync(
                lambda: self.retriever.search_secondary_targeted(
                    query=state.get("sanitized_query") or state["query"],
                    top_k=max(int(state.get("top_k", 4)), 4),
                    document_id=state.get("document_id"),
                    document_ids=state.get("document_ids"),
                    user_id=state.get("user_id", "default"),
                    workspace_id=state.get("workspace_id"),
                )
            )
            if sec_hits:
                merged_chunks = merge_verified_and_retrieved_chunks(
                    sec_hits, chunks, limit=max(len(sec_hits) + len(chunks), 8)
                )
                sec_assessment = self.relevance_gate.assess_evidence(
                    query=state.get("sanitized_query") or state["query"],
                    chunks=merged_chunks,
                    score_threshold=state.get("score_threshold"),
                    sub_queries=comp_sub_queries or None,
                )
                if sec_assessment.is_supported:
                    chunks = merged_chunks
                    assessment = sec_assessment
                    trace.append(f"retrieval:secondary_targeted:recovered={len(sec_hits)}")

        candidate_filenames = list(
            dict.fromkeys(c.filename for c in chunks if getattr(c, "filename", None))
        )
        trace.append(
            f"relevance_gate:{'supported' if assessment.is_supported else 'unsupported'}:{assessment.evidence_level}"
        )
        return {
            "retrieved_chunks": assessment.surviving_chunks,
            "checked_chunks": chunks,
            "evidence_assessment": assessment,
            "candidate_filenames": candidate_filenames,
            "unsupported_question": not assessment.is_supported,
            "unsupported_reason": assessment.reason,
            "execution_trace": trace,
            "evidence_gate_executed": True,
        }

    async def _node_unsupported_refusal(self, state: RAGGraphState) -> Dict[str, Any]:
        """Handle unsupported document queries with explicit insufficient-evidence reporting."""
        query = state.get("sanitized_query") or state["query"]
        conv_id = state.get("conversation_id", "default")
        tid = state.get("trace_id")
        trace = list(state.get("execution_trace", []))
        trace.append("unsupported_refusal")
        reason = state.get("unsupported_reason") or "Insufficient relevant context."

        generation_llm = state.get("generation_llm") or self.llm
        response_history = (
            state.get("history", [])
            if state.get("uses_conversation_context", False)
            else []
        )
        generation_query = build_selected_context_query(
            query, state.get("selected_context")
        )
        candidate_filenames = state.get("candidate_filenames") or []
        stale_note = state.get("evidence_stale_note")
        policy = resolve_mode_policy(
            state.get("knowledge_mode"), omitted_default="hybrid_knowledge"
        )
        knowledge_mode: KnowledgeModeType = policy.mode
        leaked_general = False
        strict_gap = not policy.general_ai_enabled
        if stale_note and not generation_llm.is_live:
            answer = f"{stale_note} {UNSUPPORTED_REFUSAL_MESSAGE}"
        elif generation_llm.is_live:
            if state.get("has_user_documents", False):
                gap_query = (
                    f"{generation_query}\n\n[{stale_note}]" if stale_note else generation_query
                )
                gap_kw: Dict[str, Any] = {
                    "query": gap_query,
                    "history": sanitize_history_for_mode(response_history, policy),
                    "available_filenames": candidate_filenames or None,
                }
                if "strict_mode" in inspect.signature(generation_llm.generate_conversational_gap).parameters:
                    gap_kw["strict_mode"] = strict_gap
                if tid:
                    with self.observability.span(tid, "conversational_gap"):
                        answer = await generation_llm.generate_conversational_gap(**gap_kw)
                else:
                    answer = await generation_llm.generate_conversational_gap(**gap_kw)
                if strict_gap:
                    answer, leaked_general = strip_general_knowledge_from_strict_answer(
                        answer, UNSUPPORTED_REFUSAL_MESSAGE
                    )
                self.memory.add_turn(conv_id, query, answer)
                # Preserve RAG mode so subsequent document follow-ups continue querying documents
                self.memory.set_last_mode(conv_id, "rag")
            else:
                if knowledge_mode == "strict_document":
                    base_empty = (
                        f"{UNSUPPORTED_REFUSAL_MESSAGE} "
                        "No uploaded documents are indexed in this workspace for Strict Document Mode. "
                        "Upload or select relevant files, or switch to Hybrid or General AI Mode."
                    )
                else:
                    base_empty = (
                        "It looks like there aren't any documents uploaded in this workspace yet. "
                        "You can upload or select a file in the Documents tab, or let me know if you'd like to explore this topic from general knowledge."
                    )
                answer = f"{stale_note} {base_empty}" if stale_note else base_empty
        else:
            answer = UNSUPPORTED_REFUSAL_MESSAGE

        append_knowledge_mode_trace(
            trace,
            knowledge_mode=knowledge_mode,
            execution_path="strict_insufficient_evidence" if knowledge_mode == "strict_document" else "rag_insufficient_evidence",
            validation_executed=True,
            response_classification="INSUFFICIENT_EVIDENCE",
        )
        provenance_obj = resolve_response_provenance(
            answer_source="INSUFFICIENT_EVIDENCE",
            knowledge_mode=knowledge_mode,
            checked_chunks=state.get("checked_chunks") or [],
            evidence_available=False,
            general_knowledge_used=False,
            fallback_reason=reason,
            evidence_assessment=state.get("evidence_assessment"),
            selected_knowledge_mode=to_selected_knowledge_mode(knowledge_mode),
            response_type="insufficient_evidence",
            grounding_status="insufficient",
            retrieval_performed=bool(state.get("retrieval_executed", False)),
        )
        report = GuardrailReport(
            input_safe=True,
            unsupported_question=True,
            is_grounded=False,
            response_mode="INSUFFICIENT_EVIDENCE",
            hallucination_risk="low",
            grounding_score=1.0,
            violations=[],
            warnings=[reason],
            tenant_user_id=state.get("user_id", "default"),
            provenance=provenance_obj,
        )
        return {
            "answer": answer,
            "conversation_mode": "rag",
            "uses_conversation_context": state.get("uses_conversation_context", False),
            "citations": [],
            "guardrail_report": report,
            "response_provenance": provenance_obj,
            "fallback_reason": reason,
            "suggested_follow_ups": [],
            "execution_trace": trace,
            "document_context_injected": False,
            "fallback_executed": False,
            "fallback_type": "none",
            "generation_route": "strict_insufficient_evidence" if strict_gap else "rag_insufficient_evidence",
            "response_format": "text",
            "general_ai_leak_detected": leaked_general,
        }

    async def _node_generation(self, state: RAGGraphState) -> Dict[str, Any]:
        """Synthesize final grounded response and suggest follow-up questions."""
        query = state.get("sanitized_query") or state["query"]
        chunks = state.get("retrieved_chunks", [])
        conv_id = state.get("conversation_id", "default")
        tid = state.get("trace_id")
        trace = list(state.get("execution_trace", []))
        trace.append("generation:grounded_synthesis")
        generation_llm = state.get("generation_llm") or self.llm
        policy = resolve_mode_policy(
            state.get("knowledge_mode"), omitted_default="hybrid_knowledge"
        )
        knowledge_mode: KnowledgeModeType = policy.mode
        response_history = (
            sanitize_history_for_mode(state.get("history", []), policy)
            if state.get("uses_conversation_context", False)
            else []
        )
        generation_query = build_selected_context_query(
            query, state.get("selected_context")
        )
        provenance = state.get("suggestion_evidence")
        comp_list = list(state.get("sub_queries") or [])
        if provenance and provenance.components and not comp_list:
            comp_list = list(provenance.components)
        generation_query = build_comparison_generation_query(
            generation_query,
            chunks,
            components=comp_list,
            stale_note=state.get("evidence_stale_note"),
        )

        assessment = state.get("evidence_assessment")
        allow_hybrid_fallback = bool(
            policy.general_ai_fallback_allowed
            and not state.get("force_rag", False)
            and state.get("allow_general_fallback", False)
            and not state.get("evidence_stale_note")
            and generation_llm.is_live
        )
        use_hybrid_prompt = bool(
            allow_hybrid_fallback
            and assessment is not None
            and assessment.evidence_level == "partial"
        )
        if use_hybrid_prompt:
            trace.append("generation:hybrid_synthesis")

        intent_spec = await resolve_response_intent_with_llm(
            query,
            [{"role": getattr(m, "role", ""), "content": getattr(m, "content", "")} for m in response_history],
            llm_client=generation_llm,
        )
        fmt_directive = build_format_directive(intent_spec, knowledge_mode=knowledge_mode)
        if any(getattr(c, "section", None) for c in chunks):
            from app.intelligence.evidence_organizer import (
                build_semantic_evidence_brief,
                classify_document_intent,
            )

            sec_brief = build_semantic_evidence_brief(
                chunks, classify_document_intent(query), query=query
            )
            if sec_brief:
                fmt_directive = f"{fmt_directive}\n\n{sec_brief}" if fmt_directive else sec_brief
        from app.intelligence.writing_intelligence import (
            build_writing_plan,
            build_writing_plan_directive,
        )

        writing_plan = build_writing_plan(
            query,
            chunks,
            response_history,
            owner_id=str(state.get("user_id") or ""),
            workspace_id=str(state.get("workspace_id") or ""),
        )
        if writing_plan.artifact_type != "none":
            wp_directive = build_writing_plan_directive(writing_plan)
            if wp_directive:
                fmt_directive = f"{fmt_directive}\n\n{wp_directive}" if fmt_directive else wp_directive
                trace.append(
                    f"writing_plan:{writing_plan.artifact_type}:{writing_plan.recipient_category}:{writing_plan.technical_depth}"
                )
        gen_kwargs: Dict[str, Any] = {
            "query": generation_query,
            "context_chunks": chunks,
            "history": response_history,
        }
        sig_params = inspect.signature(generation_llm.generate).parameters
        if use_hybrid_prompt and "hybrid_mode" in sig_params:
            gen_kwargs["hybrid_mode"] = True
        if allow_hybrid_fallback and "allow_hybrid_fallback" in sig_params:
            gen_kwargs["allow_hybrid_fallback"] = True
        if fmt_directive and "format_directive" in sig_params:
            gen_kwargs["format_directive"] = fmt_directive
        if "temperature" in sig_params:
            gen_kwargs["temperature"] = intent_spec.recommended_temperature(knowledge_mode)
        if "max_tokens" in sig_params:
            gen_kwargs["max_tokens"] = intent_spec.recommended_max_tokens

        if tid:
            with self.observability.span(tid, "grounded_generation"):
                answer = await generation_llm.generate(**gen_kwargs)
        else:
            answer = await generation_llm.generate(**gen_kwargs)

        if intent_spec.strict_json_only:
            json_res = await validate_or_repair_json(
                raw_text=answer,
                query=query,
                spec=intent_spec,
                llm_client=generation_llm,
                context_chunks=chunks,
            )
            if json_res.is_valid:
                answer = json_res.normalized_text
                trace.append("json_validated:valid")

        assistant_resp = normalize_response(
            answer,
            intent_spec,
            query=query,
            sources=chunks,
            citations=[],
        )
        answer = assistant_resp.content
        if assistant_resp.metadata.get("normalized"):
            trace.append(f"response_normalized:{assistant_resp.metadata.get('normalization_reason', 'ok')}")

        leaked_general = False
        if not policy.general_ai_enabled:
            answer, leaked_general = strip_general_knowledge_from_strict_answer(
                answer, UNSUPPORTED_REFUSAL_MESSAGE
            )
            if leaked_general:
                trace.append("strict_policy:stripped_general_knowledge")

        follow_ups = []
        if not state.get("skip_follow_up_generation", False):
            follow_ups = await self.memory.suggest_follow_ups(
                query=query,
                answer=answer,
                context_chunks=chunks,
                llm_client=generation_llm,
                history=state.get("history", []),
                document_count=max(
                    len({c.filename for c in chunks if getattr(c, "filename", None)}),
                    1 if state.get("has_user_documents", False) else 0,
                ),
                is_casual=False,
                is_guest=state.get("user_id", "").startswith("guest_"),
            )

        self.memory.add_turn(
            conversation_id=conv_id,
            user_message=query,
            assistant_message=answer,
        )
        self.memory.set_last_mode(conv_id, "rag")

        return {
            "answer": answer,
            "conversation_mode": "rag",
            "uses_conversation_context": state.get("uses_conversation_context", False),
            "suggested_follow_ups": follow_ups,
            "execution_trace": trace,
            "document_context_injected": bool(chunks),
            "fallback_executed": False,
            "fallback_type": "none",
            "generation_route": (
                "hybrid_supplemented"
                if use_hybrid_prompt
                else ("strict_document_grounded" if not policy.general_ai_enabled else "hybrid_document_grounded")
            ),
            "response_format": intent_spec.format_kind,
            "response_contract_format": assistant_resp.format,
            "response_intent": assistant_resp.intent,
            "general_ai_leak_detected": leaked_general,
        }

    async def _node_output_guard(self, state: RAGGraphState) -> Dict[str, Any]:
        """Extract clickable citations, verify citation validity, and score hallucination risk."""
        answer = state.get("answer", "")
        chunks = state.get("retrieved_chunks", [])
        trace = list(state.get("execution_trace", []))
        tid = state.get("trace_id")
        query = state.get("sanitized_query") or state.get("query", "")
        intent_spec = analyze_response_intent(query)
        allow_elab = bool(
            intent_spec.wants_detailed
            or intent_spec.wants_examples
            or intent_spec.wants_code
            or intent_spec.format_kind in ("table", "bullets", "steps", "summary")
        )
        guard_kwargs: Dict[str, Any] = {"answer": answer, "chunks": chunks}
        guard_sig = inspect.signature(self.output_guard.validate).parameters
        if "allow_elaboration" in guard_sig:
            guard_kwargs["allow_elaboration"] = allow_elab
        if "strict_json_only" in guard_sig:
            guard_kwargs["strict_json_only"] = intent_spec.strict_json_only
        if "query" in guard_sig:
            guard_kwargs["query"] = state.get("sanitized_query") or state.get("query")

        if tid:
            with self.observability.span(tid, "output_guard"):
                output_val, citations = self.output_guard.validate(**guard_kwargs)
        else:
            output_val, citations = self.output_guard.validate(**guard_kwargs)

        if getattr(output_val, "suppressed_citation_indices", None):
            answer = strip_suppressed_citations_from_text(
                answer, output_val.suppressed_citation_indices, max_chunks=len(chunks)
            )

        from app.intelligence.writing_intelligence import (
            build_writing_plan,
            clean_external_writing_artifact,
            verify_external_writing_grounding,
        )

        wp = build_writing_plan(
            query,
            chunks,
            state.get("history", []),
            owner_id=str(state.get("user_id") or ""),
            workspace_id=str(state.get("workspace_id") or ""),
        )
        ext_writing_status: Optional[str] = None
        if wp.artifact_type != "none" and wp.should_omit_inline_citations and chunks:
            _src_text = "\n".join(c.text or "" for c in chunks)
            answer = clean_external_writing_artifact(
                answer,
                strip_citations=True,
                recipient_email=wp.extracted_recipient_email,
                source_text=_src_text,
            )
            ext_verif = verify_external_writing_grounding(answer, chunks, wp)
            ext_writing_status = ext_verif.status
            if ext_verif.verified_citations:
                citations = ext_verif.verified_citations
            if ext_verif.status == "grounded":
                output_val.is_grounded = True
                output_val.hallucination_risk = "low"
                output_val.grounding_score = ext_verif.grounding_score
                output_val.warnings = [
                    w for w in output_val.warnings
                    if not w.startswith("High hallucination risk:")
                ]
            elif ext_verif.status == "partial":
                output_val.is_grounded = True
                output_val.hallucination_risk = "medium"
                output_val.grounding_score = ext_verif.grounding_score
                cleaned_warnings = [
                    w for w in output_val.warnings
                    if not w.startswith("High hallucination risk:")
                ]
                output_val.warnings = list(dict.fromkeys([*cleaned_warnings, *ext_verif.warnings]))
            else:
                output_val.is_grounded = False
                output_val.grounding_score = ext_verif.grounding_score
                output_val.warnings = list(dict.fromkeys([*output_val.warnings, *ext_verif.warnings]))
            trace.append(
                f"external_writing_grounding:{ext_verif.status}:score={ext_verif.grounding_score}:facts={ext_verif.matched_fact_count}"
            )

        trace.append(
            f"output_guard:risk={output_val.hallucination_risk}:support={output_val.support_classification}"
            f":cits={len(citations)}:suppressed={len(output_val.suppressed_citation_indices or [])}"
        )

        has_gen_marker = has_general_knowledge_marker(answer)
        is_insufficient = (
            (ext_writing_status == "insufficient")
            or (
                ext_writing_status is None
                and (
                    is_pure_insufficient_evidence_answer(answer)
                    or (
                        (not output_val.is_grounded and output_val.hallucination_risk == "low")
                        and not has_gen_marker
                    )
                )
            )
        )
        verifier_partial_support = bool(
            ext_writing_status is None
            and output_val.support_classification == "partially_supported"
            and output_val.hallucination_risk in ("low", "medium")
            and len(chunks) > 0
            and any(v.get("supported") for v in (output_val.claim_verdicts or []))
        )
        partially_grounded = bool(
            ext_writing_status == "partial" or (verifier_partial_support and bool(citations))
        )
        knowledge_mode: KnowledgeModeType = normalize_knowledge_mode(
            state.get("knowledge_mode"), default="hybrid_knowledge"
        )
        retrieval_performed = bool(state.get("retrieval_executed", True))
        strict_json_grounded = bool(
            intent_spec.strict_json_only and output_val.is_grounded and len(chunks) > 0
        )
        source_types = resolve_source_types(
            conversation_mode="rag",
            answer=answer,
            verified_document_citations=citations,
            conversation_context_used=state.get("uses_conversation_context", False),
            execution_trace=trace,
        )
        resp_type, ground_status, response_mode = resolve_response_classification(
            knowledge_mode=knowledge_mode,
            conversation_mode="rag",
            unsupported_question=is_insufficient,
            source_types=source_types,
            verified_document_citations=citations,
            answer=answer,
            evidence_available=not is_insufficient,
            execution_trace=trace,
            route_reason=state.get("route_reason"),
            retrieval_performed=retrieval_performed,
            strict_json_grounded=strict_json_grounded,
            partially_grounded=partially_grounded,
            partial_claim_support=verifier_partial_support and not is_insufficient,
        )
        if response_mode == "INSUFFICIENT_EVIDENCE":
            is_insufficient = True
        assessment = state.get("evidence_assessment")
        will_post_fallback = bool(
            is_insufficient
            and knowledge_mode == "hybrid_knowledge"
            and state.get("allow_general_fallback", False)
            and not state.get("force_rag", False)
            and not state.get("evidence_stale_note")
        )
        fb_reason = (
            assessment.reason
            if (assessment is not None and (response_mode in ("HYBRID", "INSUFFICIENT_EVIDENCE") or will_post_fallback))
            else state.get("unsupported_reason")
        )
        if not will_post_fallback:
            append_knowledge_mode_trace(
                trace,
                knowledge_mode=knowledge_mode,
                execution_path="strict_rag" if knowledge_mode == "strict_document" else "hybrid_rag",
                validation_executed=True,
                response_classification=response_mode,
            )
        provenance_obj = resolve_response_provenance(
            answer_source=response_mode,
            knowledge_mode=knowledge_mode,
            checked_chunks=state.get("checked_chunks") or chunks,
            evidence_available=response_mode in ("DOCUMENT_GROUNDED", "PARTIALLY_GROUNDED", "HYBRID"),
            general_knowledge_used=response_mode in ("HYBRID", "GENERAL_KNOWLEDGE"),
            fallback_reason=fb_reason if response_mode != "DOCUMENT_GROUNDED" else None,
            evidence_assessment=assessment,
            selected_knowledge_mode=to_selected_knowledge_mode(knowledge_mode),
            response_type=resp_type,
            grounding_status=ground_status,
            retrieval_performed=retrieval_performed,
        )
        report = GuardrailReport(
            input_safe=state.get("input_safe", True),
            unsupported_question=is_insufficient,
            is_grounded=output_val.is_grounded and not is_insufficient,
            response_mode=response_mode,
            hallucination_risk=output_val.hallucination_risk,
            grounding_score=output_val.grounding_score,
            violations=state.get("violations", []),
            warnings=output_val.warnings,
            tenant_user_id=state.get("user_id", "default"),
            provenance=provenance_obj,
        )
        conv_id = state.get("conversation_id", "default")
        self.memory.attach_last_turn_metadata(
            conv_id,
            citations=citations,
            sources=chunks,
            knowledge_mode=knowledge_mode,
            response_mode=response_mode,
        )

        quality_report = ResponseQualityEvaluator().evaluate_response(
            query=query,
            content=answer,
            response_format=str(state.get("response_contract_format") or ("json" if intent_spec.strict_json_only else "markdown")),  # type: ignore[arg-type]
            intent_spec=intent_spec,
            knowledge_mode=knowledge_mode,
            citations_count=len(citations),
            is_insufficient_evidence=is_insufficient,
            response_type=resp_type,
            general_ai_leak_detected=bool(state.get("general_ai_leak_detected", False)),
        )
        return {
            "answer": answer,
            "citations": citations,
            "guardrail_report": report,
            "response_provenance": provenance_obj,
            "unsupported_question": is_insufficient,
            "unsupported_reason": fb_reason or ("insufficient_document_evidence" if is_insufficient else None),
            "fallback_reason": fb_reason if response_mode != "DOCUMENT_GROUNDED" else None,
            "execution_trace": trace,
            "response_contract_format": str(state.get("response_contract_format") or ("json" if intent_spec.strict_json_only else "markdown")),
            "response_intent": str(state.get("response_intent") or intent_spec.intent_category),
            "quality_evaluation": quality_report.model_dump(),
        }

    async def ainvoke(self, input_state: Dict[str, Any]) -> RAGGraphState:
        """Run the compiled LangGraph workflow asynchronously to completion with root trace."""
        conv_id = input_state.get("conversation_id", "default")
        if not input_state.get("history"):
            input_state["history"] = self.memory.get_history(conv_id)

        input_state.setdefault("execution_trace", [])
        input_state.setdefault("candidate_filenames", [])
        input_state.setdefault("user_id", "default")
        input_state.setdefault("enable_guardrails", True)
        input_state.setdefault("knowledge_mode", "hybrid_knowledge")
        input_state.setdefault("has_user_documents", False)
        input_state.setdefault("checked_chunks", [])
        input_state.setdefault("evidence_assessment", None)
        input_state.setdefault("fallback_reason", None)
        input_state.setdefault("response_provenance", None)
        input_state.setdefault("conversation_mode", "rag")
        input_state.setdefault("is_casual_conversation", False)
        input_state.setdefault("force_rag", False)
        input_state.setdefault("skip_follow_up_generation", False)
        input_state.setdefault("uses_conversation_context", False)
        input_state.setdefault("replace_message_id", None)
        input_state.setdefault("conversation_resolution", None)
        input_state.setdefault("historical_citations", [])
        input_state.setdefault("historical_sources", [])
        input_state.setdefault("is_previous_answer_elaboration", False)
        input_state.setdefault("generation_llm", None)
        input_state.setdefault("retrieval_executed", False)
        input_state.setdefault("dense_search_executed", False)
        input_state.setdefault("bm25_executed", False)
        input_state.setdefault("reranking_executed", False)
        input_state.setdefault("document_context_injected", False)
        input_state.setdefault("evidence_gate_executed", False)
        input_state.setdefault("fallback_executed", False)
        input_state.setdefault("fallback_type", "none")
        input_state.setdefault("generation_route", "unknown")
        input_state.setdefault("response_format", "text")
        input_state.setdefault("response_contract_format", "markdown")
        input_state.setdefault("response_intent", "question_answering")
        input_state.setdefault("quality_evaluation", None)
        input_state.setdefault("general_ai_leak_detected", False)
        input_state.setdefault("mode_telemetry", None)
        input_state.setdefault("policy_compliance", None)
        trace_model = getattr(
            input_state.get("generation_llm") or self.llm, "model", self.llm.model
        )

        # Initialize root Langfuse trace
        tid = input_state.get("trace_id")
        trace_record = self.observability.create_trace(
            name="rag_langgraph_pipeline",
            session_id=conv_id,
            user_id=input_state["user_id"],
            tags=["langgraph", "rag", input_state.get("strategy", "hybrid")],
            metadata={
                "strategy": input_state.get("strategy", "hybrid"),
                "query_mode": input_state.get("query_mode", "rewrite"),
                "top_k": input_state.get("top_k", 4),
                "force_rag": input_state.get("force_rag", False),
                "model": trace_model,
            },
            trace_id=tid,
        )
        input_state["trace_id"] = trace_record.trace_id

        try:
            final_state = await self.graph.ainvoke(input_state)
        except asyncio.CancelledError:
            self.observability.finalize_trace(
                trace_id=trace_record.trace_id,
                prompt_text=input_state.get("query", ""),
                model=trace_model,
                status="cancelled",
            )
            raise
        except Exception:
            self.observability.finalize_trace(
                trace_id=trace_record.trace_id,
                prompt_text=input_state.get("query", ""),
                model=trace_model,
                status="failed",
            )
            raise

        policy = resolve_mode_policy(
            final_state.get("knowledge_mode") or input_state.get("knowledge_mode"),
            omitted_default="hybrid_knowledge",
        )
        ev_assess = final_state.get("evidence_assessment")
        ev_suff = (
            ev_assess.evidence_level
            if ev_assess is not None and final_state.get("evidence_gate_executed")
            else ("insufficient" if final_state.get("unsupported_question") else "not_applicable")
        )
        rep = final_state.get("guardrail_report")
        resp_mode = rep.response_mode if rep is not None else None
        prov_obj = final_state.get("response_provenance") or (
            rep.provenance if rep is not None else None
        )
        cits = final_state.get("citations") or []
        req_format = str(final_state.get("response_format") or "text")
        if req_format == "prose":
            req_format = "text"
        mode_tele = build_mode_telemetry(
            policy=policy,
            retrieval_executed=bool(final_state.get("retrieval_executed", False)),
            dense_search_executed=bool(final_state.get("dense_search_executed", False)),
            bm25_executed=bool(final_state.get("bm25_executed", False)),
            reranking_executed=bool(final_state.get("reranking_executed", False)),
            document_context_injected=bool(final_state.get("document_context_injected", False)),
            evidence_gate_executed=bool(final_state.get("evidence_gate_executed", False)),
            evidence_sufficiency=ev_suff,
            generation_route=str(final_state.get("generation_route") or final_state.get("route_reason") or "unknown"),
            fallback_executed=bool(final_state.get("fallback_executed", False)),
            fallback_type="general_ai" if final_state.get("fallback_executed") else "none",
            citations_enabled=bool(
                policy.citations_required
                and (bool(cits) or resp_mode == "DOCUMENT_GROUNDED")
                and req_format != "json"
            ),
            response_format=req_format,
            total_latency_ms=0.0,
            has_workspace_documents=bool(input_state.get("has_user_documents", False)),
            strategy=str(input_state.get("strategy", "hybrid")),
            citations_count=len(cits),
            response_mode=resp_mode,
            response_type=prov_obj.response_type if prov_obj is not None else None,
            grounding_status=prov_obj.grounding_status if prov_obj is not None else None,
            document_warnings_present=bool(resp_mode == "INSUFFICIENT_EVIDENCE"),
            general_ai_leak_detected=bool(final_state.get("general_ai_leak_detected", False)),
            blocked_by_input_guard=not bool(final_state.get("input_safe", True)),
        )

        # Finalize root trace with token accounting + policy compliance evaluation
        completed_trace = self.observability.finalize_trace(
            trace_id=trace_record.trace_id,
            prompt_text=input_state.get("query", ""),
            output_text=final_state.get("answer", ""),
            model=trace_model,
            mode_telemetry=mode_tele,
        )
        if completed_trace and completed_trace.mode_telemetry:
            final_state["mode_telemetry"] = completed_trace.mode_telemetry
            final_state["policy_compliance"] = completed_trace.policy_compliance

        final_state["trace_id"] = trace_record.trace_id
        return final_state
