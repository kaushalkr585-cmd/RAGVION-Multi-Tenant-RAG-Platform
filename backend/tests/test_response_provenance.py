from app.intelligence.provenance import resolve_source_types
from app.generation.prompt_templates import CONVERSATIONAL_SYSTEM_PROMPT


def test_general_chat_reports_general_knowledge_and_used_conversation_context():
    assert resolve_source_types(
        conversation_mode="general_chat",
        answer="Hybrid retrieval combines search methods.",
        verified_document_citations=[],
        conversation_context_used=True,
    ) == ["general_knowledge", "conversation_context"]


def test_grounded_answer_reports_document_source():
    assert resolve_source_types(
        conversation_mode="rag",
        answer="The source describes the approach. [Source 1]",
        verified_document_citations=[object()],
        conversation_context_used=False,
    ) == ["document"]


def test_hybrid_answer_requires_a_labeled_general_knowledge_supplement():
    assert resolve_source_types(
        conversation_mode="rag",
        answer="The document says X. [Source 1]\n\nGeneral AI knowledge: Y is also true.",
        verified_document_citations=[object()],
        conversation_context_used=True,
    ) == ["document", "general_knowledge", "conversation_context"]


def test_unverified_document_and_unlabeled_general_knowledge_are_not_sources():
    assert resolve_source_types(
        conversation_mode="rag",
        answer="General AI knowledge can be useful. [Source 1]",
        verified_document_citations=[],
        conversation_context_used=False,
    ) == []


def test_empty_retrieval_general_fallback_reports_general_knowledge():
    assert resolve_source_types(
        conversation_mode="rag",
        answer="A helpful general answer.",
        verified_document_citations=[],
        conversation_context_used=False,
        execution_trace=["generation:general_chat"],
    ) == ["general_knowledge"]


def test_history_is_not_counted_unless_routing_supplies_it_to_generation():
    assert resolve_source_types(
        conversation_mode="general_chat",
        answer="A direct answer unrelated to prior turns.",
        verified_document_citations=[],
        conversation_context_used=False,
    ) == ["general_knowledge"]


def test_retrieved_chunks_without_verified_citations_are_not_document_sources():
    assert resolve_source_types(
        conversation_mode="rag",
        answer="An uncited response.",
        verified_document_citations=[],
        conversation_context_used=False,
    ) == []


def test_general_prompt_distinguishes_hybrid_retrieval_stages_and_verified_product_facts():
    prompt = CONVERSATIONAL_SYSTEM_PROMPT.lower()
    assert "sparse retrieval" in prompt and "bm25" in prompt
    assert "dense retrieval" in prompt and "embeddings" in prompt
    assert "fusion" in prompt and "reranking" in prompt
    assert "dense retrieval is not reranking" in prompt
    assert "verified in this code" in prompt
