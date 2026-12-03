from app.intelligence.provenance import resolve_source_types


def test_general_chat_reports_general_knowledge_and_used_conversation_context():
    assert resolve_source_types(
        conversation_mode="general_chat",
        answer="Hybrid retrieval combines search methods.",
        retrieved_sources=[],
        conversation_context_used=True,
    ) == ["general_knowledge", "conversation_context"]


def test_grounded_answer_reports_document_source():
    assert resolve_source_types(
        conversation_mode="rag",
        answer="The source describes the approach. [Source 1]",
        retrieved_sources=[object()],
        conversation_context_used=False,
    ) == ["document"]


def test_hybrid_answer_requires_a_labeled_general_knowledge_supplement():
    assert resolve_source_types(
        conversation_mode="rag",
        answer="The document says X. [Source 1]\n\nGeneral AI knowledge: Y is also true.",
        retrieved_sources=[object()],
        conversation_context_used=True,
    ) == ["document", "general_knowledge", "conversation_context"]


def test_unlabeled_general_knowledge_phrase_does_not_change_provenance():
    assert resolve_source_types(
        conversation_mode="rag",
        answer="General AI knowledge can be useful. [Source 1]",
        retrieved_sources=[object()],
        conversation_context_used=False,
    ) == ["document"]


def test_empty_retrieval_general_fallback_reports_general_knowledge():
    assert resolve_source_types(
        conversation_mode="rag",
        answer="A helpful general answer.",
        retrieved_sources=[],
        conversation_context_used=False,
        execution_trace=["generation:general_chat"],
    ) == ["general_knowledge"]
