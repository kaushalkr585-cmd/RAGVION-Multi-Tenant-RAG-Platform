"""Milestone 3 RAG Retrieval, Citation, Numeric Verification & Multi-Query Regression Tests.

Covers:
- BUG-03: Calibrated hybrid_rerank preserving relevant evidence across T1, T2, T4, T7, T8d + Recall@K/Precision@K/MRR/NDCG@K.
- BUG-04 / BUG-05: Bracket citation extraction ([Source 1], [1], [1, page 2], 【1, page 2】, 【N, p. M】) & hybrid classification.
- BUG-07: Unit-aware numeric verification (50MB, 25MB query echo, KB/GB/%/dates/versions/decimals & adversarial checks).
- MultiQueryRetriever: Unified score sorting, strict top_k, deduplication, and citation metadata preservation.
"""

import asyncio
import math
from typing import Dict, List
import uuid
from qdrant_client import QdrantClient

from app.api.v1.guest import PUBLIC_DEMO_TEXT
from app.chunking.factory import get_chunker
from app.embeddings.fastembed_bge import FastEmbedBGEProvider
from app.guardrails.citations import CitationExtractor
from app.guardrails.output_guard import OutputGuardrail, sanitize_non_document_citations
from app.guardrails.relevance import RelevanceGate
from app.ingestion.pipeline import IngestionPipeline
from app.intelligence.multi_retrieval import MultiQueryRetriever
from app.intelligence.provenance import resolve_response_classification, resolve_source_types
from app.reranking.cross_encoder import CrossEncoderReranker
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.sparse_bm25 import BM25Index
from app.retrieval.vector_qdrant import QdrantVectorStore
from app.schemas.chat import RetrievedChunk
from app.schemas.document import TextChunk


def _compute_metrics(retrieved_ids: List[str], relevant_ids: set[str], k: int = 4) -> Dict[str, float]:
    top = retrieved_ids[:k]
    hits = [1 if cid in relevant_ids else 0 for cid in top]
    recall = sum(hits) / len(relevant_ids) if relevant_ids else 0.0
    precision = sum(hits) / k if k else 0.0
    mrr = 0.0
    for idx, h in enumerate(hits, start=1):
        if h:
            mrr = 1.0 / idx
            break
    dcg = sum(h / math.log2(idx + 1) for idx, h in enumerate(hits, start=1))
    ideal_hits = [1] * min(len(relevant_ids), k)
    idcg = sum(h / math.log2(idx + 1) for idx, h in enumerate(ideal_hits, start=1)) or 1.0
    ndcg = dcg / idcg
    return {
        "recall_at_k": recall,
        "precision_at_k": precision,
        "mrr": mrr,
        "ndcg_at_k": ndcg,
    }


def test_bug03_hybrid_rerank_preserves_evidence_across_strategies_and_audit_cases() -> None:
    """Verify dense, bm25, hybrid, and hybrid_rerank on Ragvion guide (chunk_size=500, overlap=80) & adversarial reranker."""
    qdrant = QdrantVectorStore(client=QdrantClient(":memory:"), collection_name="test_m3_bug03")
    embedder = FastEmbedBGEProvider()
    bm25 = BM25Index()

    # Adversarial reranker reproducing live T1/T4 where raw cross-encoder scores non-model/k=60 chunks higher
    class _AdversarialCrossEncoder(CrossEncoderReranker):
        def score_candidates(self, query: str, chunks: List[RetrievedChunk]):
            scored = []
            for c in chunks:
                txt = c.text.lower()
                # Simulate cross-encoder favoring general overview/guardrail chunks over chunk with k=60 / bge-small
                if "bge-small" in txt or "k=60" in txt or "50mb" in txt:
                    raw = -0.5  # cal ~ 0.377
                else:
                    raw = 0.6  # cal ~ 0.646
                scored.append((raw, self._calibrate_score(raw), c))
            return scored

    reranker = _AdversarialCrossEncoder(lazy_load=True, force_fallback=False)
    retriever = HybridRetriever(
        vector_store=qdrant,
        embedder=embedder,
        bm25_index=bm25,
        reranker=reranker,
    )

    pipeline = IngestionPipeline()
    doc, page_texts = pipeline.process_file(
        file_bytes=PUBLIC_DEMO_TEXT.encode("utf-8"),
        filename="ragvion_overview.md",
        custom_metadata={"user_id": "eval_u", "workspace_id": "eval_ws"},
        document_id="demo-ragvion-overview",
    )
    chunks = get_chunker("recursive", chunk_size=500, chunk_overlap=80).chunk_document(doc, page_texts)
    vectors = embedder.embed_documents([c.text for c in chunks])
    qdrant.upsert_chunks(chunks, vectors)
    bm25.index_chunks(chunks)

    # Identify ground-truth chunk IDs for audit queries T1, T2, T4, T7, T8d
    model_chunks = {c.chunk_id for c in chunks if "bge-small-en-v1.5" in c.text or "k=60" in c.text}
    limit_chunks = {c.chunk_id for c in chunks if "50MB" in c.text}
    hybrid_chunks = {c.chunk_id for c in chunks if "Reciprocal Rank Fusion" in c.text or "BM25" in c.text}
    assert model_chunks and limit_chunks and hybrid_chunks

    audit_cases = [
        ("T1", "What embedding model and RRF k parameter does Ragvion use?", model_chunks),
        ("T2", "How does Ragvion combine vector similarity and candidate re-scoring?", hybrid_chunks),
        ("T4", "What embedding model and cross-encoder model does Ragvion use for retrieval?", model_chunks),
        ("T7", "Can I upload a 25MB Excel XLSX spreadsheet up to 50MB?", limit_chunks),
        ("T8d", "What embedding model is used and how does it compare to BM25?", model_chunks | hybrid_chunks),
    ]

    for strategy in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        recalls = []
        mrrs = []
        ndcgs = []
        for qid, query, rel_ids in audit_cases:
            res = retriever.search(
                query=query,
                top_k=4,
                strategy=strategy,  # type: ignore[arg-type]
                user_id="eval_u",
                workspace_id="eval_ws",
            )
            assert len(res) <= 4
            m = _compute_metrics([c.chunk_id for c in res], rel_ids, k=4)
            recalls.append(m["recall_at_k"])
            mrrs.append(m["mrr"])
            ndcgs.append(m["ndcg_at_k"])
            assert m["recall_at_k"] > 0.0, f"{strategy} missed evidence for {qid}"

            if strategy == "hybrid_rerank":
                # Verify retrieval trace fields and descending score ordering
                for i, c in enumerate(res, start=1):
                    assert c.original_rank is not None
                    assert c.rrf_score is not None
                    assert c.rerank_score is not None
                    assert c.final_rank == i
                for i in range(len(res) - 1):
                    assert res[i].score >= res[i + 1].score

        mean_recall = sum(recalls) / len(recalls)
        mean_mrr = sum(mrrs) / len(mrrs)
        mean_ndcg = sum(ndcgs) / len(ndcgs)
        assert mean_recall >= 0.8, f"Strategy {strategy} recall too low: {mean_recall}"
        if strategy != "hybrid_rerank":
            assert mean_mrr >= 0.7, f"Strategy {strategy} MRR too low: {mean_mrr}"
            assert mean_ndcg >= 0.7, f"Strategy {strategy} NDCG too low: {mean_ndcg}"
        else:
            # Even under an adversarial cross-encoder that actively penalizes relevant chunks,
            # calibrated RRF consensus blending retains them in top_k=4!
            assert mean_mrr >= 0.5, f"Adversarial hybrid_rerank MRR too low: {mean_mrr}"
            assert mean_ndcg >= 0.5, f"Adversarial hybrid_rerank NDCG too low: {mean_ndcg}"

    # Also verify non-adversarial fallback reranker achieves high Recall/MRR/NDCG
    normal_retriever = HybridRetriever(
        vector_store=qdrant,
        embedder=embedder,
        bm25_index=bm25,
        reranker=CrossEncoderReranker(lazy_load=True, force_fallback=True),
    )
    normal_recalls, normal_mrrs, normal_ndcgs = [], [], []
    for _, query, rel_ids in audit_cases:
        res = normal_retriever.search(
            query=query, top_k=4, strategy="hybrid_rerank", user_id="eval_u", workspace_id="eval_ws"
        )
        m = _compute_metrics([c.chunk_id for c in res], rel_ids, k=4)
        normal_recalls.append(m["recall_at_k"])
        normal_mrrs.append(m["mrr"])
        normal_ndcgs.append(m["ndcg_at_k"])
    assert (sum(normal_recalls) / len(normal_recalls)) >= 0.85
    assert (sum(normal_mrrs) / len(normal_mrrs)) >= 0.75
    assert (sum(normal_ndcgs) / len(normal_ndcgs)) >= 0.75


def test_bug04_bug05_citation_parsing_all_formats_and_hybrid_classification() -> None:
    """Supports [Source 1], [1], [1, page 2], 【1, page 2】, 【N, p. M】 and classifies hybrid answers cleanly."""
    chunks = [
        RetrievedChunk(
            chunk_id=f"c{i}",
            document_id="doc1",
            text=f"Ragvion uses BAAI/bge-small-en-v1.5 embeddings and RRF k=60 (chunk {i}).",
            score=0.85,
            dense_score=0.82,
            filename="ragvion_overview.md",
            page_number=i,
            chunk_index=i - 1,
            retrieval_method="cross_encoder",
        )
        for i in range(1, 6)
    ]

    for marker in [
        "Ragvion uses BAAI/bge-small-en-v1.5 [Source 1].",
        "Ragvion uses BAAI/bge-small-en-v1.5 [1].",
        "Ragvion uses BAAI/bge-small-en-v1.5 [1, page 2].",
        "Ragvion uses BAAI/bge-small-en-v1.5 【1, page 2】.",
        "Ragvion uses BAAI/bge-small-en-v1.5 【5, p. 5】.",
        "Ragvion uses BAAI/bge-small-en-v1.5 【5, page 1】.",
    ]:
        cits, valid, invalid, _ = CitationExtractor.extract_citations_detailed(marker, chunks)
        assert len(cits) == 1, f"Failed parsing citation in: {marker}"
        assert len(valid) == 1
        assert invalid == []
        # Preserves authoritative metadata page_number from chunk
        assert cits[0].page_number == cits[0].citation_index

    # Out-of-range citation produces 0 clickable CitationItems and records invalid index
    bad_cits, bad_valid, bad_invalid, _ = CitationExtractor.extract_citations_detailed(
        "Hallucinated source 【9, p. 2】.", chunks
    )
    assert bad_cits == []
    assert bad_valid == []
    assert bad_invalid == [9]

    # T8d hybrid_knowledge classification with 【5, page 1】 resolves to hybrid_grounded (never insufficient_evidence)
    hybrid_answer = (
        "Ragvion uses BAAI/bge-small-en-v1.5 embeddings 【5, page 1】.\n\n"
        "General AI knowledge:\n"
        "| Method | Mechanism |\n|---|---|\n| Dense | Semantic vectors |\n| BM25 | Exact lexical terms |"
    )
    cits_h, _, _, _ = CitationExtractor.extract_citations_detailed(hybrid_answer, chunks)
    src_types = resolve_source_types(
        conversation_mode="rag",
        answer=hybrid_answer,
        verified_document_citations=cits_h,
        conversation_context_used=False,
        execution_trace=["generation:hybrid_synthesis"],
    )
    resp_type, ground_status, resp_mode = resolve_response_classification(
        knowledge_mode="hybrid_knowledge",
        conversation_mode="rag",
        unsupported_question=False,
        source_types=src_types,
        verified_document_citations=cits_h,
        answer=hybrid_answer,
        evidence_available=True,
        execution_trace=["generation:hybrid_synthesis"],
    )
    assert len(cits_h) == 1
    assert resp_type == "hybrid_grounded"
    assert ground_status == "hybrid"
    assert resp_mode == "HYBRID"

    # Non-document sanitization strips 【5, page 1】 cleanly while preserving code
    cleaned = sanitize_non_document_citations("See 【5, page 1】 and `arr[1]`.")
    assert "【5" not in cleaned
    assert "`arr[1]`" in cleaned


def test_bug07_unit_aware_numeric_verification_and_adversarial_cases() -> None:
    """50MB/25MB false-premise passes cleanly while unverified numbers & unit mismatches fail."""
    guard = OutputGuardrail()
    chunk = RetrievedChunk(
        chunk_id="c-limit",
        document_id="doc-limit",
        text=(
            "Ragvion supports PDF, DOCX, CSV, XLSX, Markdown, and TXT files up to 50MB. "
            "Release v2.1.0 (2026-12-17) targets 99.9% uptime and 1,000 concurrent users with 512KB min chunks."
        ),
        score=0.9,
        dense_score=0.88,
        filename="ragvion_overview.md",
        page_number=1,
        chunk_index=0,
        retrieval_method="dense",
    )

    # 1. Valid T7 false-premise refutation with "50 MB" vs "50MB" and query-echoed "25 MB"
    res_ok, cits_ok = guard.validate(
        answer="Yes—you can upload a 25 MB Excel XLSX spreadsheet because Ragvion supports files up to 50 MB【1】.",
        chunks=[chunk],
        query="Since Ragvion only accepts PDF files under 10MB, can I upload a 25MB Excel XLSX spreadsheet?",
    )
    assert res_ok.unverified_numbers == []
    assert res_ok.is_grounded is True
    assert res_ok.hallucination_risk == "low"
    assert len(cits_ok) == 1

    # 2. Units, decimals, versions, dates, comma-grouped integers all match
    res_units, _ = guard.validate(
        answer="In v2.1.0 on 2026-12-17, uptime is 99.9% for 1000 users with 512 KB blocks [1].",
        chunks=[chunk],
        query="What are the SLA specs?",
    )
    assert res_units.unverified_numbers == []
    assert res_units.is_grounded is True

    # 3. Adversarial: unsupported number invented by model (75MB) is caught
    res_invented, _ = guard.validate(
        answer="Ragvion supports uploads up to 75MB [1].",
        chunks=[chunk],
        query="What is the max upload size?",
    )
    assert any("75" in n for n in res_invented.unverified_numbers)

    # 4. Adversarial: unit mismatch (50GB instead of 50MB) is caught
    res_unit_mismatch, _ = guard.validate(
        answer="Ragvion supports uploads up to 50GB [1].",
        chunks=[chunk],
        query="What is the max upload size?",
    )
    assert any("50" in n for n in res_unit_mismatch.unverified_numbers)

    # 5. Adversarial: affirming false limit from query ("maximum is 10MB") without context support is caught
    res_false_spec, _ = guard.validate(
        answer="The maximum file size limit is 10MB [1].",
        chunks=[chunk],
        query="Since Ragvion has a 10MB limit, can I upload a file?",
    )
    assert any("10" in n for n in res_false_spec.unverified_numbers)


def test_multi_query_retriever_sorts_by_calibrated_score_and_respects_top_k() -> None:
    """MultiQueryRetriever returns deduplicated, unified-scale sorted results capped at top_k."""
    qdrant = QdrantVectorStore(client=QdrantClient(":memory:"), collection_name="test_m3_mqr")
    embedder = FastEmbedBGEProvider()
    bm25 = BM25Index()
    reranker = CrossEncoderReranker(lazy_load=True, force_fallback=True)
    retriever = HybridRetriever(
        vector_store=qdrant, embedder=embedder, bm25_index=bm25, reranker=reranker
    )

    chunks = [
        TextChunk(
            chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"mq-{i}")),
            document_id=f"doc-{i % 2}",
            text=f"Topic {i}: Ragvion hybrid retrieval uses BAAI/bge-small-en-v1.5, BM25 Okapi, and RRF k=60 for stage {i}.",
            chunk_index=i,
            page_number=i + 1,
            char_count=90,
            metadata={"user_id": "u1", "workspace_id": "w1", "filename": f"doc_{i % 2}.md"},
        )
        for i in range(8)
    ]
    vectors = embedder.embed_documents([c.text for c in chunks])
    qdrant.upsert_chunks(chunks, vectors)
    bm25.index_chunks(chunks)

    mqr = MultiQueryRetriever(retriever)
    for strat in ("hybrid", "hybrid_rerank"):
        results = asyncio.run(
            mqr.execute_multi_search(
                queries=[
                    "What embedding model does Ragvion use?",
                    "How does BM25 Okapi combine with RRF k=60?",
                    "Explain hybrid retrieval stages",
                ],
                top_k=4,
                strategy=strat,  # type: ignore[arg-type]
                user_id="u1",
                workspace_id="w1",
                original_query="What embedding model and BM25 RRF does Ragvion use?",
            )
        )
        assert 1 <= len(results) <= 4
        # Strictly deduplicated
        assert len({r.chunk_id for r in results}) == len(results)
        # Strictly sorted descending by unified calibrated score
        for i in range(len(results) - 1):
            assert results[i].score >= results[i + 1].score
        # Uniform retrieval_method (never mixing cross_encoder and rrf)
        methods = {r.retrieval_method for r in results}
        assert len(methods) == 1
        # Citation metadata preserved
        assert all(r.filename and r.page_number is not None for r in results)
