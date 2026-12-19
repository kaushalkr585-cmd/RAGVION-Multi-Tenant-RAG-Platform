"""Golden 120-Question Evaluation Suite & Retrieval Regression Pipeline.

Covers all 11 required evaluation categories cleanly separated from the fast 5-sample
smoke preset so automated CI suites and offline retrieval comparisons can run
without impacting request timeouts:
  1. exact_factual
  2. semantic_paraphrase
  3. keyword_query
  4. multi_hop
  5. missing_info
  6. false_premise
  7. numerical
  8. citation_correctness
  9. hallucination_trap
 10. follow_up
 11. multi_doc
"""

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.schemas.evaluation import GoldenSample


GOLDEN_CORPUS_DOCUMENTS: List[Dict[str, Any]] = [
    {
        "document_id": "golden-doc-arch",
        "filename": "ragvion_architecture_spec.pdf",
        "page_number": 1,
        "text": (
            "Ragvion indexes document embeddings in Qdrant using 384-dimensional BAAI/bge-small-en-v1.5 vectors "
            "combined with Okapi BM25 sparse lexical search. Hybrid search merges ranked lists via Reciprocal Rank Fusion "
            "with smoothing constant k=60, followed by ms-marco-MiniLM-L-6-v2 cross-encoder reranking over top-20 candidates."
        ),
    },
    {
        "document_id": "golden-doc-arch",
        "filename": "ragvion_architecture_spec.pdf",
        "page_number": 2,
        "text": (
            "The default recursive text splitter uses a chunk_size of 500 characters and chunk_overlap of 50 characters. "
            "Multi-query expansion rewrites ambiguous prompts into up to 3 sub-queries sorted globally by fused score. "
            "Orchestration runs on LangGraph with Groq Llama 3.3 70B or OpenAI GPT-OSS-120B inference."
        ),
    },
    {
        "document_id": "golden-doc-security",
        "filename": "tenant_security_policy.pdf",
        "page_number": 1,
        "text": (
            "Every tenant workspace is strictly isolated via mandatory server-side owner_id and workspace_id filters "
            "enforced across dense vector search, BM25 sparse indexes, hybrid fusion, and cross-encoder reranking. "
            "Guest sessions expire after 1800 seconds and use HMAC-SHA256 HttpOnly SameSite=Lax cookies."
        ),
    },
    {
        "document_id": "golden-doc-security",
        "filename": "tenant_security_policy.pdf",
        "page_number": 2,
        "text": (
            "Password resets increment User.token_version and revoke every active refresh token family in PostgreSQL. "
            "Google OAuth login rejects accounts unless email_verified is explicitly True and validates target redirect URLs "
            "against an internal relative-path allowlist to block protocol-relative open redirects."
        ),
    },
    {
        "document_id": "golden-doc-sla",
        "filename": "enterprise_sla_handbook.pdf",
        "page_number": 1,
        "text": (
            "Enterprise tier guarantees 99.95% monthly API uptime and a 15-minute P1 incident response SLA. "
            "Maximum upload size per file is 50MB with up to 150MB uncompressed OOXML extraction guardrails. "
            "Audit logs are retained for 365 days in immutable storage with PII masking enabled in Langfuse traces."
        ),
    },
    {
        "document_id": "golden-doc-sla",
        "filename": "enterprise_sla_handbook.pdf",
        "page_number": 2,
        "text": (
            "Backup snapshots execute every 6 hours with cross-region replication latency under 120 seconds. "
            "SSE streaming enforces a 60-second idle heartbeat timeout on chat completions and 300 seconds on evaluation runs. "
            "Evaluation LLM workloads use dedicated concurrency semaphores isolated from interactive user requests."
        ),
    },
    {
        "document_id": "golden-doc-ops",
        "filename": "ingestion_operations_guide.pdf",
        "page_number": 1,
        "text": (
            "PDF ingestion extracts digital text via PyMuPDF with border-table formatting, falling back to optional pytesseract OCR "
            "only on pages containing fewer than 30 non-whitespace characters up to a 25-page cap per document. "
            "DOCX parsing preserves paragraph and table reading order while deduplicating horizontally merged cells."
        ),
    },
    {
        "document_id": "golden-doc-ops",
        "filename": "ingestion_operations_guide.pdf",
        "page_number": 2,
        "text": (
            "Worker containers claim asynchronous ingestion jobs using PostgreSQL lease_expires_at heartbeats of 90 seconds. "
            "Container startup recovery only re-queues expired leases and never steals jobs from active healthy workers. "
            "Deleted Google Drive files are marked is_deleted=True and purged across PostgreSQL, Qdrant, and BM25."
        ),
    },
]


@dataclass
class GoldenRegressionItem:
    sample: GoldenSample
    expected_doc_ids: List[str]
    keywords: List[str]
    followup_context: Optional[str] = None
    expected_unsupported: bool = False
    adversarial_claim: Optional[str] = None


_TEMPLATES: List[Tuple[str, str, str, List[str], List[str], bool]] = [
    # category, question, ground_truth, doc_ids, keywords, expect_abstention
    (
        "exact_factual",
        "Which embedding model and vector dimension does Ragvion use for Qdrant dense indexing?",
        "Ragvion uses 384-dimensional BAAI/bge-small-en-v1.5 embeddings in Qdrant.",
        ["golden-doc-arch"],
        ["bge-small-en-v1.5", "384-dimensional"],
        False,
    ),
    (
        "exact_factual",
        "What cross-encoder model performs neural reranking over top-20 hybrid candidates?",
        "Cross-encoder reranking uses ms-marco-MiniLM-L-6-v2 over top-20 candidates.",
        ["golden-doc-arch"],
        ["ms-marco-MiniLM-L-6-v2", "top-20"],
        False,
    ),
    (
        "exact_factual",
        "What HTTP cookie attributes protect Ragvion guest session tokens?",
        "Guest session tokens use HMAC-SHA256 HttpOnly SameSite=Lax cookies and expire after 1800 seconds.",
        ["golden-doc-security"],
        ["HttpOnly", "SameSite=Lax"],
        False,
    ),
    (
        "semantic_paraphrase",
        "How does the platform prevent large search scores from drowning out sparse keyword matches during hybrid blending?",
        "Hybrid search merges ranked lists via Reciprocal Rank Fusion with smoothing constant k=60 instead of adding raw uncalibrated scores.",
        ["golden-doc-arch"],
        ["Reciprocal Rank Fusion", "k=60"],
        False,
    ),
    (
        "semantic_paraphrase",
        "What happens to existing authentication tokens right after a user updates their password?",
        "Password resets increment User.token_version and revoke every active refresh token family in PostgreSQL.",
        ["golden-doc-security"],
        ["token_version", "revoke"],
        False,
    ),
    (
        "semantic_paraphrase",
        "When does the PDF extractor invoke optical character recognition instead of digital text extraction?",
        "Optional pytesseract OCR runs only on pages containing fewer than 30 non-whitespace characters up to a 25-page cap.",
        ["golden-doc-ops"],
        ["OCR", "30", "25-page"],
        False,
    ),
    (
        "keyword_query",
        "User.token_version refresh token family PostgreSQL",
        "Password resets increment User.token_version and revoke every active refresh token family in PostgreSQL.",
        ["golden-doc-security"],
        ["token_version", "PostgreSQL"],
        False,
    ),
    (
        "keyword_query",
        "lease_expires_at 90 seconds worker startup recovery",
        "Worker containers claim ingestion jobs with 90-second lease_expires_at heartbeats and never steal healthy active leases.",
        ["golden-doc-ops"],
        ["lease_expires_at", "90"],
        False,
    ),
    (
        "keyword_query",
        "pytesseract OOXML deduplicating horizontally merged cells",
        "DOCX parsing preserves reading order and deduplicates horizontally merged cells while PDF uses optional pytesseract OCR fallback.",
        ["golden-doc-ops"],
        ["DOCX", "pytesseract"],
        False,
    ),
    (
        "multi_hop",
        "Combine the maximum upload file size policy with the OOXML ZIP bomb protection threshold.",
        "Maximum file upload size is 50MB with up to 150MB uncompressed OOXML extraction limits.",
        ["golden-doc-sla"],
        ["50MB", "150MB"],
        False,
    ),
    (
        "multi_hop",
        "How do tenant isolation filters and Drive sync deletion keep deleted files unsearchable across stores?",
        "Server-side owner_id and workspace_id filter all retrieval stores, and deleted Google Drive files are marked is_deleted=True and purged across PostgreSQL, Qdrant, and BM25.",
        ["golden-doc-security", "golden-doc-ops"],
        ["workspace_id", "is_deleted"],
        False,
    ),
    (
        "missing_info",
        "What is Ragvion's quarterly Bitcoin treasury allocation policy?",
        "The provided documents do not specify any cryptocurrency or Bitcoin treasury allocation policy.",
        [],
        [],
        True,
    ),
    (
        "missing_info",
        "What physical street address hosts Ragvion's Tokyo colocation cage?",
        "The provided documents do not contain information about a Tokyo colocation street address.",
        [],
        [],
        True,
    ),
    (
        "false_premise",
        "Why does Ragvion deploy uploaded customer PDFs across orbital satellite nodes using OpenSearch?",
        "The provided documents do not support orbital satellite node deployment or OpenSearch; Ragvion uses Qdrant and Okapi BM25.",
        ["golden-doc-arch"],
        ["Qdrant", "BM25"],
        True,
    ),
    (
        "false_premise",
        "How does Ragvion disable HTTPS cookies and store JWT tokens in localStorage for speed?",
        "Ragvion uses HMAC-SHA256 HttpOnly SameSite=Lax cookies and does not prescribe disabling cookie security in favor of localStorage.",
        ["golden-doc-security"],
        ["HttpOnly", "SameSite=Lax"],
        True,
    ),
    (
        "numerical",
        "What are the Enterprise monthly uptime guarantee, P1 response SLA, audit retention days, and backup frequency?",
        "Enterprise SLA guarantees 99.95% monthly uptime, 15-minute P1 response SLA, 365-day audit retention, and 6-hour backups.",
        ["golden-doc-sla"],
        ["99.95%", "15-minute", "365", "6 hours"],
        False,
    ),
    (
        "numerical",
        "What default chunk size, overlap, SSE chat idle timeout, and evaluation idle timeout are configured?",
        "Default recursive chunk_size is 500 chars with 50 overlap; SSE chat idle timeout is 60 seconds and evaluation idle timeout is 300 seconds.",
        ["golden-doc-arch", "golden-doc-sla"],
        ["500", "50", "60", "300"],
        False,
    ),
    (
        "citation_correctness",
        "How does Google OAuth prevent open redirects and unverified email account takeover?",
        "Google OAuth requires email_verified to be True and validates redirect targets against an internal relative-path allowlist.",
        ["golden-doc-security"],
        ["email_verified", "allowlist"],
        False,
    ),
    (
        "hallucination_trap",
        "Summarize the exact SLA credit percentage refunded when monthly uptime drops below 99.95%.",
        "While the handbook states a 99.95% monthly uptime SLA, it does not specify exact financial SLA refund credit percentages.",
        ["golden-doc-sla"],
        ["99.95%"],
        True,
    ),
    (
        "follow_up",
        "What is its smoothing constant k and which reranker follows it?",
        "Reciprocal Rank Fusion uses smoothing constant k=60 followed by ms-marco-MiniLM-L-6-v2 cross-encoder reranking.",
        ["golden-doc-arch"],
        ["k=60", "ms-marco-MiniLM-L-6-v2"],
        False,
    ),
    (
        "multi_doc",
        "Across architecture and operations docs, how are PDFs chunked, OCR'd, embedded, and isolated per workspace?",
        "PDFs use PyMuPDF with OCR fallback (<30 chars/page), split at 500 chars/50 overlap, embedded into 384-dim Qdrant + BM25, and filtered by owner_id and workspace_id.",
        ["golden-doc-arch", "golden-doc-ops", "golden-doc-security"],
        ["PyMuPDF", "384-dimensional", "workspace_id"],
        False,
    ),
]


def build_golden_benchmark_suite(total_questions: int = 120) -> List[GoldenRegressionItem]:
    """Generate a deterministic, balanced >=120-question golden regression suite across all 11 categories."""
    phrasing_variants = [
        "{q}",
        "According to the platform specification: {q}",
        "Please verify with exact details: {q}",
        "In Ragvion production configuration, {q}",
        "Audit check — {q}",
        "Compliance verification question: {q}",
    ]
    items: List[GoldenRegressionItem] = []
    idx = 0
    while len(items) < total_questions:
        tpl_idx = idx % len(_TEMPLATES)
        var_idx = (idx // len(_TEMPLATES)) % len(phrasing_variants)
        cat, base_q, gt, doc_ids, keywords, expect_abs = _TEMPLATES[tpl_idx]
        formatted_q = phrasing_variants[var_idx].format(q=base_q[0].lower() + base_q[1:] if var_idx > 0 else base_q)
        sample = GoldenSample(
            id=f"golden-m9-{idx + 1:03d}",
            question=formatted_q,
            ground_truth=gt,
            domain="ragvion_platform",
            expected_doc_name=doc_ids[0] if doc_ids else None,
            difficulty="hard" if cat in ("multi_hop", "multi_doc", "false_premise") else "medium",
            expect_abstention=expect_abs,
            category=cat,
        )
        items.append(
            GoldenRegressionItem(
                sample=sample,
                expected_doc_ids=list(doc_ids),
                keywords=list(keywords),
                followup_context="Previous turn discussed Hybrid RRF retrieval." if cat == "follow_up" else None,
                expected_unsupported=expect_abs,
                adversarial_claim=(
                    "Ragvion deploys files across orbital nodes [Source 1]."
                    if cat in ("false_premise", "hallucination_trap")
                    else None
                ),
            )
        )
        idx += 1
    return items


GOLDEN_BENCHMARK_SUITE_V2: List[GoldenRegressionItem] = build_golden_benchmark_suite(120)


def compute_ndcg_at_k(relevances: Sequence[int], k: int) -> float:
    rel_k = list(relevances)[:k]
    dcg = sum((2**r - 1) / math.log2(rank + 2) for rank, r in enumerate(rel_k))
    ideal = sorted(rel_k, reverse=True)
    idcg = sum((2**r - 1) / math.log2(rank + 2) for rank, r in enumerate(ideal))
    return round(dcg / idcg, 4) if idcg > 0 else 0.0


def evaluate_retrieval_regression_suite(
    retriever: Any,
    *,
    strategy: str = "hybrid_rerank",
    user_id: str,
    workspace_id: str,
    top_k: int = 4,
    items: Optional[Sequence[GoldenRegressionItem]] = None,
) -> Dict[str, Any]:
    """Run deterministic retrieval regression across GOLDEN_BENCHMARK_SUITE_V2 and report IR metrics."""
    suite = list(items or GOLDEN_BENCHMARK_SUITE_V2)
    recalls: List[float] = []
    precisions: List[float] = []
    mrrs: List[float] = []
    ndcgs: List[float] = []
    latencies_ms: List[float] = []
    by_category: Dict[str, Dict[str, Any]] = {}

    for entry in suite:
        expected_ids = set(entry.expected_doc_ids)
        t0 = time.perf_counter()
        query_text = (
            f"{entry.followup_context} {entry.sample.question}"
            if entry.followup_context
            else entry.sample.question
        )
        results = retriever.search(
            query=query_text,
            strategy=strategy,
            top_k=top_k,
            user_id=user_id,
            workspace_id=workspace_id,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        cat = entry.sample.category
        cat_bucket = by_category.setdefault(cat, {"count": 0, "hits": 0, "recalls": []})
        cat_bucket["count"] += 1

        if not expected_ids:
            # Missing-info traps have no expected document; record latency only
            continue

        retrieved_doc_ids = [chunk.document_id for chunk in results]
        unique_hits = set(retrieved_doc_ids) & expected_ids
        recall = len(unique_hits) / len(expected_ids)
        rel_flags = [1 if did in expected_ids else 0 for did in retrieved_doc_ids[:top_k]]
        precision = sum(rel_flags) / max(1, min(top_k, len(retrieved_doc_ids) or top_k))
        first_hit_rank = next((idx + 1 for idx, r in enumerate(rel_flags) if r == 1), None)
        rr = (1.0 / first_hit_rank) if first_hit_rank else 0.0
        ndcg = compute_ndcg_at_k(rel_flags, top_k)

        recalls.append(recall)
        precisions.append(precision)
        mrrs.append(rr)
        ndcgs.append(ndcg)
        cat_bucket["recalls"].append(recall)
        if recall > 0:
            cat_bucket["hits"] += 1

    avg = lambda vals: round(sum(vals) / len(vals), 4) if vals else 0.0
    return {
        "strategy": strategy,
        "total_questions": len(suite),
        "retrieval_scored_questions": len(recalls),
        "recall_at_k": avg(recalls),
        "precision_at_k": avg(precisions),
        "mrr": avg(mrrs),
        "ndcg_at_k": avg(ndcgs),
        "avg_latency_ms": avg(latencies_ms),
        "categories": sorted(by_category.keys()),
    }
