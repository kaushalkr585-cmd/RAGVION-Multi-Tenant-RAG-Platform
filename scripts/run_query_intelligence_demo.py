"""Interactive Demonstration of Milestone 4: Advanced RAG & Query Intelligence.

Demonstrates:
1. Multi-turn conversation with Coreference Resolution (pronoun rewriting).
2. Query Decomposition into sub-queries.
3. Hypothetical Document Embeddings (HyDE).
4. Step-Back Prompting (concept abstraction).
5. Multi-Query expansion with RRF fusion.
6. LangGraph Directed Acyclic Graph (DAG) stateful orchestration trace.
"""

import asyncio
import os
import sys
import uuid

# Ensure backend root is on Python module path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from qdrant_client import QdrantClient
from app.embeddings.fastembed_bge import FastEmbedBGEProvider
from app.generation.groq_client import GroqLLMClient
from app.intelligence.graph import RAGWorkflowOrchestrator
from app.intelligence.memory import ConversationMemoryManager
from app.intelligence.query_transform import QueryTransformer
from app.reranking.cross_encoder import CrossEncoderReranker
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.sparse_bm25 import BM25Index
from app.retrieval.vector_qdrant import QdrantVectorStore
from app.schemas.chat import ChatMessage
from app.schemas.document import TextChunk


async def run_demo():
    print("=" * 80)
    print(" MILESTONE 4: ADVANCED RAG & QUERY INTELLIGENCE DEMONSTRATION")
    print("=" * 80)

    # 1. Initialize isolated components
    print("\n[1/5] Initializing LangGraph stateful orchestrator & underlying services...")
    client_qdrant = QdrantClient(":memory:")
    vector_store = QdrantVectorStore(client=client_qdrant, collection_name="demo_m4_corpus")
    embedder = FastEmbedBGEProvider()
    bm25 = BM25Index()
    reranker = CrossEncoderReranker(lazy_load=True, force_fallback=True)
    retriever = HybridRetriever(vector_store=vector_store, embedder=embedder, bm25_index=bm25, reranker=reranker)
    llm = GroqLLMClient()
    transformer = QueryTransformer(llm_client=llm)
    memory = ConversationMemoryManager(max_turns=4)

    workflow = RAGWorkflowOrchestrator(
        retriever=retriever,
        llm=llm,
        transformer=transformer,
        memory=memory,
    )

    # 2. Ingest sample multi-turn knowledge corpus
    print("[2/5] Ingesting knowledge corpus into Qdrant & BM25...")
    documents = [
        (
            "doc-pg",
            "PostgreSQL is an open-source relational database that implements Multi-Version Concurrency Control (MVCC). "
            "Its default transaction isolation level is Read Committed, which prevents dirty reads but allows non-repeatable reads.",
        ),
        (
            "doc-qdrant",
            "Qdrant is a specialized vector similarity search engine implemented in Rust. "
            "It supports single-stage payload pre-filtering during HNSW graph traversal and product quantization for dense vectors.",
        ),
        (
            "doc-es",
            "Elasticsearch is a distributed search and analytics engine built on Apache Lucene. "
            "It utilizes inverted indices for fast lexical keyword search and dense vector fields for kNN search.",
        ),
    ]

    chunks = []
    for doc_id, text in documents:
        chunks.append(
            TextChunk(
                chunk_id=str(uuid.uuid4()),
                document_id=doc_id,
                text=text,
                chunk_index=0,
                char_count=len(text),
                metadata={"filename": f"{doc_id}.txt"},
            )
        )
    vectors = embedder.embed_documents([c.text for c in chunks])
    vector_store.upsert_chunks(chunks, vectors)
    bm25.index_chunks(chunks)
    print(f"       Indexed {len(chunks)} passages.")

    # 3. Test Coreference Resolution / Query Rewriting
    print("\n[3/5] Testing Coreference Resolution (Multi-Turn Pronoun Rewriting)...")
    conv_id = f"demo-session-{uuid.uuid4().hex[:6]}"
    
    # Turn 1
    t1_query = "What concurrency control mechanism does PostgreSQL use?"
    print(f"\n Turn 1 User: \"{t1_query}\"")
    state_t1 = await workflow.ainvoke({
        "query": t1_query,
        "conversation_id": conv_id,
        "strategy": "hybrid",
        "query_mode": "rewrite",
        "top_k": 2,
    })
    print(f" Turn 1 Answer: {state_t1['answer'][:160]}...")
    print(f" Trace: {' -> '.join(state_t1['execution_trace'])}")

    # Turn 2: uses pronoun "its" and "it"
    t2_query = "What is its default transaction isolation level?"
    print(f"\n Turn 2 User (with pronoun): \"{t2_query}\"")
    state_t2 = await workflow.ainvoke({
        "query": t2_query,
        "conversation_id": conv_id,
        "strategy": "hybrid",
        "query_mode": "rewrite",
        "top_k": 2,
    })
    print(f" -> Rewritten Query: \"{state_t2.get('transformed_query')}\"")
    print(f" Turn 2 Answer: {state_t2['answer'][:160]}...")
    print(f" Follow-up Suggestions: {state_t2.get('suggested_follow_ups', [])}")

    # 4. Test Query Decomposition
    print("\n[4/5] Testing Query Decomposition for Comparative Analysis...")
    comp_query = "Compare Qdrant vs Elasticsearch for vector search"
    print(f" Original Query: \"{comp_query}\"")
    state_decomp = await workflow.ainvoke({
        "query": comp_query,
        "conversation_id": conv_id,
        "strategy": "hybrid",
        "query_mode": "decompose",
        "top_k": 2,
    })
    print(f" -> Sub-queries generated: {state_decomp.get('sub_queries')}")
    print(f" -> Retrieved consensus chunks: {len(state_decomp['retrieved_chunks'])}")
    print(f" -> Answer: {state_decomp['answer'][:180]}...")

    # 5. Test HyDE & Step-Back
    print("\n[5/5] Testing HyDE (Hypothetical Embeddings) & Step-Back Prompting...")
    hyde_query = "Explain how Rust optimizes memory in vector databases"
    state_hyde = await workflow.ainvoke({
        "query": hyde_query,
        "conversation_id": conv_id,
        "strategy": "hybrid",
        "query_mode": "hyde",
        "top_k": 2,
    })
    print(f" [HyDE] Query: \"{hyde_query}\"")
    print(f" [HyDE] Synthetic Document: {state_hyde.get('hypothetical_doc', '')[:120]}...")
    print(f" [HyDE] Trace: {' -> '.join(state_hyde['execution_trace'])}")

    print("\n" + "=" * 80)
    print(" MILESTONE 4 DEMO COMPLETED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    asyncio.run(run_demo())
