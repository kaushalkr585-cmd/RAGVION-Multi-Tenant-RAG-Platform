"""Qdrant Vector Database Integration.

Manages collection lifecycle, keyword payload indexing, batch vector upserts,
and Approximate Nearest Neighbor (ANN) cosine similarity search with connection pooling,
transport fallback (gRPC / HTTPS REST), bounded retries, and comprehensive error sanitization.
"""

from datetime import datetime, timezone
import random
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, TypeVar

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    HasIdCondition,
    MatchAny,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from app.core.config import Settings, get_settings
from app.core.errors import VectorStoreError
from app.core.logging import get_logger
from app.schemas.chat import RetrievedChunk
from app.schemas.document import TextChunk

logger = get_logger(__name__)

T = TypeVar("T")

REQUIRED_KEYWORD_INDEX_FIELDS = (
    "document_id",
    "user_id",
    "workspace_id",
    "source_type",
)

# Global client cache for connection reuse across requests
_SHARED_CLIENT: Optional[QdrantClient] = None
_CLIENT_LOCK = threading.Lock()


def _sanitize_message(msg: str) -> str:
    """Redact sensitive API keys, JWT tokens, and credentials from log and error messages."""
    if not msg:
        return ""
    # Redact JWT tokens (eyJ...)
    msg = re.sub(
        r"eyJ[a-zA-Z0-9_\-]{8,}\.[a-zA-Z0-9_\-]{8,}\.[a-zA-Z0-9_\-]{8,}",
        "[REDACTED_JWT]",
        msg,
    )
    # Redact explicit API key query parameters or headers
    msg = re.sub(
        r"(api[-_]?key|authorization|bearer)[\s:=]+['\"]?([a-zA-Z0-9_\-\.]{8,})['\"]?",
        r"\1=[REDACTED]",
        msg,
        flags=re.IGNORECASE,
    )
    return msg


def _is_retryable_network_error(exc: Exception) -> bool:
    """Determine whether an exception represents a transient network, TLS, or timeout issue."""
    text = str(exc).lower()
    retryable_keywords = (
        "handshake",
        "timed out",
        "timeout",
        "connection refused",
        "connection reset",
        "broken pipe",
        "temporary failure",
        "network is unreachable",
        "eof occurred in violation of protocol",
        "sslerror",
        "remoteprotocolerror",
        "pooltimeout",
        "connecttimeout",
        "readtimeout",
        "unavailable",
        "deadline_exceeded",
        "internal error",
    )
    if any(k in text for k in retryable_keywords):
        return True

    type_name = type(exc).__name__.lower()
    if any(k in type_name for k in ("timeout", "connecterror", "ssl", "networkerror")):
        return True

    cause = getattr(exc, "__cause__", None) or getattr(exc, "__context__", None)
    if cause and _is_retryable_network_error(cause):
        return True

    return False


def get_shared_qdrant_client(settings: Settings) -> QdrantClient:
    """Provide a thread-safe singleton QdrantClient with connection pooling and transport fallback."""
    global _SHARED_CLIENT

    if settings.QDRANT_URL == ":memory:":
        return QdrantClient(":memory:")

    with _CLIENT_LOCK:
        if _SHARED_CLIENT is not None:
            return _SHARED_CLIENT

        import httpx

        timeout_sec = int(settings.QDRANT_TIMEOUT_SECONDS)
        limits = httpx.Limits(
            max_keepalive_connections=20,
            max_connections=50,
            keepalive_expiry=60.0,
        )
        grpc_options = {
            "grpc.keepalive_time_ms": 30000,
            "grpc.keepalive_timeout_ms": 10000,
            "grpc.http2.max_pings_without_data": 0,
        }

        # Step 1: Attempt preferred transport (gRPC if configured)
        client: Optional[QdrantClient] = None
        if settings.QDRANT_PREFER_GRPC and settings.QDRANT_URL.startswith("http"):
            try:
                candidate = QdrantClient(
                    url=settings.QDRANT_URL,
                    api_key=settings.QDRANT_API_KEY or None,
                    timeout=timeout_sec,
                    prefer_grpc=True,
                    limits=limits,
                    grpc_options=grpc_options,
                )
                # Verify channel with a lightweight probe
                candidate.get_collections()
                client = candidate
                logger.info(
                    f"Connected to Qdrant Cloud via persistent gRPC channel (timeout={timeout_sec}s)."
                )
            except Exception as grpc_exc:
                logger.warning(
                    f"Qdrant gRPC handshake probe failed ({_sanitize_message(str(grpc_exc))}); "
                    "falling back to HTTPS REST with connection pooling."
                )
                client = None

        # Step 2: Fallback to HTTPS REST client with connection pooling
        if client is None:
            client = QdrantClient(
                url=settings.QDRANT_URL,
                api_key=settings.QDRANT_API_KEY or None,
                timeout=timeout_sec,
                prefer_grpc=False,
                limits=limits,
            )
            logger.info(
                f"Connected to Qdrant via HTTPS REST client (timeout={timeout_sec}s, pool_max=50)."
            )

        _SHARED_CLIENT = client
        return _SHARED_CLIENT


def reset_shared_qdrant_client() -> None:
    """Force recreation of the shared QdrantClient on unrecoverable channel corruption."""
    global _SHARED_CLIENT
    with _CLIENT_LOCK:
        if _SHARED_CLIENT is not None:
            try:
                _SHARED_CLIENT.close()
            except Exception:
                pass
            _SHARED_CLIENT = None


class QdrantVectorStore:
    """Encapsulates Qdrant client connection, resilience retries, and vector search operations."""

    def __init__(
        self,
        client: Optional[QdrantClient] = None,
        collection_name: Optional[str] = None,
    ) -> None:
        settings = get_settings()
        self.collection_name = collection_name or settings.QDRANT_COLLECTION_NAME
        self.dimension = settings.EMBEDDING_DIMENSION
        self.max_retries = settings.QDRANT_MAX_RETRIES

        try:
            if client is not None:
                self.client = client
            else:
                self.client = get_shared_qdrant_client(settings)

            self._ensure_collection()
        except Exception as e:
            if isinstance(e, VectorStoreError):
                raise
            raise VectorStoreError(f"Failed to connect to Qdrant: {_sanitize_message(str(e))}") from e

    def _execute_with_retry(
        self,
        op_name: str,
        func: Callable[[], T],
        max_retries: Optional[int] = None,
    ) -> T:
        """Execute a Qdrant operation with bounded exponential backoff and jitter on retryable failures."""
        retries = max_retries if max_retries is not None else self.max_retries
        last_exc: Optional[Exception] = None
        t_start = time.perf_counter()

        for attempt in range(retries):
            try:
                return func()
            except Exception as exc:
                last_exc = exc
                elapsed = (time.perf_counter() - t_start) * 1000.0
                sanitized = _sanitize_message(str(exc))

                if not _is_retryable_network_error(exc) or attempt == retries - 1:
                    logger.error(
                        f"Qdrant {op_name} terminal failure [attempt {attempt + 1}/{retries}] after {elapsed:.1f}ms: {sanitized}"
                    )
                    break

                backoff = min(0.6 * (1.8 ** attempt) + random.uniform(0.1, 0.35), 4.5)
                logger.warning(
                    f"Qdrant {op_name} transient error [attempt {attempt + 1}/{retries}] after {elapsed:.1f}ms: {sanitized}. "
                    f"Retrying in {backoff:.2f}s..."
                )
                time.sleep(backoff)

        err_msg = _sanitize_message(str(last_exc))
        if "handshake" in err_msg.lower() or "ssl" in err_msg.lower() or "timeout" in err_msg.lower():
            raise VectorStoreError(
                f"Qdrant connection timed out during {op_name}: {err_msg}. "
                "Check network connection or Qdrant Cloud cluster availability."
            ) from last_exc
        if "unauthorized" in err_msg.lower() or "forbidden" in err_msg.lower():
            raise VectorStoreError(
                f"Qdrant authentication failed during {op_name}: verify QDRANT_API_KEY."
            ) from last_exc

        raise VectorStoreError(f"Qdrant {op_name} failed: {err_msg}") from last_exc

    def _ensure_collection(self) -> None:
        """Create collection if missing and idempotently ensure all filtered payload indexes."""
        def _ensure_op():
            collections_response = self.client.get_collections()
            existing_names = [col.name for col in collections_response.collections]

            if self.collection_name not in existing_names:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.dimension,
                        distance=Distance.COSINE,
                    ),
                )
                logger.info(
                    f"Created Qdrant collection '{self.collection_name}' (dim={self.dimension}, metric=cosine)."
                )
            self.ensure_payload_indexes()

        self._execute_with_retry("ensure_collection", _ensure_op)

    def ensure_payload_indexes(self) -> Dict[str, str]:
        """Inspect Qdrant payload schema and create missing keyword indexes idempotently."""
        def _index_op() -> Dict[str, str]:
            results: Dict[str, str] = {}
            try:
                info = self.client.get_collection(collection_name=self.collection_name)
                existing_schema = getattr(info, "payload_schema", None) or {}
            except Exception:
                existing_schema = {}

            for field_name in REQUIRED_KEYWORD_INDEX_FIELDS:
                field_info = (
                    existing_schema.get(field_name)
                    if isinstance(existing_schema, dict)
                    else None
                )
                data_type = getattr(field_info, "data_type", None) if field_info is not None else None
                if field_info is not None and str(data_type).lower() in (
                    "keyword",
                    "payloadschematype.keyword",
                    "none",
                ):
                    results[field_name] = "exists"
                    continue

                try:
                    self.client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name=field_name,
                        field_schema=PayloadSchemaType.KEYWORD,
                        wait=True,
                    )
                    results[field_name] = "created"
                    logger.info(
                        f"Ensured Qdrant keyword payload index '{field_name}' on collection '{self.collection_name}'."
                    )
                except Exception as idx_exc:
                    msg = str(idx_exc).lower()
                    if "already exists" in msg:
                        results[field_name] = "exists"
                    else:
                        raise VectorStoreError(
                            f"Failed to create payload index '{field_name}' on '{self.collection_name}': {idx_exc}"
                        ) from idx_exc
            return results

        return self._execute_with_retry("ensure_payload_indexes", _index_op)

    def upsert_chunks(self, chunks: List[TextChunk], vectors: List[List[float]]) -> int:
        """Upsert text chunks and corresponding embedding vectors into Qdrant."""
        if len(chunks) != len(vectors):
            raise VectorStoreError(
                f"Mismatch: received {len(chunks)} chunks but {len(vectors)} embedding vectors."
            )
        if not chunks:
            return 0

        # Validate embedding vector dimensionality
        for i, vec in enumerate(vectors):
            if len(vec) != self.dimension:
                raise VectorStoreError(
                    f"Vector dimension mismatch at chunk index {i}: got {len(vec)}, expected {self.dimension}."
                )

        points: List[PointStruct] = []
        for chunk, vector in zip(chunks, vectors):
            payload: Dict[str, Any] = {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "user_id": chunk.metadata.get("user_id", "default"),
                "workspace_id": chunk.metadata.get("workspace_id", "default"),
                "text": chunk.text,
                "chunk_index": chunk.chunk_index,
                "page_number": chunk.page_number,
                "char_count": chunk.char_count,
                "filename": chunk.metadata.get("filename", "unknown"),
                "file_type": chunk.metadata.get("file_type", ""),
                "source_type": chunk.metadata.get("source_type") or chunk.metadata.get("source", "local"),
                "source_url": chunk.metadata.get("source_url"),
                "page_title": chunk.metadata.get("page_title"),
                "crawl_collection_id": chunk.metadata.get("crawl_collection_id"),
                "created_at": chunk.metadata.get("created_at") or datetime.now(timezone.utc).isoformat(),
                "sha256": chunk.metadata.get("sha256", ""),
            }
            points.append(
                PointStruct(
                    id=chunk.chunk_id,
                    vector=vector,
                    payload=payload,
                )
            )

        def _do_upsert() -> int:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )
            return len(points)

        return self._execute_with_retry("upsert_chunks", _do_upsert)

    def search(
        self,
        query_vector: List[float],
        top_k: int = 4,
        document_id: Optional[str] = None,
        document_ids: Optional[Sequence[str]] = None,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """Execute Approximate Nearest Neighbor (ANN) search via Cosine similarity."""
        if document_ids is not None and not any(document_ids) and not document_id:
            return []

        scoped_doc_ids: List[str] = []
        if document_id:
            scoped_doc_ids.append(document_id)
        if document_ids:
            for doc_id in document_ids:
                if doc_id and doc_id not in scoped_doc_ids:
                    scoped_doc_ids.append(doc_id)

        must_conditions: List[FieldCondition] = []
        if len(scoped_doc_ids) == 1:
            must_conditions.append(
                FieldCondition(
                    key="document_id",
                    match=MatchValue(value=scoped_doc_ids[0]),
                )
            )
        elif len(scoped_doc_ids) > 1:
            must_conditions.append(
                FieldCondition(
                    key="document_id",
                    match=MatchAny(any=scoped_doc_ids),
                )
            )
        if user_id:
            must_conditions.append(
                FieldCondition(
                    key="user_id",
                    match=MatchValue(value=user_id),
                )
            )
        # Always enforce workspace_id when provided, even when document_id/document_ids are set.
        if workspace_id:
            must_conditions.append(
                FieldCondition(
                    key="workspace_id",
                    match=MatchValue(value=workspace_id),
                )
            )

        query_filter: Optional[Filter] = Filter(must=must_conditions) if must_conditions else None

        def _do_search():
            return self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=top_k,
                query_filter=query_filter,
                with_payload=True,
            )

        search_result = self._execute_with_retry("search", _do_search)

        retrieved: List[RetrievedChunk] = []
        for point in search_result.points:
            payload = point.payload or {}
            retrieved.append(
                RetrievedChunk(
                    chunk_id=str(point.id),
                    document_id=payload.get("document_id", ""),
                    text=payload.get("text", ""),
                    score=float(point.score),
                    filename=payload.get("filename", "unknown"),
                    page_number=payload.get("page_number"),
                    chunk_index=payload.get("chunk_index", 0),
                    retrieval_method="dense",
                    source_url=payload.get("source_url"),
                    page_title=payload.get("page_title"),
                    source_type=payload.get("source_type"),
                    crawl_collection_id=payload.get("crawl_collection_id"),
                )
            )
        return retrieved

    def count(self) -> int:
        """Return the total number of indexed vectors in the active collection."""
        def _do_count() -> int:
            info = self.client.get_collection(collection_name=self.collection_name)
            return info.points_count or 0

        return self._execute_with_retry("count", _do_count)

    def count_by_document(self, document_id: str, user_id: Optional[str] = None) -> int:
        """Count indexed vector points for a document_id (optionally scoped by user_id)."""
        conditions = [FieldCondition(key="document_id", match=MatchValue(value=document_id))]
        if user_id:
            conditions.append(FieldCondition(key="user_id", match=MatchValue(value=user_id)))

        def _do_count_by_doc() -> int:
            try:
                resp = self.client.count(
                    collection_name=self.collection_name,
                    count_filter=Filter(must=conditions),
                    exact=True,
                )
                return int(getattr(resp, "count", 0) or 0)
            except Exception as e:
                if "index required" in str(e).lower():
                    self.ensure_payload_indexes()
                    resp = self.client.count(
                        collection_name=self.collection_name,
                        count_filter=Filter(must=conditions),
                        exact=True,
                    )
                    return int(getattr(resp, "count", 0) or 0)
                raise

        return self._execute_with_retry("count_by_document", _do_count_by_doc)

    def delete_by_document(self, document_id: str, user_id: str) -> None:
        """Idempotently delete vector points belonging to document_id owned by user_id."""
        if not user_id or not str(user_id).strip():
            raise ValueError("user_id is required for scoped Qdrant document deletion.")
        conditions = [
            FieldCondition(key="document_id", match=MatchValue(value=document_id)),
            FieldCondition(key="user_id", match=MatchValue(value=user_id)),
        ]
        points_filter = Filter(must=conditions)

        def _do_delete():
            try:
                self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=points_filter,
                    wait=True,
                )
            except Exception as e:
                if "index required" in str(e).lower():
                    logger.warning(
                        f"Missing Qdrant index detected during delete_by_document({document_id}); repairing indexes and retrying..."
                    )
                    self.ensure_payload_indexes()
                    self.client.delete(
                        collection_name=self.collection_name,
                        points_selector=points_filter,
                        wait=True,
                    )
                    return
                raise

        self._execute_with_retry("delete_by_document", _do_delete)

    def delete_chunk_ids(self, document_id: str, user_id: str, chunk_ids: Sequence[str]) -> None:
        """Delete specific stale chunk IDs scoped to document_id and user_id."""
        if not user_id or not str(user_id).strip():
            raise ValueError("user_id is required for scoped Qdrant chunk deletion.")
        ids = [str(cid) for cid in chunk_ids if cid]
        if not ids:
            return
        points_filter = Filter(
            must=[
                FieldCondition(key="document_id", match=MatchValue(value=document_id)),
                FieldCondition(key="user_id", match=MatchValue(value=user_id)),
                HasIdCondition(has_id=ids),
            ]
        )

        def _do_delete():
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=points_filter,
                wait=True,
            )

        self._execute_with_retry("delete_chunk_ids", _do_delete)

    def delete_by_user(self, user_id: str) -> None:
        """Delete all vector points belonging to a given tenant user_id."""
        user_filter = Filter(must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))])

        def _do_delete_user():
            try:
                self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=user_filter,
                    wait=True,
                )
            except Exception as e:
                if "index required" in str(e).lower():
                    self.ensure_payload_indexes()
                    self.client.delete(
                        collection_name=self.collection_name,
                        points_selector=user_filter,
                        wait=True,
                    )
                    return
                raise

        self._execute_with_retry("delete_by_user", _do_delete_user)

    def check_health(self) -> Dict[str, Any]:
        """Perform a live health probe against Qdrant cluster and return latency & stats."""
        t0 = time.perf_counter()
        try:
            col_info = self._execute_with_retry(
                "check_health",
                lambda: self.client.get_collection(self.collection_name),
                max_retries=2,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            pts = getattr(col_info, "points_count", None)
            return {
                "status": "healthy",
                "latency_ms": latency_ms,
                "collection_name": self.collection_name,
                "points_count": pts if pts is not None else 0,
                "vector_dimension": self.dimension,
            }
        except Exception as e:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "status": "unhealthy",
                "latency_ms": latency_ms,
                "collection_name": self.collection_name,
                "error": _sanitize_message(str(e)),
            }
