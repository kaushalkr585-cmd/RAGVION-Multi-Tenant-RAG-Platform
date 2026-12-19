"""Workspace & Knowledge Base Management Endpoints (Multi-tenant DB-backed)."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.deps import get_bm25_index, get_vector_store
from app.core.security import get_current_user, record_audit_event
from app.db.database import get_db
from app.db.models import DocumentRecord, User, Workspace
from app.retrieval.sparse_bm25 import BM25Index
from app.retrieval.vector_qdrant import QdrantVectorStore
from app.services.document_ingestion import delete_stored_file, purge_document_vectors_and_chunks

router = APIRouter(prefix="/workspaces", tags=["Workspaces"])


class WorkspaceCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: Optional[str] = Field(default=None, max_length=1000)
    config_json: Dict[str, Any] = Field(default_factory=dict)


class WorkspaceUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    description: Optional[str] = Field(default=None, max_length=1000)
    config_json: Optional[Dict[str, Any]] = None


class WorkspaceItem(BaseModel):
    id: str
    owner_id: str
    name: str
    description: Optional[str] = None
    config_json: Dict[str, Any] = Field(default_factory=dict)
    document_count: int = 0
    created_at: str
    updated_at: str


def _to_workspace_item(ws: Workspace, doc_count: int) -> WorkspaceItem:
    return WorkspaceItem(
        id=ws.id,
        owner_id=ws.owner_id,
        name=ws.name,
        description=ws.description,
        config_json=ws.config_json or {},
        document_count=doc_count,
        created_at=ws.created_at.isoformat() if ws.created_at else datetime.now(timezone.utc).isoformat(),
        updated_at=ws.updated_at.isoformat() if ws.updated_at else datetime.now(timezone.utc).isoformat(),
    )


@router.get("", response_model=List[WorkspaceItem], summary="List user workspaces")
async def list_workspaces(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[WorkspaceItem]:
    from sqlalchemy import func

    workspaces = (
        db.query(Workspace)
        .filter(Workspace.owner_id == current_user.id, Workspace.is_deleted.is_(False))
        .order_by(Workspace.created_at.asc())
        .all()
    )
    if not workspaces:
        return []
    counts_rows = (
        db.query(DocumentRecord.workspace_id, func.count(DocumentRecord.id))
        .filter(
            DocumentRecord.owner_id == current_user.id,
            DocumentRecord.is_deleted.is_(False),
        )
        .group_by(DocumentRecord.workspace_id)
        .all()
    )
    counts_by_ws = {ws_id: int(cnt or 0) for ws_id, cnt in counts_rows}
    return [_to_workspace_item(ws, counts_by_ws.get(ws.id, 0)) for ws in workspaces]


@router.post("", response_model=WorkspaceItem, status_code=status.HTTP_201_CREATED, summary="Create workspace")
async def create_workspace(
    payload: WorkspaceCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> WorkspaceItem:
    ws = Workspace(
        owner_id=current_user.id,
        name=payload.name.strip(),
        description=payload.description.strip() if payload.description else None,
        config_json=payload.config_json,
    )
    db.add(ws)
    db.flush()
    record_audit_event(
        db,
        action="workspace.create",
        resource_type="workspace",
        user_id=current_user.id,
        resource_id=ws.id,
        details={"name": ws.name},
    )
    db.commit()
    db.refresh(ws)
    return _to_workspace_item(ws, 0)


@router.patch("/{workspace_id}", response_model=WorkspaceItem, summary="Update workspace settings")
async def update_workspace(
    workspace_id: str,
    payload: WorkspaceUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> WorkspaceItem:
    ws = (
        db.query(Workspace)
        .filter(
            Workspace.id == workspace_id,
            Workspace.owner_id == current_user.id,
            Workspace.is_deleted.is_(False),
        )
        .first()
    )
    if not ws:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Workspace not found.")

    if payload.name is not None:
        ws.name = payload.name.strip()
    if payload.description is not None:
        ws.description = payload.description.strip() or None
    if payload.config_json is not None:
        ws.config_json = payload.config_json

    db.commit()
    db.refresh(ws)
    doc_count = (
        db.query(DocumentRecord)
        .filter(
            DocumentRecord.owner_id == current_user.id,
            DocumentRecord.workspace_id == ws.id,
            DocumentRecord.is_deleted.is_(False),
        )
        .count()
    )
    return _to_workspace_item(ws, doc_count)


@router.delete("/{workspace_id}", status_code=status.HTTP_200_OK, summary="Soft-delete workspace and purge indexed vectors")
async def delete_workspace(
    workspace_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> Dict[str, Any]:
    active_count = (
        db.query(Workspace)
        .filter(Workspace.owner_id == current_user.id, Workspace.is_deleted.is_(False))
        .count()
    )
    if active_count <= 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot delete your only remaining workspace.",
        )
    ws = (
        db.query(Workspace)
        .filter(
            Workspace.id == workspace_id,
            Workspace.owner_id == current_user.id,
            Workspace.is_deleted.is_(False),
        )
        .first()
    )
    if not ws:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Workspace not found.")

    ws_docs = (
        db.query(DocumentRecord)
        .filter(
            DocumentRecord.owner_id == current_user.id,
            DocumentRecord.workspace_id == ws.id,
            DocumentRecord.is_deleted.is_(False),
        )
        .all()
    )
    for doc in ws_docs:
        purge_document_vectors_and_chunks(
            db=db,
            doc_id=doc.id,
            owner_id=current_user.id,
            vector_store=vector_store,
            bm25_index=bm25_index,
        )
        delete_stored_file(doc.storage_path)
        doc.is_deleted = True
        doc.status = "deleted"

    ws.is_deleted = True
    record_audit_event(
        db,
        action="workspace.delete",
        resource_type="workspace",
        user_id=current_user.id,
        resource_id=ws.id,
        details={"purged_documents": len(ws_docs)},
    )
    db.commit()
    return {"status": "deleted", "workspace_id": workspace_id}
