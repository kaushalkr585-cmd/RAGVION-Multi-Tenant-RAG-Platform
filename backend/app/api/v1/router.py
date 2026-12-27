"""API v1 Aggregator Router.

Combines health, document ingestion, and chat endpoints under the /api/v1 prefix.
"""

from fastapi import APIRouter
from app.api.v1 import (
    account,
    auth,
    chat,
    connectors,
    crawler,
    documents,
    evaluation,
    experiments,
    github_connector,
    guest,
    health,
    ingestion,
    notion_connector,
    observability,
    retrieval,
    workspaces,
)

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(auth.router)
api_router.include_router(guest.router)
api_router.include_router(workspaces.router)
api_router.include_router(account.router)
api_router.include_router(documents.router)
api_router.include_router(ingestion.router)
api_router.include_router(retrieval.router)
api_router.include_router(chat.router)
api_router.include_router(connectors.router)
api_router.include_router(github_connector.router)
api_router.include_router(notion_connector.router)
api_router.include_router(crawler.router)
api_router.include_router(evaluation.router)
api_router.include_router(observability.router)
api_router.include_router(experiments.router)
