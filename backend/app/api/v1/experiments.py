"""A/B Testing and Optimization Endpoints (Authenticated & DB-Persisted)."""

from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.api.deps import get_experiment_manager
from app.core.security import get_current_user
from app.db.models import User
from app.experiments.manager import (
    ExperimentConflictError,
    ExperimentManager,
    ImmutableExperimentError,
)
from app.schemas.experiments import (
    Experiment,
    ExperimentAssignment,
    ExperimentReport,
)

router = APIRouter(prefix="/experiments", tags=["A/B Testing & Optimization"])


@router.get(
    "",
    response_model=List[Experiment],
    summary="List all registered A/B experiments and active variants",
)
async def list_experiments(
    current_user: User = Depends(get_current_user),
    manager: ExperimentManager = Depends(get_experiment_manager),
) -> List[Experiment]:
    """Retrieve default and tenant-registered experiments."""
    return manager.list_experiments(owner_id=current_user.id)


@router.post(
    "",
    response_model=Experiment,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new A/B experiment or canary deployment",
)
async def create_experiment(
    payload: Experiment,
    current_user: User = Depends(get_current_user),
    manager: ExperimentManager = Depends(get_experiment_manager),
) -> Experiment:
    """Create and persist a new experiment with custom variants and traffic allocations."""
    try:
        return manager.register_experiment(payload, owner_id=current_user.id)
    except ImmutableExperimentError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc
    except ExperimentConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except PermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc


@router.delete(
    "/{experiment_id}",
    summary="Delete a tenant-owned A/B experiment",
)
async def delete_experiment(
    experiment_id: str,
    current_user: User = Depends(get_current_user),
    manager: ExperimentManager = Depends(get_experiment_manager),
) -> dict[str, str]:
    """Delete an experiment owned by the authenticated user."""
    try:
        deleted = manager.delete_experiment(experiment_id, owner_id=current_user.id)
    except ImmutableExperimentError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Experiment '{experiment_id}' not found.",
        )
    return {"status": "deleted", "experiment_id": experiment_id}


@router.get(
    "/{experiment_id}",
    response_model=Experiment,
    summary="Get experiment configuration by ID",
)
async def get_experiment(
    experiment_id: str,
    current_user: User = Depends(get_current_user),
    manager: ExperimentManager = Depends(get_experiment_manager),
) -> Experiment:
    exp = manager.get_experiment(experiment_id, owner_id=current_user.id)
    if not exp:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Experiment '{experiment_id}' not found.",
        )
    return exp


@router.get(
    "/{experiment_id}/assignment",
    response_model=ExperimentAssignment,
    summary="Preview or calculate variant assignment for a user or session",
)
async def get_user_assignment(
    experiment_id: str,
    session_id: Optional[str] = Query(default=None, description="Optional session ID"),
    override: Optional[str] = Query(default=None, description="Manual variant override"),
    current_user: User = Depends(get_current_user),
    manager: ExperimentManager = Depends(get_experiment_manager),
) -> ExperimentAssignment:
    exp = manager.get_experiment(experiment_id, owner_id=current_user.id)
    if not exp:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Experiment '{experiment_id}' not found.",
        )

    return manager.assign_variant(
        experiment_id=experiment_id,
        user_id=current_user.id,
        session_id=session_id,
        override_variant=override,
    )


@router.get(
    "/{experiment_id}/report",
    response_model=ExperimentReport,
    summary="Generate statistical performance analytics report for an experiment",
)
async def get_experiment_report(
    experiment_id: str,
    current_user: User = Depends(get_current_user),
    manager: ExperimentManager = Depends(get_experiment_manager),
) -> ExperimentReport:
    report = manager.generate_report(experiment_id, owner_id=current_user.id)
    if not report:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Experiment '{experiment_id}' not found.",
        )
    return report
