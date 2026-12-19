"""A/B Testing Experiment Manager and Consistent Traffic Router.

Provides:
1. Dynamic Experiment registration, lifecycle management (active, paused, completed).
2. Deterministic consistent hashing router (MD5/SHA256 bucketing):
   Ensures a user or session consistently receives the same variant across multi-turn interactions.
3. Explicit variant override headers / parameters for QA and debugging.
4. Telemetry aggregation linking impressions, user feedback, latency, and costs to variants.
5. Statistical significance hypothesis testing (two-sample z-test for proportion differences).
"""

from collections import deque
from datetime import datetime, timezone
import hashlib
import logging
import math
from types import MappingProxyType
from typing import Any, Deque, Dict, List, Optional

from sqlalchemy.exc import IntegrityError

from app.core.config import get_settings
from app.db.database import SessionLocal
from app.db.models import ExperimentImpressionRecord, ExperimentRecord, User
from app.schemas.experiments import (
    Experiment,
    ExperimentAssignment,
    ExperimentReport,
    PipelineVariant,
    VariantPerformanceSummary,
)

logger = logging.getLogger(__name__)


class ExperimentConflictError(Exception):
    """Raised when a tenant attempts to overwrite another tenant's experiment ID."""


class ImmutableExperimentError(Exception):
    """Raised when attempting to modify or delete a built-in system template."""


def _build_default_templates() -> MappingProxyType[str, Experiment]:
    control = PipelineVariant(
        name="control_hybrid",
        description="Baseline Hybrid (Dense + BM25 via RRF k=60, top_k=4, rewrite)",
        retrieval_strategy="hybrid",
        top_k=4,
        query_mode="rewrite",
        score_threshold=0.005,
        traffic_weight=0.5,
        is_control=True,
    )
    challenger = PipelineVariant(
        name="challenger_rerank",
        description="Neural Cross-Encoder Rerank (Cross-attention MiniLM, top_k=3, decompose)",
        retrieval_strategy="hybrid_rerank",
        top_k=3,
        query_mode="decompose",
        score_threshold=0.0,
        traffic_weight=0.5,
        is_control=False,
    )
    exp1 = Experiment(
        experiment_id="rag_retrieval_v1",
        name="Hybrid Search vs. Neural Cross-Encoder Reranker",
        description="Evaluate whether Cross-Encoder reranking increases answer satisfaction despite higher latency.",
        status="active",
        variants=[control, challenger],
        tags=["retrieval", "reranker", "milestone_8"],
    )
    return MappingProxyType({exp1.experiment_id: exp1})


_BUILTIN_EXPERIMENT_TEMPLATES: MappingProxyType[str, Experiment] = _build_default_templates()


class ExperimentManager:
    """Orchestrates RAG A/B experiments, consistent hashing allocation, and analytics."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.enabled = self.settings.EXPERIMENTS_ENABLED
        # Instance-scoped ephemeral store ONLY for unauthenticated/offline unit tests (owner_id=None).
        # Authenticated tenant experiments live strictly in PostgreSQL/SQLite scoped by owner_id.
        self._ephemeral_experiments: Dict[str, Experiment] = {}
        self._ephemeral_impressions: Deque[Dict[str, Any]] = deque(maxlen=2000)

    @staticmethod
    def _record_to_schema(row: ExperimentRecord) -> Experiment:
        variants = [PipelineVariant(**v) for v in (row.variants_json or [])]
        return Experiment(
            experiment_id=row.id,
            name=row.name,
            description=row.description or "",
            status=row.status,  # type: ignore[arg-type]
            variants=variants,
            tags=list(row.tags_json or []),
            created_at=row.created_at.isoformat(),
        )

    def list_experiments(self, owner_id: Optional[str] = None) -> List[Experiment]:
        """Return immutable built-in templates plus DB-persisted experiments owned by owner_id."""
        merged: Dict[str, Experiment] = {
            k: v.model_copy(deep=True) for k, v in _BUILTIN_EXPERIMENT_TEMPLATES.items()
        }
        if owner_id:
            with SessionLocal() as db:
                rows = (
                    db.query(ExperimentRecord)
                    .filter(ExperimentRecord.owner_id == owner_id)
                    .order_by(ExperimentRecord.created_at.asc())
                    .all()
                )
                for row in rows:
                    merged[row.id] = self._record_to_schema(row)
        else:
            for exp_id, exp in self._ephemeral_experiments.items():
                merged[exp_id] = exp.model_copy(deep=True)
        return list(merged.values())

    def get_experiment(self, experiment_id: str, owner_id: Optional[str] = None) -> Optional[Experiment]:
        """Get an experiment by ID, strictly enforcing tenant ownership."""
        if owner_id:
            with SessionLocal() as db:
                row = (
                    db.query(ExperimentRecord)
                    .filter(
                        ExperimentRecord.id == experiment_id,
                        ExperimentRecord.owner_id == owner_id,
                    )
                    .first()
                )
                if row:
                    return self._record_to_schema(row)
        else:
            ephemeral = self._ephemeral_experiments.get(experiment_id)
            if ephemeral is not None:
                return ephemeral.model_copy(deep=True)

        builtin = _BUILTIN_EXPERIMENT_TEMPLATES.get(experiment_id)
        return builtin.model_copy(deep=True) if builtin is not None else None

    def register_experiment(self, experiment: Experiment, owner_id: Optional[str] = None) -> Experiment:
        """Create or update a tenant-owned experiment specification in DB."""
        if experiment.experiment_id in _BUILTIN_EXPERIMENT_TEMPLATES:
            raise ImmutableExperimentError(
                f"Built-in experiment template '{experiment.experiment_id}' cannot be modified."
            )

        if owner_id:
            with SessionLocal() as db:
                user_exists = db.query(User.id).filter(User.id == owner_id).first()
                if not user_exists:
                    raise PermissionError("Authenticated user account not found for experiment creation.")
                existing = (
                    db.query(ExperimentRecord)
                    .filter(ExperimentRecord.id == experiment.experiment_id)
                    .first()
                )
                v_json = [v.model_dump() for v in experiment.variants]
                if existing is None:
                    db.add(
                        ExperimentRecord(
                            id=experiment.experiment_id,
                            owner_id=owner_id,
                            name=experiment.name,
                            description=experiment.description,
                            status=experiment.status,
                            variants_json=v_json,
                            tags_json=list(experiment.tags),
                        )
                    )
                    try:
                        db.commit()
                    except IntegrityError as exc:
                        db.rollback()
                        raise ExperimentConflictError(
                            f"Experiment ID '{experiment.experiment_id}' is already registered."
                        ) from exc
                elif existing.owner_id != owner_id:
                    raise ExperimentConflictError(
                        f"Experiment ID '{experiment.experiment_id}' already exists and cannot be overwritten."
                    )
                else:
                    existing.name = experiment.name
                    existing.description = experiment.description
                    existing.status = experiment.status
                    existing.variants_json = v_json
                    existing.tags_json = list(experiment.tags)
                    db.commit()
                    db.refresh(existing)
                    return self._record_to_schema(existing)

                saved = (
                    db.query(ExperimentRecord)
                    .filter(
                        ExperimentRecord.id == experiment.experiment_id,
                        ExperimentRecord.owner_id == owner_id,
                    )
                    .first()
                )
                if saved is not None:
                    return self._record_to_schema(saved)
            return experiment.model_copy(deep=True)

        self._ephemeral_experiments[experiment.experiment_id] = experiment.model_copy(deep=True)
        return experiment.model_copy(deep=True)

    def delete_experiment(self, experiment_id: str, owner_id: Optional[str] = None) -> bool:
        """Delete a tenant-owned experiment, enforcing ownership."""
        if experiment_id in _BUILTIN_EXPERIMENT_TEMPLATES:
            raise ImmutableExperimentError(
                f"Built-in experiment template '{experiment_id}' cannot be deleted."
            )
        if owner_id:
            with SessionLocal() as db:
                row = (
                    db.query(ExperimentRecord)
                    .filter(
                        ExperimentRecord.id == experiment_id,
                        ExperimentRecord.owner_id == owner_id,
                    )
                    .first()
                )
                if row is None:
                    return False
                db.delete(row)
                db.commit()
                return True
        return self._ephemeral_experiments.pop(experiment_id, None) is not None

    def assign_variant(
        self,
        experiment_id: Optional[str] = None,
        user_id: str = "default",
        session_id: Optional[str] = None,
        override_variant: Optional[str] = None,
    ) -> ExperimentAssignment:
        """Deterministically assign a pipeline variant using consistent hashing.
        
        Args:
            experiment_id: Target experiment ID (defaults to DEFAULT_EXPERIMENT_NAME).
            user_id: Tenant or user ID.
            session_id: Conversation session ID.
            override_variant: Optional manual variant override (for testing or debugging).
            
        Returns:
            ExperimentAssignment with chosen variant and configuration.
        """
        exp_id = experiment_id or self.settings.DEFAULT_EXPERIMENT_NAME
        owner_lookup = user_id if user_id and user_id != "default" else None
        exp = self.get_experiment(exp_id, owner_id=owner_lookup)

        # Fallback if experiment not found or disabled
        if not self.enabled or not exp or exp.status != "active":
            fallback_var = PipelineVariant(
                name="fallback_default",
                description="Default system configuration",
                retrieval_strategy="hybrid",
                top_k=4,
                query_mode="rewrite",
                traffic_weight=1.0,
                is_control=True,
            )
            return ExperimentAssignment(
                experiment_id=exp_id,
                variant_name="fallback_default",
                user_id=user_id,
                session_id=session_id,
                config=fallback_var,
                assigned_via="fallback",
            )

        # Explicit variant override
        if override_variant:
            matching = [v for v in exp.variants if v.name == override_variant]
            if matching:
                return ExperimentAssignment(
                    experiment_id=exp_id,
                    variant_name=matching[0].name,
                    user_id=user_id,
                    session_id=session_id,
                    config=matching[0],
                    assigned_via="explicit_override",
                )

        # Deterministic Consistent Hashing via MD5 bucketing (0.00 to 1.00)
        # Consistent across session_id or user_id
        hash_key = f"{exp_id}:{session_id or user_id}"
        hash_digest = hashlib.md5(
            hash_key.encode("utf-8"), usedforsecurity=False
        ).hexdigest()
        hash_val = int(hash_digest[:8], 16) / 0xFFFFFFFF  # Float between 0.0 and 1.0

        # Map hash value across cumulative traffic weights
        total_weight = sum(v.traffic_weight for v in exp.variants)
        normalized_hash = hash_val * total_weight
        cumulative = 0.0

        assigned_variant = exp.variants[0]
        for v in exp.variants:
            cumulative += v.traffic_weight
            if normalized_hash <= cumulative:
                assigned_variant = v
                break

        return ExperimentAssignment(
            experiment_id=exp_id,
            variant_name=assigned_variant.name,
            user_id=user_id,
            session_id=session_id,
            config=assigned_variant,
            assigned_via="consistent_hash",
        )

    def record_impression(
        self,
        experiment_id: str,
        variant_name: str,
        user_id: str,
        trace_id: Optional[str] = None,
        latency_ms: float = 0.0,
        tokens_consumed: int = 0,
        cost_usd: float = 0.0,
        unsupported: bool = False,
        feedback_score: Optional[float] = None,
    ) -> None:
        """Log an execution event under an experiment variant in DB (or ephemeral test store)."""
        persisted = False
        try:
            with SessionLocal() as db:
                if db.query(User.id).filter(User.id == user_id).first():
                    db.add(
                        ExperimentImpressionRecord(
                            experiment_id=experiment_id,
                            owner_id=user_id,
                            variant_name=variant_name,
                            trace_id=trace_id,
                            latency_ms=latency_ms,
                            tokens_consumed=tokens_consumed,
                            cost_usd=cost_usd,
                            unsupported=unsupported,
                            feedback_score=feedback_score,
                        )
                    )
                    db.commit()
                    persisted = True
        except Exception as exc:
            logger.debug(f"Impression DB persistence skipped: {exc}")

        if not persisted:
            self._ephemeral_impressions.append(
                {
                    "experiment_id": experiment_id,
                    "variant_name": variant_name,
                    "user_id": user_id,
                    "trace_id": trace_id,
                    "latency_ms": latency_ms,
                    "tokens_consumed": tokens_consumed,
                    "cost_usd": cost_usd,
                    "unsupported": unsupported,
                    "feedback_score": feedback_score,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            )

    def update_impression_feedback(
        self, trace_id: str, score: float, owner_id: Optional[str] = None
    ) -> bool:
        """Bind feedback score to recorded impression, scoped by owner_id when provided."""
        updated = False
        for imp in self._ephemeral_impressions:
            if imp.get("trace_id") == trace_id and (not owner_id or imp.get("user_id") == owner_id):
                imp["feedback_score"] = score
                updated = True
        try:
            with SessionLocal() as db:
                q = db.query(ExperimentImpressionRecord).filter(
                    ExperimentImpressionRecord.trace_id == trace_id
                )
                if owner_id:
                    q = q.filter(ExperimentImpressionRecord.owner_id == owner_id)
                rows = q.all()
                for row in rows:
                    row.feedback_score = score
                    updated = True
                if rows:
                    db.commit()
        except Exception as exc:
            logger.debug(f"Impression feedback DB update failed: {exc}")
        return updated

    def generate_report(self, experiment_id: str, owner_id: Optional[str] = None) -> Optional[ExperimentReport]:
        """Generate comparative performance analytics and hypothesis test report."""
        exp = self.get_experiment(experiment_id, owner_id=owner_id)
        if not exp:
            return None

        exp_impressions: List[Dict[str, Any]] = []
        if owner_id:
            with SessionLocal() as db:
                db_rows = (
                    db.query(ExperimentImpressionRecord)
                    .filter(
                        ExperimentImpressionRecord.experiment_id == experiment_id,
                        ExperimentImpressionRecord.owner_id == owner_id,
                    )
                    .all()
                )
                exp_impressions = [
                    {
                        "experiment_id": r.experiment_id,
                        "variant_name": r.variant_name,
                        "user_id": r.owner_id,
                        "trace_id": r.trace_id,
                        "latency_ms": r.latency_ms,
                        "tokens_consumed": r.tokens_consumed,
                        "cost_usd": r.cost_usd,
                        "unsupported": r.unsupported,
                        "feedback_score": r.feedback_score,
                    }
                    for r in db_rows
                ]
        else:
            exp_impressions = [
                i
                for i in self._ephemeral_impressions
                if i["experiment_id"] == experiment_id
            ]
        total_traffic = len(exp_impressions)

        variant_summaries: List[VariantPerformanceSummary] = []
        for v in exp.variants:
            v_imps = [i for i in exp_impressions if i["variant_name"] == v.name]
            count = len(v_imps)
            if count == 0:
                variant_summaries.append(
                    VariantPerformanceSummary(
                        variant_name=v.name,
                        is_control=v.is_control,
                        total_impressions=0,
                        total_feedback_count=0,
                        positive_feedback_count=0,
                        satisfaction_rate=None,
                        mean_latency_ms=0.0,
                        total_tokens_consumed=0,
                        total_cost_usd=0.0,
                        unsupported_rate=None,
                    )
                )
                continue

            rated = [i for i in v_imps if i.get("feedback_score") is not None]
            positive = sum(1 for i in rated if i["feedback_score"] >= 0.5)
            satisfaction = (positive / len(rated)) if rated else None
            mean_latency = sum(i["latency_ms"] for i in v_imps) / count
            total_tokens = sum(i["tokens_consumed"] for i in v_imps)
            total_cost = sum(i["cost_usd"] for i in v_imps)
            unsupported_count = sum(1 for i in v_imps if i.get("unsupported", False))
            unsupported_rate = unsupported_count / count

            summary = VariantPerformanceSummary(
                variant_name=v.name,
                is_control=v.is_control,
                total_impressions=count,
                total_feedback_count=len(rated),
                positive_feedback_count=positive,
                satisfaction_rate=round(satisfaction, 3) if satisfaction is not None else None,
                mean_latency_ms=round(mean_latency, 2),
                total_tokens_consumed=total_tokens,
                total_cost_usd=round(total_cost, 6),
                unsupported_rate=round(unsupported_rate, 3),
            )
            variant_summaries.append(summary)

        # A winner requires enough explicit ratings in both arms and a significant
        # difference. Impressions without feedback are not positive outcomes.
        best_variant = None
        stat_note = self._compute_significance(variant_summaries)
        if len(variant_summaries) >= 2:
            control = next((s for s in variant_summaries if s.is_control), None)
            challenger = next((s for s in variant_summaries if not s.is_control), None)
            if (
                control and challenger
                and control.total_feedback_count >= 30
                and challenger.total_feedback_count >= 30
                and control.satisfaction_rate is not None
                and challenger.satisfaction_rate is not None
                and "p < 0.05" in stat_note
            ):
                best_variant = (
                    control.variant_name
                    if control.satisfaction_rate > challenger.satisfaction_rate
                    else challenger.variant_name
                )
        markdown_table = self._build_markdown_summary(exp.name, variant_summaries)

        return ExperimentReport(
            experiment_id=experiment_id,
            name=exp.name,
            status=exp.status,
            total_traffic=total_traffic,
            variant_summaries=variant_summaries,
            winning_variant=best_variant,
            statistical_significance_note=stat_note,
            summary_markdown_table=markdown_table,
        )

    def _compute_significance(self, summaries: List[VariantPerformanceSummary]) -> str:
        """Perform two-proportion z-test between control and top challenger."""
        if len(summaries) < 2:
            return "Insufficient variants to calculate statistical significance."

        control = next((s for s in summaries if s.is_control), summaries[0])
        challenger = next((s for s in summaries if not s.is_control), summaries[1])

        n1, n2 = control.total_feedback_count, challenger.total_feedback_count
        if n1 < 30 or n2 < 30:
            return (
                f"Insufficient sample size for a reliable comparison (Control: {n1}/30 ratings, "
                f"Challenger: {n2}/30 ratings). Collect at least 30 explicit ratings per variant."
            )

        p1, p2 = control.satisfaction_rate, challenger.satisfaction_rate
        p_pool = (control.positive_feedback_count + challenger.positive_feedback_count) / (n1 + n2)

        if p_pool == 0 or p_pool == 1:
            return "No variance in ratings between variants."

        se = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
        z_stat = (p2 - p1) / se if se > 0 else 0.0

        is_significant = abs(z_stat) >= 1.96  # 95% confidence level
        confidence = "Significant (p < 0.05)" if is_significant else "Not statistically significant (p >= 0.05)"

        return f"Two-sample z-score: {z_stat:.2f}. Result is {confidence}."

    def _build_markdown_summary(
        self, exp_name: str, summaries: List[VariantPerformanceSummary]
    ) -> str:
        """Construct presentation Markdown table for reports."""
        lines = [
            f"### Experiment: {exp_name}",
            "| Variant | Role | Impressions | Feedback Count | Satisfaction Rate | Mean Latency (ms) | Unsupported % |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for s in summaries:
            role = "Control" if s.is_control else "Challenger"
            satisfaction = f"{s.satisfaction_rate * 100:.1f}%" if s.satisfaction_rate is not None else "Awaiting feedback"
            unsupported = f"{s.unsupported_rate * 100:.1f}%" if s.unsupported_rate is not None else "No traffic"
            latency = f"{s.mean_latency_ms:.1f}ms" if s.total_impressions else "No traffic"
            lines.append(
                f"| **{s.variant_name}** | {role} | {s.total_impressions} | {s.total_feedback_count} | "
                f"**{satisfaction}** | {latency} | {unsupported} |"
            )
        return "\n".join(lines)
