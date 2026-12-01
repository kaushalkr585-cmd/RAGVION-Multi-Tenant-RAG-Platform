"""Evaluation package initialization."""

from app.evaluation.dataset import GOLDEN_EVALUATION_DATASET, get_golden_samples
from app.evaluation.evaluator import RAGEvaluator
from app.evaluation.metrics import RAGMetricsEvaluator

__all__ = [
    "GOLDEN_EVALUATION_DATASET",
    "get_golden_samples",
    "RAGMetricsEvaluator",
    "RAGEvaluator",
]
