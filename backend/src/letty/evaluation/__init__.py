"""Offline evaluation framework and MovieLens benchmark runner."""

from letty.evaluation.benchmark import (
    EVALUATION_SCHEMA_VERSION,
    LIKE_RATING_THRESHOLD,
    MODEL_CF_ONLY,
    MODEL_CONTENT_ONLY,
    MODEL_HYBRID,
    MODEL_POPULARITY,
    BenchmarkResult,
    EvaluationConfig,
    HoldoutSplit,
    ModelMetrics,
    UserEvaluation,
    UserModelMetrics,
    run_offline_benchmark,
    split_user_holdout,
)
from letty.evaluation.metrics import (
    brier_score,
    expected_calibration_error,
    ndcg_at_k,
    recall_at_k,
)

# Common alternative names for callers that prefer descriptive function names.
evaluate_offline_benchmark = run_offline_benchmark
run_benchmark = run_offline_benchmark
ece = expected_calibration_error

__all__ = [
    "EVALUATION_SCHEMA_VERSION",
    "LIKE_RATING_THRESHOLD",
    "MODEL_CF_ONLY",
    "MODEL_CONTENT_ONLY",
    "MODEL_HYBRID",
    "MODEL_POPULARITY",
    "BenchmarkResult",
    "EvaluationConfig",
    "HoldoutSplit",
    "ModelMetrics",
    "UserEvaluation",
    "UserModelMetrics",
    "brier_score",
    "ece",
    "evaluate_offline_benchmark",
    "expected_calibration_error",
    "ndcg_at_k",
    "recall_at_k",
    "run_benchmark",
    "run_offline_benchmark",
    "split_user_holdout",
]
