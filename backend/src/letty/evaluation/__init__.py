"""Offline evaluation framework and MovieLens benchmark runner."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from letty.evaluation.backtest import (
    BACKTEST_HOLDOUT_FRACTION,
    BACKTEST_MIN_RATINGS,
    BACKTEST_MODEL,
    BACKTEST_SCHEMA_VERSION,
    InAppBacktestConfig,
    InAppBacktestCounts,
    InAppBacktestMetrics,
    InAppBacktestResult,
    backtest_fingerprint,
    run_backtest,
    run_in_app_backtest,
)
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
    ProbabilitySample,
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

# Import gate symbols lazily so running ``python -m letty.evaluation.gates`` does
# not execute the module twice through this package initializer.
_GATE_EXPORTS = frozenset(
    {
        "GATE_AGGREGATE_ECE",
        "GATE_HYBRID_NDCG",
        "GATE_LATENCY",
        "GATE_TMDB_MATCH",
        "RELEASE_GATES_SCHEMA_VERSION",
        "GateReport",
        "GateResult",
        "ReleaseGateConfig",
        "UserCalibrationRecord",
        "evaluate_aggregate_ece_gate",
        "evaluate_hybrid_ndcg_gate",
        "evaluate_latency_gate",
        "evaluate_release_gates",
        "evaluate_tmdb_match_gate",
        "export_gate_report",
        "latency_percentile",
        "run_release_gates",
        "write_gate_report",
    }
)

if TYPE_CHECKING:
    from letty.evaluation.gates import (
        GATE_AGGREGATE_ECE,
        GATE_HYBRID_NDCG,
        GATE_LATENCY,
        GATE_TMDB_MATCH,
        RELEASE_GATES_SCHEMA_VERSION,
        GateReport,
        GateResult,
        ReleaseGateConfig,
        UserCalibrationRecord,
        evaluate_aggregate_ece_gate,
        evaluate_hybrid_ndcg_gate,
        evaluate_latency_gate,
        evaluate_release_gates,
        evaluate_tmdb_match_gate,
        export_gate_report,
        latency_percentile,
        run_release_gates,
        write_gate_report,
    )


def __getattr__(name: str) -> Any:
    if name in _GATE_EXPORTS:
        from letty.evaluation import gates

        return getattr(gates, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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
    "ProbabilitySample",
    "UserEvaluation",
    "UserModelMetrics",
    "GATE_AGGREGATE_ECE",
    "GATE_HYBRID_NDCG",
    "GATE_LATENCY",
    "GATE_TMDB_MATCH",
    "RELEASE_GATES_SCHEMA_VERSION",
    "GateReport",
    "GateResult",
    "ReleaseGateConfig",
    "UserCalibrationRecord",
    "evaluate_aggregate_ece_gate",
    "evaluate_hybrid_ndcg_gate",
    "evaluate_latency_gate",
    "evaluate_release_gates",
    "evaluate_tmdb_match_gate",
    "export_gate_report",
    "latency_percentile",
    "run_release_gates",
    "write_gate_report",
    "BACKTEST_HOLDOUT_FRACTION",
    "BACKTEST_MIN_RATINGS",
    "BACKTEST_MODEL",
    "BACKTEST_SCHEMA_VERSION",
    "InAppBacktestConfig",
    "InAppBacktestCounts",
    "InAppBacktestMetrics",
    "InAppBacktestResult",
    "backtest_fingerprint",
    "brier_score",
    "ece",
    "evaluate_offline_benchmark",
    "expected_calibration_error",
    "ndcg_at_k",
    "recall_at_k",
    "run_backtest",
    "run_benchmark",
    "run_in_app_backtest",
    "run_offline_benchmark",
    "split_user_holdout",
]
