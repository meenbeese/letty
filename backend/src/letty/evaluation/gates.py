"""Release-gate evaluation and reporting for offline and serving measurements.

Gates follow the M7 release criteria:

* hybrid NDCG@10 strictly beats the best single component (content-only / CF-only),
* aggregate ECE is <= 0.05 over held-out predictions for users with >= 50 ratings,
* TMDB match rate is >= 95% on test exports,
* p95 top-20 readiness latency is < 20 seconds for a 1,000-rating workload.

Missing evidence fails closed so CI cannot accidentally pass a release on incomplete data.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike

from letty.evaluation.benchmark import (
    MODEL_CF_ONLY,
    MODEL_CONTENT_ONLY,
    MODEL_HYBRID,
    BenchmarkResult,
)
from letty.evaluation.metrics import expected_calibration_error
from letty.status import MatchStatus

RELEASE_GATES_SCHEMA_VERSION = "release-gates-v1"

GATE_HYBRID_NDCG = "hybrid_ndcg"
GATE_AGGREGATE_ECE = "aggregate_ece"
GATE_TMDB_MATCH = "tmdb_match"
GATE_LATENCY = "latency"

DEFAULT_HYBRID_MARGIN = 0.0
DEFAULT_AGGREGATE_ECE_THRESHOLD = 0.05
DEFAULT_AGGREGATE_ECE_MIN_USER_RATINGS = 50
DEFAULT_TMDB_MATCH_THRESHOLD = 0.95
DEFAULT_LATENCY_THRESHOLD_SECONDS = 20.0
DEFAULT_LATENCY_PERCENTILE = 95.0


def _normalize_name(name: str) -> str:
    return name.strip().casefold().replace("-", "_")


def _as_finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _require_finite(value: object, *, name: str) -> float:
    result = _as_finite_float(value)
    if result is None:
        raise ValueError(f"{name} must be a finite number")
    return result


def _require_positive_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1")
    return value


@dataclass(frozen=True)
class GateResult:
    """Outcome of one release gate."""

    name: str
    passed: bool
    actual: float | None
    threshold: float | None
    comparison: str
    details: Mapping[str, Any]

    @property
    def status(self) -> str:
        return "passed" if self.passed else "failed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "passed": bool(self.passed),
            "actual": self.actual,
            "threshold": self.threshold,
            "comparison": self.comparison,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class GateReport:
    """Collection of gate results suitable for CI logs and JSON artifacts."""

    gates: tuple[GateResult, ...]
    generated_at: datetime
    schema_version: str = RELEASE_GATES_SCHEMA_VERSION

    def __getitem__(self, name: str) -> GateResult:
        normalized = _normalize_name(name)
        for gate in self.gates:
            if gate.name == normalized:
                return gate
        raise KeyError(name)

    @property
    def passed(self) -> bool:
        return bool(self.gates) and all(gate.passed for gate in self.gates)

    @property
    def failed_gates(self) -> tuple[str, ...]:
        return tuple(gate.name for gate in self.gates if not gate.passed)

    def to_dict(self) -> dict[str, Any]:
        passed_count = sum(1 for gate in self.gates if gate.passed)
        return {
            "schema_version": self.schema_version,
            "generated_at": self.generated_at.isoformat(),
            "passed": bool(self.passed),
            "summary": {
                "total": len(self.gates),
                "passed": passed_count,
                "failed": len(self.gates) - passed_count,
                "failed_gates": list(self.failed_gates),
            },
            "gates": {gate.name: gate.to_dict() for gate in self.gates},
        }


def write_gate_report(report: GateReport, path: str | Path) -> Path:
    """Write a gate report as deterministic JSON for CI/reporting."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return destination


export_gate_report = write_gate_report


@dataclass(frozen=True)
class ReleaseGateConfig:
    """Thresholds and cohort rules for the four release gates."""

    hybrid_margin: float = DEFAULT_HYBRID_MARGIN
    aggregate_ece_threshold: float = DEFAULT_AGGREGATE_ECE_THRESHOLD
    aggregate_ece_min_user_ratings: int = DEFAULT_AGGREGATE_ECE_MIN_USER_RATINGS
    aggregate_ece_model: str = MODEL_HYBRID
    aggregate_ece_bins: int = 10
    tmdb_match_threshold: float = DEFAULT_TMDB_MATCH_THRESHOLD
    tmdb_match_min_rows: int = 1
    latency_threshold_seconds: float = DEFAULT_LATENCY_THRESHOLD_SECONDS
    latency_percentile: float = DEFAULT_LATENCY_PERCENTILE
    latency_min_samples: int = 1
    latency_min_rating_count: int | None = None

    def __post_init__(self) -> None:
        if _require_finite(self.hybrid_margin, name="hybrid_margin") < 0.0:
            raise ValueError("hybrid_margin must be >= 0")
        threshold = _require_finite(
            self.aggregate_ece_threshold, name="aggregate_ece_threshold"
        )
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("aggregate_ece_threshold must be between 0 and 1")
        _require_positive_int(
            self.aggregate_ece_min_user_ratings,
            name="aggregate_ece_min_user_ratings",
        )
        object.__setattr__(
            self, "aggregate_ece_model", _normalize_name(self.aggregate_ece_model)
        )
        _require_positive_int(self.aggregate_ece_bins, name="aggregate_ece_bins")
        match_threshold = _require_finite(
            self.tmdb_match_threshold, name="tmdb_match_threshold"
        )
        if not 0.0 <= match_threshold <= 1.0:
            raise ValueError("tmdb_match_threshold must be between 0 and 1")
        _require_positive_int(self.tmdb_match_min_rows, name="tmdb_match_min_rows")
        if _require_finite(
            self.latency_threshold_seconds, name="latency_threshold_seconds"
        ) <= 0.0:
            raise ValueError("latency_threshold_seconds must be > 0")
        percentile = _require_finite(self.latency_percentile, name="latency_percentile")
        if not 0.0 < percentile <= 100.0:
            raise ValueError("latency_percentile must be between 0 and 100")
        _require_positive_int(self.latency_min_samples, name="latency_min_samples")
        if self.latency_min_rating_count is not None:
            _require_positive_int(
                self.latency_min_rating_count,
                name="latency_min_rating_count",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "hybrid_margin": float(self.hybrid_margin),
            "aggregate_ece_threshold": float(self.aggregate_ece_threshold),
            "aggregate_ece_min_user_ratings": int(
                self.aggregate_ece_min_user_ratings
            ),
            "aggregate_ece_model": self.aggregate_ece_model,
            "aggregate_ece_bins": int(self.aggregate_ece_bins),
            "tmdb_match_threshold": float(self.tmdb_match_threshold),
            "tmdb_match_min_rows": int(self.tmdb_match_min_rows),
            "latency_threshold_seconds": float(self.latency_threshold_seconds),
            "latency_percentile": float(self.latency_percentile),
            "latency_min_samples": int(self.latency_min_samples),
            "latency_min_rating_count": self.latency_min_rating_count,
        }


def _benchmark_ndcg_values(
    source: BenchmarkResult | Mapping[str, Any],
) -> dict[str, float | None]:
    if isinstance(source, BenchmarkResult):
        return {
            _normalize_name(name): float(metrics.ndcg_at_10)
            for name, metrics in source.metrics.items()
        }
    if not isinstance(source, Mapping):
        raise ValueError("benchmark source must be a BenchmarkResult or mapping")
    raw_metrics: object = source.get("metrics", source)
    if not isinstance(raw_metrics, Mapping):
        raise ValueError("benchmark report 'metrics' must be a mapping")
    values: dict[str, float | None] = {}
    for raw_name, raw_value in raw_metrics.items():
        if not isinstance(raw_name, str):
            continue
        ndcg: object
        if isinstance(raw_value, Mapping):
            ndcg = raw_value.get("ndcg_at_10", raw_value.get("ndcg"))
        else:
            ndcg = getattr(raw_value, "ndcg_at_10", None)
        values[_normalize_name(raw_name)] = _as_finite_float(ndcg)
    return values


def evaluate_hybrid_ndcg_gate(
    benchmark: BenchmarkResult | Mapping[str, Any],
    *,
    margin: float = DEFAULT_HYBRID_MARGIN,
    baseline_models: Sequence[str] = (MODEL_CONTENT_ONLY, MODEL_CF_ONLY),
) -> GateResult:
    """Gate that hybrid NDCG@10 strictly exceeds the best single component."""
    resolved_margin = _require_finite(margin, name="margin")
    if resolved_margin < 0.0:
        raise ValueError("margin must be >= 0")
    baselines = tuple(_normalize_name(name) for name in baseline_models)
    if not baselines:
        raise ValueError("baseline_models must contain at least one model")
    if MODEL_HYBRID in baselines:
        raise ValueError("baseline_models must not include the hybrid model")

    ndcgs = _benchmark_ndcg_values(benchmark)
    missing = [
        name for name in (MODEL_HYBRID, *baselines) if ndcgs.get(name) is None
    ]
    if missing:
        return GateResult(
            name=GATE_HYBRID_NDCG,
            passed=False,
            actual=ndcgs.get(MODEL_HYBRID),
            threshold=None,
            comparison=">",
            details={
                "reason": "benchmark is missing required finite NDCG values",
                "missing_models": missing,
                "models": ndcgs,
                "margin": resolved_margin,
            },
        )

    hybrid_ndcg = float(ndcgs[MODEL_HYBRID])  # type: ignore[arg-type]
    best_name = sorted(
        baselines,
        key=lambda name: (-float(ndcgs[name]), name),  # type: ignore[arg-type]
    )[0]
    best_ndcg = float(ndcgs[best_name])  # type: ignore[arg-type]
    threshold = best_ndcg + resolved_margin
    passed = hybrid_ndcg > threshold
    return GateResult(
        name=GATE_HYBRID_NDCG,
        passed=passed,
        actual=hybrid_ndcg,
        threshold=threshold,
        comparison=">",
        details={
            "hybrid_model": MODEL_HYBRID,
            "hybrid_ndcg_at_10": hybrid_ndcg,
            "best_single_model": best_name,
            "best_single_ndcg_at_10": best_ndcg,
            "margin": resolved_margin,
            "models": ndcgs,
        },
    )


@dataclass(frozen=True)
class UserCalibrationRecord:
    """Held-out probabilities and outcomes for one user's profile."""

    user_id: int | str
    rating_count: int
    probabilities: Sequence[float]
    outcomes: Sequence[int]


def _validate_calibration_record(record: UserCalibrationRecord) -> None:
    _require_positive_int(record.rating_count, name="rating_count")
    if len(record.probabilities) != len(record.outcomes):
        raise ValueError(
            f"user {record.user_id}: probabilities and outcomes must have the same length"
        )


def _calibration_records_from_benchmark(
    source: BenchmarkResult,
    model: str,
) -> list[UserCalibrationRecord]:
    records: list[UserCalibrationRecord] = []
    for user in source.users:
        sample = user.probability_samples.get(model)
        if sample is None:
            continue
        records.append(
            UserCalibrationRecord(
                user_id=user.user_id,
                rating_count=user.total_ratings,
                probabilities=sample.probabilities,
                outcomes=sample.outcomes,
            )
        )
    return records


def _calibration_records_from_mapping(
    source: Mapping[str, Any],
    model: str,
) -> list[UserCalibrationRecord]:
    raw_users = source.get("per_user", source.get("users"))
    if not isinstance(raw_users, list):
        return []
    records: list[UserCalibrationRecord] = []
    for raw_user in raw_users:
        if not isinstance(raw_user, Mapping):
            continue
        raw_models = raw_user.get("models")
        if not isinstance(raw_models, Mapping):
            continue
        model_entry: object = None
        for raw_name, raw_value in raw_models.items():
            if isinstance(raw_name, str) and _normalize_name(raw_name) == model:
                model_entry = raw_value
                break
        if not isinstance(model_entry, Mapping):
            continue
        raw_probabilities = model_entry.get("probabilities")
        raw_outcomes = model_entry.get("outcomes")
        if not isinstance(raw_probabilities, list) or not isinstance(raw_outcomes, list):
            continue
        raw_rating_count = raw_user.get("total_ratings")
        if raw_rating_count is None:
            train = raw_user.get("train_ratings")
            test = raw_user.get("test_ratings")
            if isinstance(train, int) and not isinstance(train, bool) and isinstance(
                test, int
            ) and not isinstance(test, bool):
                raw_rating_count = train + test
        if (
            isinstance(raw_rating_count, bool)
            or not isinstance(raw_rating_count, int)
            or raw_rating_count < 1
        ):
            continue
        try:
            probabilities = [float(value) for value in raw_probabilities]
            outcomes = [int(value) for value in raw_outcomes]
        except (TypeError, ValueError):
            continue
        if len(probabilities) != len(outcomes):
            continue
        records.append(
            UserCalibrationRecord(
                user_id=raw_user.get("user_id", len(records)),
                rating_count=raw_rating_count,
                probabilities=probabilities,
                outcomes=outcomes,
            )
        )
    return records


def evaluate_aggregate_ece_gate(
    source: BenchmarkResult
    | Mapping[str, Any]
    | Sequence[UserCalibrationRecord]
    | None,
    *,
    threshold: float = DEFAULT_AGGREGATE_ECE_THRESHOLD,
    min_user_ratings: int = DEFAULT_AGGREGATE_ECE_MIN_USER_RATINGS,
    model: str = MODEL_HYBRID,
    n_bins: int | None = None,
) -> GateResult:
    """Gate that aggregate ECE is <= 0.05 for users with at least 50 ratings."""
    resolved_threshold = _require_finite(threshold, name="threshold")
    if not 0.0 <= resolved_threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    _require_positive_int(min_user_ratings, name="min_user_ratings")
    resolved_model = _normalize_name(model)
    if n_bins is not None:
        _require_positive_int(n_bins, name="n_bins")

    if source is None:
        return GateResult(
            name=GATE_AGGREGATE_ECE,
            passed=False,
            actual=None,
            threshold=resolved_threshold,
            comparison="<=",
            details={
                "reason": "benchmark report was not provided",
                "model": resolved_model,
                "min_user_ratings": min_user_ratings,
            },
        )

    resolved_bins = n_bins
    if isinstance(source, BenchmarkResult):
        records = _calibration_records_from_benchmark(source, resolved_model)
        if resolved_bins is None:
            resolved_bins = source.config.ece_bins
    elif isinstance(source, Mapping):
        records = _calibration_records_from_mapping(source, resolved_model)
        if resolved_bins is None:
            raw_config = source.get("config")
            raw_bins = (
                raw_config.get("ece_bins")
                if isinstance(raw_config, Mapping)
                else None
            )
            resolved_bins = (
                raw_bins
                if isinstance(raw_bins, int)
                and not isinstance(raw_bins, bool)
                and raw_bins >= 1
                else 10
            )
    elif isinstance(source, Sequence) and not isinstance(source, str | bytes):
        records = list(source)
        if any(not isinstance(record, UserCalibrationRecord) for record in records):
            raise ValueError("source sequence must contain UserCalibrationRecord objects")
        if resolved_bins is None:
            resolved_bins = 10
    else:
        raise ValueError("unsupported aggregate ECE source")

    resolved_bins = 10 if resolved_bins is None else resolved_bins
    for record in records:
        _validate_calibration_record(record)

    qualifying = [
        record for record in records if record.rating_count >= min_user_ratings
    ]
    probabilities: list[float] = []
    outcomes: list[int] = []
    qualifying_with_predictions = 0
    for record in qualifying:
        probabilities.extend(float(value) for value in record.probabilities)
        outcomes.extend(int(value) for value in record.outcomes)
        if len(record.probabilities) > 0:
            qualifying_with_predictions += 1

    if not probabilities:
        return GateResult(
            name=GATE_AGGREGATE_ECE,
            passed=False,
            actual=None,
            threshold=resolved_threshold,
            comparison="<=",
            details={
                "reason": (
                    "no users with at least the required rating count and held-out "
                    "predictions were available"
                ),
                "model": resolved_model,
                "min_user_ratings": min_user_ratings,
                "qualifying_users": qualifying_with_predictions,
                "total_users": len(records),
            },
        )

    ece = expected_calibration_error(
        probabilities, outcomes, n_bins=resolved_bins
    )
    return GateResult(
        name=GATE_AGGREGATE_ECE,
        passed=ece <= resolved_threshold,
        actual=ece,
        threshold=resolved_threshold,
        comparison="<=",
        details={
            "model": resolved_model,
            "min_user_ratings": min_user_ratings,
            "qualifying_users": qualifying_with_predictions,
            "total_users": len(records),
            "observations": len(probabilities),
            "ece_bins": resolved_bins,
        },
    )


def _match_counts(
    source: object,
    total: int | None,
    excluded: int,
) -> tuple[int | None, int | None, int]:
    if isinstance(source, int | float) and not isinstance(source, bool):
        if total is None:
            return None, None, excluded
        if not isinstance(source, int) or isinstance(source, bool):
            raise ValueError("matched count must be an integer")
        return source, total, excluded
    if isinstance(source, Mapping):
        raw = source
        if isinstance(raw.get("counts"), Mapping):
            raw = raw["counts"]
        raw_matched = raw.get("matched")
        raw_total = raw.get("total", total)
        raw_excluded = raw.get("excluded", excluded)
        if (
            isinstance(raw_matched, bool)
            or not isinstance(raw_matched, int)
            or isinstance(raw_total, bool)
            or not isinstance(raw_total, int)
            or isinstance(raw_excluded, bool)
            or not isinstance(raw_excluded, int)
        ):
            raise ValueError("match mapping must contain integer matched and total counts")
        return raw_matched, raw_total, raw_excluded
    if hasattr(source, "matched") and hasattr(source, "total"):
        count_like = cast(Any, source)
        raw_matched = count_like.matched
        raw_total = count_like.total
        raw_excluded = count_like.excluded if hasattr(source, "excluded") else excluded
        if (
            isinstance(raw_matched, bool)
            or not isinstance(raw_matched, int)
            or isinstance(raw_total, bool)
            or not isinstance(raw_total, int)
            or isinstance(raw_excluded, bool)
            or not isinstance(raw_excluded, int)
        ):
            raise ValueError("match counts must be integers")
        return raw_matched, raw_total, raw_excluded
    if isinstance(source, Sequence) and not isinstance(source, str | bytes):
        items = list(source)
        raw_excluded = excluded
        matched = 0
        for item in items:
            if isinstance(item, bool):
                matched += int(item)
            elif isinstance(item, str):
                if _normalize_name(item) in {
                    MatchStatus.MATCHED.value,
                    MatchStatus.MANUAL.value,
                }:
                    matched += 1
            elif isinstance(item, Mapping):
                status = item.get("status")
                if isinstance(status, str):
                    if _normalize_name(status) in {
                    MatchStatus.MATCHED.value,
                    MatchStatus.MANUAL.value,
                }:
                        matched += 1
                elif bool(item.get("matched", False)):
                    matched += 1
                if bool(item.get("excluded", False)):
                    raw_excluded += 1
            else:
                raise ValueError("unsupported match record entry")
        return matched, len(items), raw_excluded
    return None, None, excluded


def evaluate_tmdb_match_gate(
    source: object,
    total: int | None = None,
    *,
    threshold: float = DEFAULT_TMDB_MATCH_THRESHOLD,
    excluded: int = 0,
    min_rows: int = 1,
) -> GateResult:
    """Gate that TMDB match rate is at least 95% on test exports."""
    resolved_threshold = _require_finite(threshold, name="threshold")
    if not 0.0 <= resolved_threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    if isinstance(excluded, bool) or not isinstance(excluded, int) or excluded < 0:
        raise ValueError("excluded must be an integer >= 0")
    _require_positive_int(min_rows, name="min_rows")
    if total is not None and (
        isinstance(total, bool) or not isinstance(total, int) or total < 0
    ):
        raise ValueError("total must be an integer >= 0")

    try:
        matched, resolved_total, resolved_excluded = _match_counts(
            source, total, excluded
        )
    except ValueError as exc:
        return GateResult(
            name=GATE_TMDB_MATCH,
            passed=False,
            actual=None,
            threshold=resolved_threshold,
            comparison=">=",
            details={"reason": str(exc)},
        )
    if matched is None or resolved_total is None:
        return GateResult(
            name=GATE_TMDB_MATCH,
            passed=False,
            actual=None,
            threshold=resolved_threshold,
            comparison=">=",
            details={"reason": "TMDB match counts were not provided"},
        )
    if matched < 0 or resolved_total < 0 or resolved_excluded < 0:
        raise ValueError("match counts must be non-negative")
    denominator = resolved_total - resolved_excluded
    if denominator <= 0 or denominator < min_rows:
        return GateResult(
            name=GATE_TMDB_MATCH,
            passed=False,
            actual=None,
            threshold=resolved_threshold,
            comparison=">=",
            details={
                "reason": "not enough matchable rows to evaluate the gate",
                "matched": matched,
                "total": resolved_total,
                "excluded": resolved_excluded,
                "denominator": denominator,
                "min_rows": min_rows,
            },
        )
    if matched > denominator:
        raise ValueError("matched count cannot exceed matchable rows")

    rate = float(matched / denominator)
    return GateResult(
        name=GATE_TMDB_MATCH,
        passed=rate >= resolved_threshold,
        actual=rate,
        threshold=resolved_threshold,
        comparison=">=",
        details={
            "matched": matched,
            "total": resolved_total,
            "excluded": resolved_excluded,
            "denominator": denominator,
            "unmatched": denominator - matched,
            "min_rows": min_rows,
        },
    )


def latency_percentile(
    durations_seconds: ArrayLike, *, percentile: float = DEFAULT_LATENCY_PERCENTILE
) -> float:
    """Return a latency percentile in seconds using linear interpolation."""
    resolved_percentile = _require_finite(percentile, name="percentile")
    if not 0.0 < resolved_percentile <= 100.0:
        raise ValueError("percentile must be between 0 and 100")
    values = np.asarray(durations_seconds, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("durations must be one-dimensional")
    if values.size == 0:
        raise ValueError("at least one duration is required")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("durations must be finite non-negative seconds")
    return float(np.percentile(values, resolved_percentile, method="linear"))


def _extract_latency_inputs(
    source: Sequence[float] | ArrayLike | Mapping[str, Any],
    rating_count: int | None,
) -> tuple[list[float], int | None]:
    if isinstance(source, Mapping):
        resolved_rating_count = rating_count
        raw_rating_count = source.get("rating_count")
        if resolved_rating_count is None and isinstance(raw_rating_count, int) and not isinstance(
            raw_rating_count, bool
        ):
            resolved_rating_count = raw_rating_count
        raw_durations: object = None
        for key in (
            "durations_seconds",
            "latencies_seconds",
            "samples_seconds",
            "durations",
        ):
            candidate = source.get(key)
            if candidate is not None:
                raw_durations = candidate
                break
        if raw_durations is None and "durations_ms" in source:
            raw_millis = source.get("durations_ms")
            if isinstance(raw_millis, Sequence) and not isinstance(raw_millis, str | bytes):
                return [float(value) / 1000.0 for value in raw_millis], resolved_rating_count
        if raw_durations is None:
            raise ValueError("latency report is missing durations_seconds")
        if not isinstance(raw_durations, Sequence) or isinstance(
            raw_durations, str | bytes
        ):
            raise ValueError("durations_seconds must be a list of numbers")
        return [float(value) for value in raw_durations], resolved_rating_count
    if isinstance(source, (Sequence, np.ndarray)) and not isinstance(
        source, str | bytes
    ):
        return [float(value) for value in source], rating_count
    raise ValueError("latency source must be a sequence or mapping")


def evaluate_latency_gate(
    durations_seconds: Sequence[float] | ArrayLike | Mapping[str, Any] | None,
    *,
    threshold_seconds: float = DEFAULT_LATENCY_THRESHOLD_SECONDS,
    percentile: float = DEFAULT_LATENCY_PERCENTILE,
    min_samples: int = 1,
    rating_count: int | None = None,
    min_rating_count: int | None = None,
) -> GateResult:
    """Gate that top-20 readiness p95 latency is under 20 seconds at 1,000 ratings."""
    resolved_threshold = _require_finite(
        threshold_seconds, name="threshold_seconds"
    )
    if resolved_threshold <= 0.0:
        raise ValueError("threshold_seconds must be > 0")
    resolved_percentile = _require_finite(percentile, name="percentile")
    if not 0.0 < resolved_percentile <= 100.0:
        raise ValueError("percentile must be between 0 and 100")
    _require_positive_int(min_samples, name="min_samples")
    if rating_count is not None:
        _require_positive_int(rating_count, name="rating_count")
    if min_rating_count is not None:
        _require_positive_int(min_rating_count, name="min_rating_count")

    if durations_seconds is None:
        return GateResult(
            name=GATE_LATENCY,
            passed=False,
            actual=None,
            threshold=resolved_threshold,
            comparison="<",
            details={
                "reason": "latency measurements were not provided",
                "percentile": resolved_percentile,
                "threshold_seconds": resolved_threshold,
                "rating_count": rating_count,
                "min_rating_count": min_rating_count,
            },
        )
    try:
        durations, resolved_rating_count = _extract_latency_inputs(
            durations_seconds, rating_count
        )
        p95 = latency_percentile(durations, percentile=resolved_percentile)
    except (TypeError, ValueError) as exc:
        return GateResult(
            name=GATE_LATENCY,
            passed=False,
            actual=None,
            threshold=resolved_threshold,
            comparison="<",
            details={
                "reason": str(exc),
                "percentile": resolved_percentile,
                "rating_count": rating_count,
            },
        )

    if len(durations) < min_samples:
        return GateResult(
            name=GATE_LATENCY,
            passed=False,
            actual=p95,
            threshold=resolved_threshold,
            comparison="<",
            details={
                "reason": "not enough latency samples",
                "sample_count": len(durations),
                "min_samples": min_samples,
                "percentile": resolved_percentile,
                "rating_count": resolved_rating_count,
            },
        )
    if min_rating_count is not None and (
        resolved_rating_count is None or resolved_rating_count < min_rating_count
    ):
        return GateResult(
            name=GATE_LATENCY,
            passed=False,
            actual=p95,
            threshold=resolved_threshold,
            comparison="<",
            details={
                "reason": "latency workload is smaller than the required rating count",
                "sample_count": len(durations),
                "percentile": resolved_percentile,
                "rating_count": resolved_rating_count,
                "min_rating_count": min_rating_count,
            },
        )

    return GateResult(
        name=GATE_LATENCY,
        passed=p95 < resolved_threshold,
        actual=p95,
        threshold=resolved_threshold,
        comparison="<",
        details={
            "sample_count": len(durations),
            "percentile": resolved_percentile,
            "rating_count": resolved_rating_count,
            "min_samples": min_samples,
            "min_rating_count": min_rating_count,
        },
    )


def evaluate_release_gates(
    benchmark: BenchmarkResult | Mapping[str, Any] | None = None,
    *,
    tmdb_match: object | None = None,
    tmdb_total: int | None = None,
    tmdb_excluded: int = 0,
    latency_seconds: Sequence[float] | Mapping[str, Any] | None = None,
    latency_rating_count: int | None = None,
    config: ReleaseGateConfig | None = None,
    generated_at: datetime | None = None,
) -> GateReport:
    """Evaluate all four release gates, failing closed on missing evidence."""
    resolved = config if config is not None else ReleaseGateConfig()
    hybrid_gate = (
        evaluate_hybrid_ndcg_gate(benchmark, margin=resolved.hybrid_margin)
        if benchmark is not None
        else GateResult(
            name=GATE_HYBRID_NDCG,
            passed=False,
            actual=None,
            threshold=None,
            comparison=">",
            details={"reason": "benchmark report was not provided"},
        )
    )
    ece_gate = evaluate_aggregate_ece_gate(
        benchmark,
        threshold=resolved.aggregate_ece_threshold,
        min_user_ratings=resolved.aggregate_ece_min_user_ratings,
        model=resolved.aggregate_ece_model,
        n_bins=resolved.aggregate_ece_bins,
    )
    match_gate = (
        evaluate_tmdb_match_gate(
            tmdb_match,
            tmdb_total,
            threshold=resolved.tmdb_match_threshold,
            excluded=tmdb_excluded,
            min_rows=resolved.tmdb_match_min_rows,
        )
        if tmdb_match is not None
        else GateResult(
            name=GATE_TMDB_MATCH,
            passed=False,
            actual=None,
            threshold=float(resolved.tmdb_match_threshold),
            comparison=">=",
            details={"reason": "TMDB match counts were not provided"},
        )
    )
    latency_gate = evaluate_latency_gate(
        latency_seconds,
        threshold_seconds=resolved.latency_threshold_seconds,
        percentile=resolved.latency_percentile,
        min_samples=resolved.latency_min_samples,
        rating_count=latency_rating_count,
        min_rating_count=resolved.latency_min_rating_count,
    )
    timestamp = datetime.now(UTC) if generated_at is None else generated_at
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("generated_at must be timezone-aware")
    return GateReport(
        gates=(hybrid_gate, ece_gate, match_gate, latency_gate),
        generated_at=timestamp.astimezone(UTC),
    )


run_release_gates = evaluate_release_gates


if __name__ == "__main__":
    from letty.evaluation.gates_cli import main

    raise SystemExit(main())
