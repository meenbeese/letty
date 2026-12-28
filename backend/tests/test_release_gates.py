from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from letty.evaluation import (
    GateReport,
    ReleaseGateConfig,
    UserCalibrationRecord,
    evaluate_aggregate_ece_gate,
    evaluate_hybrid_ndcg_gate,
    evaluate_latency_gate,
    evaluate_release_gates,
    evaluate_tmdb_match_gate,
    latency_percentile,
    write_gate_report,
)
from letty.evaluation.gates_cli import main as gates_main


def _benchmark_payload(
    *,
    hybrid: float = 0.6,
    content: float = 0.4,
    cf: float = 0.5,
    total_ratings: int = 60,
    probabilities: list[float] | None = None,
    outcomes: list[int] | None = None,
) -> dict[str, object]:
    probs = [0.5, 0.5] if probabilities is None else probabilities
    labels = [0, 1] if outcomes is None else outcomes
    model_entry = {
        "ndcg_at_10": 0.5,
        "recall_at_20": 0.5,
        "probabilities": probs,
        "outcomes": labels,
    }
    return {
        "schema_version": "offline-evaluation-v1",
        "config": {"ece_bins": 10},
        "metrics": {
            "popularity": {"ndcg_at_10": 0.3},
            "content_only": {"ndcg_at_10": content},
            "cf_only": {"ndcg_at_10": cf},
            "hybrid": {"ndcg_at_10": hybrid},
        },
        "per_user": [
            {
                "user_id": 1,
                "total_ratings": total_ratings,
                "train_ratings": total_ratings - len(labels),
                "test_ratings": len(labels),
                "models": {
                    "popularity": model_entry,
                    "content_only": model_entry,
                    "cf_only": model_entry,
                    "hybrid": model_entry,
                },
            }
        ],
    }


def test_hybrid_ndcg_gate_requires_strictly_beating_best_component() -> None:
    passing = evaluate_hybrid_ndcg_gate(_benchmark_payload())
    assert passing.passed is True
    assert passing.actual == pytest.approx(0.6)
    assert passing.threshold == pytest.approx(0.5)
    assert passing.details["best_single_model"] == "cf_only"
    assert passing.comparison == ">"

    tied = evaluate_hybrid_ndcg_gate(_benchmark_payload(hybrid=0.5, cf=0.5))
    assert tied.passed is False
    assert tied.actual == pytest.approx(0.5)
    assert tied.threshold == pytest.approx(0.5)

    worse = evaluate_hybrid_ndcg_gate(_benchmark_payload(hybrid=0.45, cf=0.5))
    assert worse.passed is False

    margin = evaluate_hybrid_ndcg_gate(
        _benchmark_payload(hybrid=0.55, cf=0.5), margin=0.05
    )
    assert margin.passed is False
    assert margin.threshold == pytest.approx(0.55)

    missing = evaluate_hybrid_ndcg_gate(
        {"metrics": {"hybrid": {"ndcg_at_10": 0.9}}}
    )
    assert missing.passed is False
    assert missing.actual == pytest.approx(0.9)
    assert missing.details["missing_models"] == ["content_only", "cf_only"]


def test_aggregate_ece_gate_filters_users_by_rating_count() -> None:
    records = [
        UserCalibrationRecord(
            user_id=1,
            rating_count=60,
            probabilities=[0.5, 0.5, 0.5, 0.5],
            outcomes=[0, 1, 0, 1],
        ),
        UserCalibrationRecord(
            user_id=2,
            rating_count=49,
            probabilities=[1.0, 1.0],
            outcomes=[0, 0],
        ),
    ]
    gate = evaluate_aggregate_ece_gate(
        records, threshold=0.05, min_user_ratings=50
    )
    assert gate.passed is True
    assert gate.actual == pytest.approx(0.0)
    assert gate.threshold == pytest.approx(0.05)
    assert gate.details["qualifying_users"] == 1
    assert gate.details["total_users"] == 2

    bad = evaluate_aggregate_ece_gate(
        [
            UserCalibrationRecord(
                user_id=1,
                rating_count=50,
                probabilities=[0.9] * 10,
                outcomes=[0] * 10,
            )
        ]
    )
    assert bad.passed is False
    assert bad.actual == pytest.approx(0.9)

    insufficient = evaluate_aggregate_ece_gate(
        [records[1]], min_user_ratings=50
    )
    assert insufficient.passed is False
    assert insufficient.actual is None
    assert "reason" in insufficient.details

    from_report = evaluate_aggregate_ece_gate(
        _benchmark_payload(
            total_ratings=50,
            probabilities=[0.9] * 10,
            outcomes=[0] * 10,
        )
    )
    assert from_report.passed is False
    assert from_report.actual == pytest.approx(0.9)

    with pytest.raises(ValueError, match="same length"):
        evaluate_aggregate_ece_gate(
            [
                UserCalibrationRecord(
                    user_id=1,
                    rating_count=60,
                    probabilities=[0.5],
                    outcomes=[0, 1],
                )
            ]
        )


def test_tmdb_match_gate() -> None:
    passing = evaluate_tmdb_match_gate(95, 100)
    assert passing.passed is True
    assert passing.actual == pytest.approx(0.95)
    assert passing.threshold == pytest.approx(0.95)
    assert passing.comparison == ">="

    failing = evaluate_tmdb_match_gate(94, 100)
    assert failing.passed is False
    assert failing.actual == pytest.approx(0.94)

    from_counts = evaluate_tmdb_match_gate(
        {"total": 100, "matched": 96, "ambiguous": 2, "unmatched": 2}
    )
    assert from_counts.passed is True
    assert from_counts.details["matched"] == 96

    from_response = evaluate_tmdb_match_gate(
        {"counts": {"total": 100, "matched": 95}}
    )
    assert from_response.passed is True

    statuses = ["matched"] * 19 + ["unmatched"]
    assert evaluate_tmdb_match_gate(statuses).passed is True
    assert evaluate_tmdb_match_gate(statuses + ["ambiguous"]).passed is False

    excluded = evaluate_tmdb_match_gate(95, 100, excluded=5)
    assert excluded.passed is True
    assert excluded.details["denominator"] == 95

    empty = evaluate_tmdb_match_gate(0, 0)
    assert empty.passed is False
    assert empty.actual is None


def test_latency_gate_uses_p95_and_workload_guard() -> None:
    assert latency_percentile([1.0, 2.0, 3.0, 4.0, 5.0], percentile=95.0) == pytest.approx(
        4.8
    )
    passing = evaluate_latency_gate(
        [10.0, 12.0, 15.0, 18.0, 19.5],
        threshold_seconds=20.0,
        rating_count=1000,
        min_rating_count=1000,
    )
    assert passing.passed is True
    assert passing.actual == pytest.approx(19.2)

    failing = evaluate_latency_gate(
        [10.0, 12.0, 15.0, 18.0, 19.5, 25.0],
        threshold_seconds=20.0,
        rating_count=1000,
    )
    assert failing.passed is False
    assert failing.actual > 20.0

    boundary = evaluate_latency_gate([20.0], threshold_seconds=20.0)
    assert boundary.passed is False

    mapping = {"durations_seconds": [5.0, 6.0], "rating_count": 1000}
    assert evaluate_latency_gate(mapping).passed is True
    too_small = evaluate_latency_gate(
        {"durations_seconds": [5.0, 6.0], "rating_count": 100}, min_rating_count=1000
    )
    assert too_small.passed is False
    assert "workload" in str(too_small.details["reason"])

    assert evaluate_latency_gate(None).passed is False


def test_evaluate_release_gates_reports_and_exports_json(tmp_path: Path) -> None:
    report = evaluate_release_gates(
        _benchmark_payload(),
        tmdb_match={"matched": 96, "total": 100},
        latency_seconds=[5.0, 6.0, 7.0],
        latency_rating_count=1000,
        config=ReleaseGateConfig(latency_min_rating_count=1000),
        generated_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert isinstance(report, GateReport)
    assert report.passed is True
    assert [gate.name for gate in report.gates] == [
        "hybrid_ndcg",
        "aggregate_ece",
        "tmdb_match",
        "latency",
    ]
    assert report["hybrid-ndcg"].passed is True
    assert report.failed_gates == ()

    destination = write_gate_report(report, tmp_path / "reports" / "gates.json")
    payload = json.loads(destination.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "release-gates-v1"
    assert payload["passed"] is True
    assert payload["summary"] == {
        "total": 4,
        "passed": 4,
        "failed": 0,
        "failed_gates": [],
    }
    assert payload["gates"]["latency"]["passed"] is True
    assert payload["gates"]["latency"]["actual"] == pytest.approx(6.9)

    missing = evaluate_release_gates(None)
    assert missing.passed is False
    assert set(missing.failed_gates) == {
        "hybrid_ndcg",
        "aggregate_ece",
        "tmdb_match",
        "latency",
    }


def test_release_gate_cli_writes_report_and_reflects_failures(tmp_path: Path) -> None:
    benchmark_path = tmp_path / "benchmark.json"
    match_path = tmp_path / "match.json"
    latency_path = tmp_path / "latency.json"
    output_path = tmp_path / "gates.json"
    benchmark_path.write_text(
        json.dumps(_benchmark_payload()), encoding="utf-8"
    )
    match_path.write_text(
        json.dumps({"matched": 96, "total": 100}), encoding="utf-8"
    )
    latency_path.write_text(
        json.dumps({"durations_seconds": [4.0, 5.0], "rating_count": 1000}),
        encoding="utf-8",
    )

    code = gates_main(
        [
            "--benchmark-report",
            str(benchmark_path),
            "--match-report",
            str(match_path),
            "--latency-report",
            str(latency_path),
            "--latency-min-rating-count",
            "1000",
            "--output",
            str(output_path),
        ]
    )
    assert code == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["passed"] is True

    latency_path.write_text(json.dumps([25.0, 26.0]), encoding="utf-8")
    code = gates_main(
        [
            "--benchmark-report",
            str(benchmark_path),
            "--match-report",
            str(match_path),
            "--latency-report",
            str(latency_path),
            "--latency-rating-count",
            "1000",
            "--latency-min-rating-count",
            "1000",
            "--output",
            str(output_path),
        ]
    )
    assert code == 1
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["passed"] is False
    assert payload["gates"]["latency"]["passed"] is False
