"""Command-line runner that evaluates release gates and exports JSON results."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from letty.evaluation.gates import (
    GateReport,
    ReleaseGateConfig,
    evaluate_release_gates,
    write_gate_report,
)


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SystemExit(f"could not read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{path} is not valid JSON: {exc}") from exc


def _parse_latency_arg(raw: str) -> list[float]:
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    try:
        return [float(part) for part in parts]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "latency seconds must be comma-separated numbers"
        ) from exc


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Letty's release gates: hybrid NDCG@10, aggregate ECE, TMDB "
            "match rate, and top-20 latency. Exits non-zero when any gate fails."
        )
    )
    parser.add_argument(
        "--benchmark-report",
        type=Path,
        default=None,
        help="Offline evaluation JSON report produced by python -m letty.evaluation",
    )
    parser.add_argument(
        "--match-report",
        type=Path,
        default=None,
        help="JSON with TMDB match counts (e.g. {matched, total}) or statuses",
    )
    parser.add_argument("--tmdb-matched", type=int, default=None)
    parser.add_argument("--tmdb-total", type=int, default=None)
    parser.add_argument("--tmdb-excluded", type=int, default=0)
    parser.add_argument(
        "--latency-report",
        type=Path,
        default=None,
        help='JSON list of seconds or object with "durations_seconds"',
    )
    parser.add_argument(
        "--latency-seconds",
        type=_parse_latency_arg,
        default=None,
        help="Comma-separated observed top-20 readiness latency samples in seconds",
    )
    parser.add_argument("--latency-rating-count", type=int, default=None)
    parser.add_argument("--hybrid-margin", type=float, default=0.0)
    parser.add_argument("--ece-threshold", type=float, default=0.05)
    parser.add_argument("--ece-min-ratings", type=int, default=50)
    parser.add_argument("--ece-model", default="hybrid")
    parser.add_argument("--ece-bins", type=int, default=10)
    parser.add_argument("--match-threshold", type=float, default=0.95)
    parser.add_argument("--latency-threshold", type=float, default=20.0)
    parser.add_argument("--latency-percentile", type=float, default=95.0)
    parser.add_argument("--latency-min-samples", type=int, default=1)
    parser.add_argument("--latency-min-rating-count", type=int, default=1000)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write the gate JSON report to this path",
    )
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="Print the full gate JSON report to stdout",
    )
    return parser.parse_args(argv)


def _format_value(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _print_report(report: GateReport) -> None:
    print(f"Release gates: {'PASSED' if report.passed else 'FAILED'}")
    header = f"{'gate':<16} {'status':<7} {'actual':>10} {'threshold':>11} {'cmp':<4}"
    print(header)
    print("-" * len(header))
    for gate in report.gates:
        print(
            f"{gate.name:<16} {gate.status:<7} "
            f"{_format_value(gate.actual):>10} "
            f"{_format_value(gate.threshold):>11} "
            f"{gate.comparison:<4}"
        )
        reason = gate.details.get("reason")
        if isinstance(reason, str):
            print(f"  reason: {reason}")


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    benchmark = (
        _load_json(args.benchmark_report)
        if args.benchmark_report is not None
        else None
    )
    if args.match_report is not None:
        match_source: object | None = _load_json(args.match_report)
        match_total = args.tmdb_total
    elif args.tmdb_matched is not None:
        match_source = args.tmdb_matched
        match_total = args.tmdb_total
    else:
        match_source = None
        match_total = args.tmdb_total

    if args.latency_report is not None:
        latency_source: object | None = _load_json(args.latency_report)
    elif args.latency_seconds is not None:
        latency_source = args.latency_seconds
    else:
        latency_source = None

    config = ReleaseGateConfig(
        hybrid_margin=args.hybrid_margin,
        aggregate_ece_threshold=args.ece_threshold,
        aggregate_ece_min_user_ratings=args.ece_min_ratings,
        aggregate_ece_model=args.ece_model,
        aggregate_ece_bins=args.ece_bins,
        tmdb_match_threshold=args.match_threshold,
        latency_threshold_seconds=args.latency_threshold,
        latency_percentile=args.latency_percentile,
        latency_min_samples=args.latency_min_samples,
        latency_min_rating_count=args.latency_min_rating_count,
    )
    report = evaluate_release_gates(
        benchmark,
        tmdb_match=match_source,
        tmdb_total=match_total,
        tmdb_excluded=args.tmdb_excluded,
        latency_seconds=latency_source,  # type: ignore[arg-type]
        latency_rating_count=args.latency_rating_count,
        config=config,
    )
    _print_report(report)
    if args.output is not None:
        write_gate_report(report, args.output)
        print(f"Wrote gate report to {args.output}")
    if args.print_json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0 if report.passed else 1
