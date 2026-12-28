"""Persist and serve per-session in-app backtest reports."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy.orm import Session

from letty.catalogue import LoadedCatalogue
from letty.evaluation.backtest import (
    BACKTEST_SCHEMA_VERSION,
    InAppBacktestConfig,
    backtest_fingerprint,
    run_in_app_backtest,
)
from letty.modeling.calibration import ReliabilityCurve
from letty.models import SessionRecord


def persisted_backtest(session: SessionRecord) -> dict[str, Any] | None:
    """Return the persisted backtest report for a session, if one exists."""
    raw = (session.metadata_json or {}).get("backtest")
    return dict(raw) if isinstance(raw, dict) else None


def _report_is_current(
    report: object,
    session: SessionRecord,
    catalogue: LoadedCatalogue,
    config: InAppBacktestConfig,
) -> bool:
    if not isinstance(report, dict):
        return False
    if report.get("schema_version") != BACKTEST_SCHEMA_VERSION:
        return False
    if not isinstance(report.get("generated_at"), str):
        return False
    if report.get("fingerprint") != backtest_fingerprint(session.films):
        return False
    if report.get("config") != config.to_dict():
        return False
    versions = report.get("artifact_versions")
    if not isinstance(versions, dict):
        return False
    return versions.get("catalogue") == catalogue.manifest.version


def get_or_build_session_backtest(
    db: Session,
    session: SessionRecord,
    *,
    catalogue: LoadedCatalogue,
    reliability_curve: ReliabilityCurve,
    config: InAppBacktestConfig | None = None,
) -> dict[str, Any]:
    """Return the session's cached backtest or compute and persist a fresh report."""
    resolved = config if config is not None else InAppBacktestConfig()
    metadata = dict(session.metadata_json or {})
    existing = metadata.get("backtest")
    if _report_is_current(existing, session, catalogue, resolved):
        assert isinstance(existing, dict)
        return dict(existing)

    result = run_in_app_backtest(
        catalogue,
        session.films,
        reliability_curve=reliability_curve,
        config=resolved,
    )
    report = result.to_dict()
    report["generated_at"] = datetime.now(UTC).isoformat()
    metadata["backtest"] = report
    session.metadata_json = metadata
    db.commit()
    db.refresh(session)
    return dict(report)
