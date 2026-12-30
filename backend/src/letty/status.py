"""Strongly-typed enums for session and film match status.

Session and match status were previously bare ``str`` columns compared against
magic string literals across the codebase. These enums centralise the allowed
values so a typo becomes a type error instead of a silent state mismatch.

They are ``StrEnum`` members, so each member *is* its string value
(``SessionStatus.CREATED == "created"``). This keeps the database columns as
plain ``String`` (no migration required) while giving every comparison and
assignment a single, typed source of truth.
"""

from __future__ import annotations

from enum import StrEnum


class SessionStatus(StrEnum):
    """Lifecycle of a user session."""

    CREATED = "created"
    QUEUED = "queued"
    MATCHING = "matching"
    NEEDS_REVIEW = "needs_review"
    MATCHED = "matched"
    SCORING = "scoring"
    READY = "ready"
    FAILED = "failed"


class MatchStatus(StrEnum):
    """Match state of a single user film."""

    PENDING = "pending"
    MATCHED = "matched"
    MANUAL = "manual"
    IGNORED = "ignored"
    AMBIGUOUS = "ambiguous"
    UNMATCHED = "unmatched"
