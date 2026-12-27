"""Artifact store error hierarchy."""

from __future__ import annotations


class ArtifactError(Exception):
    """Base class for all artifact storage failures."""


class ArtifactValidationError(ArtifactError, ValueError):
    """An artifact identifier, path, manifest, or payload is invalid."""


class ArtifactNotFoundError(ArtifactError, LookupError):
    """The requested artifact kind, version, or file does not exist."""


class ArtifactAlreadyExistsError(ArtifactError):
    """Published artifact versions are immutable; republishing is rejected."""


class ArtifactExpiredError(ArtifactError):
    """No unexpired artifact version is available for the requested kind."""


class ArtifactIntegrityError(ArtifactError):
    """Stored manifest or payload bytes do not match their recorded checksums."""
