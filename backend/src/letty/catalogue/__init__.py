"""Versioned TMDB film catalogue artifacts: features, vectorizer, and candidate edges."""

from letty.catalogue.builder import (
    build_catalogue_artifact,
    build_catalogue_snapshot,
    load_catalogue_artifact,
    publish_catalogue_artifact,
)
from letty.catalogue.models import (
    CATALOGUE_ARTIFACT_KIND,
    CATALOGUE_SCHEMA_VERSION,
    EDGES_FILENAME,
    FILMS_FILENAME,
    MATRIX_FILENAME,
    MAX_TMDB_CACHE_DAYS,
    VECTORIZER_FILENAME,
    CandidateEdge,
    CatalogueConfig,
    CatalogueError,
    CatalogueSnapshot,
    EdgeKind,
    LoadedCatalogue,
    TmdbCatalogueClient,
    default_catalogue_version,
    film_from_details,
)

__all__ = [
    "CATALOGUE_ARTIFACT_KIND",
    "CATALOGUE_SCHEMA_VERSION",
    "EDGES_FILENAME",
    "FILMS_FILENAME",
    "MATRIX_FILENAME",
    "MAX_TMDB_CACHE_DAYS",
    "VECTORIZER_FILENAME",
    "CandidateEdge",
    "CatalogueConfig",
    "CatalogueError",
    "CatalogueSnapshot",
    "EdgeKind",
    "LoadedCatalogue",
    "TmdbCatalogueClient",
    "build_catalogue_artifact",
    "build_catalogue_snapshot",
    "default_catalogue_version",
    "film_from_details",
    "load_catalogue_artifact",
    "publish_catalogue_artifact",
]
