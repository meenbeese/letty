from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from letty.features.film import (
    FilmFeatures,
    categorical_feature_names,
    categorical_groups,
)

TOKEN_GROUPS = (
    "genre",
    "keyword",
    "director",
    "cast",
    "collection",
    "decade",
    "runtime",
    "language",
    "certification",
)
NUMERIC_FEATURES = ("vote_average", "log_vote_count")
SCHEMA_VERSION = "film-features-v1"
NUMERIC_CLIP = 5.0


@dataclass(frozen=True)
class _NumericStats:
    mean: float
    std: float
    present: bool


class NotFittedError(RuntimeError):
    pass


class FilmFeatureVectorizer:
    """Deterministic sparse film encoder with per-feature frequency flooring.

    Categorical features are multi-hot; numeric features are standardized on the fit corpus
    (missing values become 0 after mean imputation). The fitted vocabulary and statistics are
    captured in ``version`` so artifacts can be traced to an exact encoding.
    """

    def __init__(
        self,
        *,
        min_df: int = 3,
        min_df_by_group: dict[str, int] | None = None,
    ) -> None:
        if min_df < 0:
            raise ValueError("min_df must be >= 0")
        self.min_df = min_df
        self.min_df_by_group = dict(min_df_by_group or {})
        for group, floor in self.min_df_by_group.items():
            if group not in TOKEN_GROUPS:
                raise ValueError(f"unknown feature group: {group}")
            if floor < 0:
                raise ValueError("min_df_by_group values must be >= 0")

        self._feature_names: list[str] = []
        self._token_index: dict[str, int] = {}
        self._numeric_stats: dict[str, _NumericStats] = {}
        self._version: str | None = None
        self._n_features = 0

    def _floor(self, group: str) -> int:
        return self.min_df_by_group.get(group, self.min_df)

    @property
    def feature_names(self) -> list[str]:
        self._require_fitted()
        return list(self._feature_names)

    @property
    def n_features(self) -> int:
        self._require_fitted()
        return self._n_features

    @property
    def version(self) -> str:
        self._require_fitted()
        assert self._version is not None
        return self._version

    def _require_fitted(self) -> None:
        if self._version is None:
            raise NotFittedError("FilmFeatureVectorizer has not been fitted")

    def fit(self, films: list[FilmFeatures] | tuple[FilmFeatures, ...]) -> FilmFeatureVectorizer:
        if not films:
            raise ValueError("cannot fit a vectorizer on an empty film list")

        counts: Counter[str] = Counter()
        for film in films:
            counts.update(categorical_feature_names(categorical_groups(film)))

        kept: list[str] = []
        for name in sorted(counts):
            group = name.split(":", 1)[0]
            if counts[name] >= self._floor(group):
                kept.append(name)

        numeric_stats: dict[str, _NumericStats] = {}
        for numeric in NUMERIC_FEATURES:
            values = [
                value for film in films if (value := _numeric_value(film, numeric)) is not None
            ]
            if values:
                array = np.asarray(values, dtype=float)
                std = float(array.std())
                numeric_stats[numeric] = _NumericStats(
                    mean=float(array.mean()),
                    std=std if std > 1e-12 else 1.0,
                    present=True,
                )
            else:
                numeric_stats[numeric] = _NumericStats(mean=0.0, std=1.0, present=False)

        numeric_names = [f"numeric:{name}" for name in NUMERIC_FEATURES]
        feature_names = kept + numeric_names
        self._feature_names = feature_names
        self._token_index = {name: i for i, name in enumerate(kept)}
        self._numeric_stats = numeric_stats
        self._n_features = len(feature_names)
        self._version = self._compute_version()
        return self

    def transform(self, films: list[FilmFeatures] | tuple[FilmFeatures, ...]) -> sparse.csr_matrix:
        self._require_fitted()
        rows: list[int] = []
        cols: list[int] = []
        values: list[float] = []
        numeric_offset = len(self._token_index)

        for row, film in enumerate(films):
            tokens = categorical_feature_names(categorical_groups(film))
            for token in tokens:
                col = self._token_index.get(token)
                if col is not None:
                    rows.append(row)
                    cols.append(col)
                    values.append(1.0)
            for offset, numeric in enumerate(NUMERIC_FEATURES):
                stats = self._numeric_stats[numeric]
                if not stats.present:
                    z = 0.0
                else:
                    value = _numeric_value(film, numeric)
                    z = 0.0 if value is None else (value - stats.mean) / stats.std
                z = float(np.clip(z, -NUMERIC_CLIP, NUMERIC_CLIP))
                if z != 0.0:
                    rows.append(row)
                    cols.append(numeric_offset + offset)
                    values.append(z)

        matrix = sparse.csr_matrix(
            (np.asarray(values, dtype=np.float64), (rows, cols)),
            shape=(len(films), self._n_features),
        )
        matrix.sum_duplicates()
        return matrix

    def fit_transform(
        self, films: list[FilmFeatures] | tuple[FilmFeatures, ...]
    ) -> sparse.csr_matrix:
        return self.fit(films).transform(films)

    def _compute_version(self) -> str:
        config = {
            "schema": SCHEMA_VERSION,
            "min_df": self.min_df,
            "min_df_by_group": self.min_df_by_group,
            "feature_names": self._feature_names,
            "numeric": {
                name: {
                    "mean": round(stats.mean, 10),
                    "std": round(stats.std, 10),
                    "present": stats.present,
                }
                for name, stats in self._numeric_stats.items()
            },
        }
        digest = hashlib.sha256(
            json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        return f"{SCHEMA_VERSION}:{digest[:16]}"


def _numeric_value(film: FilmFeatures, name: str) -> float | None:
    if name == "vote_average":
        if film.vote_average is None or not math.isfinite(film.vote_average):
            return None
        return float(film.vote_average)
    if name == "log_vote_count":
        if film.vote_count is None or not math.isfinite(film.vote_count):
            return None
        return math.log1p(max(0, film.vote_count))
    raise ValueError(f"unknown numeric feature: {name}")
