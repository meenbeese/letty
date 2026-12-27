# Letty

Upload a Letterboxd export, predict how likely you are to rate each unseen film **≥3.5★**, and get ranked recommendations with a calibrated confidence percentage.

> **Status:** early implementation. The anonymous session API, Letterboxd-row import, strict TMDB matching, TMDB catalogue/reliability artifacts, MovieLens SVD++ item-factor artifact, collaborative fold-in, regularized hybrid stacker, nested-CV content model, candidate pool generation, recommendation persistence, and feedback endpoints are implemented and tested. Bootstrap intervals and the Next.js app are next.

## Documentation

- [Technical spec](docs/TECHNICAL_SPEC.md) — full product/technical requirements plus implementation notes
- [Milestones](docs/MILESTONES.md) — M0–M7 with checkboxes and exit checks

## What works today

| Area | Status |
|---|---|
| Anonymous sessions (`POST /sessions`, `GET /sessions/{id}`) | Implemented |
| Parsed row upload (`POST /sessions/{id}/ratings`) | Implemented |
| Merge rules for ratings / watched / watchlist rows | Implemented |
| Strict TMDB title + year (±1) / original-title matching | Implemented |
| Review queue + manual corrections (`GET/POST /sessions/{id}/matches`) | Implemented |
| Inline matching and Redis/RQ enqueue path | Implemented; live Redis integration test pending |
| Inline or Redis/RQ recommendation scoring jobs (retry-aware, idempotent) | Implemented (loads the versioned reliability-curve artifact; refuses without it) |
| Versioned artifact manifests + local filesystem store (immutable, checksummed, expiry-aware) | Implemented |
| TMDB film catalogue artifact builder/loader (vote floor, feature matrix, neighbour edges) | Implemented |
| MovieLens Latest loader + SVD++ 64-factor item-factor artifact (`letty.cf`) | Implemented (fold-in pending) |
| Candidate pool generation (seen/watchlist exclusions, vote floor, ≥4★ neighbours/CF hook) | Implemented |
| Film feature vectorizer (sparse, frequency-floored, versioned) | Implemented |
| Per-user L2 logistic content model with nested 5-fold CV | Implemented |
| Nested OOF scores + isotonic calibration shrunk to a reliability curve | Implemented (versioned 180-day artifact) |
| Content-only recommendations (calibrated scoring, diversity caps, evidence, top-20 runs) | Implemented |
| Recommendation serving (`GET /sessions/{id}/recommendations`) + feedback (`POST /sessions/{id}/feedback`) | Implemented (serves only after loading the curve artifact) |
| Optional recommendation filters, bootstrap intervals | Not yet |
| CF fold-in and hybrid stacker | Implemented (bootstrap intervals pending) |
| Next.js frontend (ZIP parsing in browser) | Not yet |

## Quick start (backend)

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13+.

```bash
cp .env.example .env
# Optional for live matching: set LETTY_TMDB_API_KEY (v3) or LETTY_TMDB_BEARER_TOKEN (v4) in .env
cd backend
uv sync
uv run uvicorn letty.main:create_app --factory --reload
```

The API listens on `http://localhost:8000`. Interactive docs: `http://localhost:8000/docs`.

The default local config uses SQLite (`backend/letty.db`) and inline matching, so no Docker or Redis is needed for development. Tables are created automatically on startup (prototype shortcut; migrations come before any real deployment).

### Checks

```bash
cd backend
uv run pytest
uv run ruff check src tests
uv run mypy src
```

The same backend checks run in `.github/workflows/ci.yml`.

### Docker Compose (Postgres + Redis + API + worker)

```bash
cp .env.example .env
# Optionally set LETTY_QUEUE_MODE=rq in .env to enqueue matching and scoring to the RQ worker.
docker compose up --build
```

With `LETTY_QUEUE_MODE=inline`, uploads match and recommendation requests score synchronously inside the API process. With `rq`, uploads return `202` with pending rows and the worker runs `letty.jobs.match_session_job`; recommendation requests mark the session `scoring`, enqueue `letty.jobs.recommend_session_job` with retries, and return `202` until the worker persists a run.

## API walkthrough

All examples use a local server on port 8000.

```bash
# 1. Create an anonymous session
SESSION_ID=$(curl -s -X POST http://localhost:8000/sessions | python3 -c 'import sys,json; print(json.load(sys.stdin)["id"])')

# 2. Send normalised rows (parsed from Letterboxd in the browser; never the raw ZIP)
curl -s -X POST "http://localhost:8000/sessions/$SESSION_ID/ratings" \
  -H 'Content-Type: application/json' \
  -d '{
    "ratings": [
      {"title": "Inception", "year": 2010, "rating": 4.5},
      {"title": "Dune", "year": 2021, "rating": 5.0}
    ],
    "watched": [{"title": "Some Documentary", "year": 2020}],
    "watchlist": [{"title": "Arrival", "year": 2016}]
  }'

# 3. Review ambiguous / unmatched rows with their TMDB candidate snapshots
curl -s "http://localhost:8000/sessions/$SESSION_ID/matches"

# 4. Confirm a manual pick from the stored candidates
curl -s -X POST "http://localhost:8000/sessions/$SESSION_ID/matches" \
  -H 'Content-Type: application/json' \
  -d '{"corrections": [{"film_id": 2, "tmdb_id": 438631}]}'

# 5. Poll session status (useful in RQ mode)
curl -s "http://localhost:8000/sessions/$SESSION_ID"

# 6. Build (if needed) and serve the latest top-20 recommendations
curl -s "http://localhost:8000/sessions/$SESSION_ID/recommendations"

# 7. Record feedback against the latest run (never stored as a user rating)
curl -s -X POST "http://localhost:8000/sessions/$SESSION_ID/feedback" \
  -H 'Content-Type: application/json' \
  -d '{"tmdb_id": 27205, "action": "seen", "rating": 4.5}'
```

### Request semantics

- `ratings`: `title`, optional `year`, `rating` in 0.5★ increments from 0.5 to 5.0.
- `watched`: `title`, optional `year`. Watched-only films are **excluded as seen**, never treated as positives.
- `watchlist`: `title`, optional `year`. Membership is stored as a **filter flag only**; it is not a rating or watch signal.
- Extra fields (for example `letterboxd_uri` or dates) are rejected with `422`. Re-uploading to a session replaces its film set and clears old recommendations.
- A match is automatic only when normalized title or original title is equal **and** exactly one candidate has a year within ±1. Everything else requires manual confirmation. Candidate IDs not present in the stored review snapshot are rejected.
- A manual correction sets the row to `manual`; if two rows resolve to the same TMDB ID they are merged into one user-film record.
- `GET /sessions/{id}/recommendations` serves the latest persisted run. If none exists and matching is complete, inline mode builds and persists one on demand; `rq` mode marks the session `scoring`, enqueues a retry-aware worker job, and returns `202` with empty items until the run is ready (poll the same endpoint). Otherwise it returns `409` (matching incomplete/review pending/failed), `422` (ineligible history), or `503` (catalogue, global reliability curve, or queue unavailable). Errors never include percentages. Worker jobs are idempotent: a retry returns the existing run instead of creating a duplicate.
- `POST /sessions/{id}/feedback` updates `seen` (with optional half-star rating) or `not_interested` on one item in the latest run. Feedback is stored separately from `UserFilm`, so it never changes the user's ratings; `not_interested` with a rating is rejected.

### Session statuses

`created → queued/matching → needs_review → matched → scoring → ready`. Any job failure sets `failed` with a readable `error`. Inline mode transitions directly from `matched` to `ready`; `rq` mode transitions `matched → scoring → ready` via the worker, and transient worker failures are retried up to three times with backoff.

## Project layout

```text
.
├── docs/
│   ├── TECHNICAL_SPEC.md
│   └── MILESTONES.md
├── backend/
│   ├── pyproject.toml
│   ├── Dockerfile
│   ├── src/letty/
│   │   ├── api.py, main.py        # FastAPI routes and app factory
│   │   ├── models.py, db.py       # SQLAlchemy persistence
│   │   ├── schemas.py             # strict request/response contracts
│   │   ├── normalize.py, matching.py, tmdb.py
│   │   ├── import_service.py      # merge, dedupe, review, corrections
│   │   ├── jobs.py                # inline / RQ matching and scoring orchestration
│   │   ├── artifacts/             # versioned manifests + filesystem artifact store
│   │   ├── catalogue/             # TMDB film catalogue artifact builder + loader
│   │   ├── cf/                    # MovieLens loader + SVD++ item-factor artifact
│   │   ├── candidates.py          # candidate pool generation from catalogue + edges
│   │   ├── recommendations.py     # calibrated content scoring + persisted top-20 runs
│   │   ├── features/              # film dataclass + sparse vectorizer
│   │   └── modeling/              # nested-CV content model + calibration
│   └── tests/
├── docker-compose.yml
├── .env.example
└── README.md
```

## Versioned artifacts

Offline data products (catalogue snapshots, vectorizers, reliability curves, CF factors) will live behind `ArtifactStore` (`letty.artifacts`). The current adapter is `FileSystemArtifactStore`:

```text
<root>/<kind>/<version>/manifest.json       # canonical JSON: identity, timestamps, per-file SHA-256 + size
<root>/<kind>/<version>/<payload files...>
<root>/.staging/                            # transient atomic-publish workspace
```

- Versions are immutable: publishing an existing `(kind, version)` fails.
- Payloads are written to a staging directory and renamed into place; failures leave no partial artifacts.
- `get_manifest` validates identity and schema; `verify`/`read_bytes` detect checksum mismatches, missing payloads, and unlisted files.
- `resolve(kind)` returns the newest unexpired version; an artifact is expired at `expires_at` and never selected after that unless `allow_expired=True` is explicitly passed.
- Paths and identifiers are validated against traversal, and `manifest.json` is reserved.

### TMDB film catalogue artifact

`letty.catalogue` builds the candidate catalogue snapshot under `kind="tmdb_film_catalogue"`:

```text
films.json        # FilmFeatures records sorted by TMDB ID (no neighbour fields)
vectorizer.json   # fitted sparse encoder state + version
features.npz      # sparse CSR film feature matrix (row order matches films.json)
edges.json        # candidate-only similar/recommendation edges
```

- Discovery uses the TMDB vote floor (`vote_count.gte`, default 50) and details are re-checked against the floor. Films are fetched with credits, keywords, and release dates for director/cast/certification features.
- `CatalogueConfig` sets `vote_floor`, frequency floors (`min_df`, `min_df_by_group`), `max_discover_pages`, optional `edge_source_ids`, and `expiry_days` (default and maximum 180).
- Similar/recommendation results are fetched only after feature fitting and stored solely in `edges.json`; they never enter film records, vectorizer state, or the feature matrix.
- Rebuilds produce a new immutable version (`tmdb-YYYYMMDDTHHMMSSZ` by default) and the loader rejects expired artifacts.

```python
from letty.artifacts import FileSystemArtifactStore
from letty.catalogue import CatalogueConfig, build_catalogue_artifact, load_catalogue_artifact
from letty.config import get_settings
from letty.tmdb import build_tmdb_client

settings = get_settings()
client = build_tmdb_client(settings)
assert client is not None, "Configure LETTY_TMDB_API_KEY or LETTY_TMDB_BEARER_TOKEN"
store = FileSystemArtifactStore(settings.artifact_dir)
manifest = build_catalogue_artifact(
    store,
    client,
    config=CatalogueConfig(vote_floor=50),
)
catalogue = load_catalogue_artifact(store, version=manifest.version)
```

A full build performs one details request and two neighbour requests per catalogue film, so run it as an offline/worker job rather than inside an API request.

### MovieLens SVD++ item-factor artifact

`letty.cf` loads a local MovieLens Latest export and builds the versioned item-factor artifact under `kind="movielens_svdpp_item_factors"`:

```text
items.json        # sorted unique TMDB IDs covered by the factors
factors.npz       # item_bias (n,), item_factors (n, k), implicit_factors (n, k)
```

- The loader reads `ratings.csv` (`userId,movieId,rating`, optional `timestamp`) and `links.csv` (`movieId,tmdbId`, optional `imdbId`) with strict validation: malformed headers/rows, duplicate ratings or links, non-positive IDs, and out-of-range/non-finite ratings are rejected. Blank/`nan` TMDB links are skipped, and timestamps are ignored.
- Training drops ratings whose MovieLens movie has no TMDB link and merges multiple MovieLens IDs linked to the same TMDB ID by averaging the user's ratings. TMDB items are sorted ascending.
- The trainer fits biased SVD++ with implicit feedback (default **64 factors**, configurable epochs/learning rate/regularization/bias regularization/seed). It persists only item-side parameters needed for later fold-in: global mean (manifest metadata), item biases, explicit item factors, and implicit factors.
- Rebuilds produce a new immutable timestamp version (`movielens-YYYYMMDDTHHMMSSZ` by default). MovieLens artifacts do not expire. The loader validates metadata, exact file set, checksums, shapes, and finite values, and returns `LoadedSvdppItemFactors` with `item_index(tmdb_id)` lookup.
- The artifact is not wired into serving yet; ridge fold-in from these frozen item factors is the next CF step.

```python
from letty.artifacts import FileSystemArtifactStore
from letty.cf import (
    SvdppConfig,
    build_svdpp_item_factors_artifact,
    load_movielens_dataset,
    load_svdpp_item_factors,
)
from letty.config import get_settings

settings = get_settings()
store = FileSystemArtifactStore(settings.artifact_dir)
dataset = load_movielens_dataset("/path/to/ml-latest-small")
manifest = build_svdpp_item_factors_artifact(
    store,
    dataset,
    config=SvdppConfig(factors=64),
)
factors = load_svdpp_item_factors(store, version=manifest.version)
row = factors.item_index(27205)  # TMDB ID -> factor row, or None
```

Full-dataset SVD++ training is an offline job and should run outside an API request.

### Candidate pools

`letty.candidates.generate_candidate_pool` turns a loaded catalogue and the session's user films into a deterministic candidate pool:

```python
from letty.candidates import CandidatePoolConfig, generate_candidate_pool

pool = generate_candidate_pool(
    catalogue,
    session.films,
    config=CandidatePoolConfig(min_vote_count=50, neighbour_min_rating=4.0),
)
```

- Excludes rated, watched/seen, and watchlist films. Watchlist membership is only a filter, never a positive signal or a neighbour seed.
- Includes unseen catalogue films meeting the vote floor (default 50).
- Expands TMDB similar/recommendation edges only from films rated ≥4★ (configurable), keeping edge provenance; targets outside the catalogue are kept as candidates without a feature row yet.
- Accepts an optional `cf_top_items` mapping for future CF top items of the same ≥4★ seeds, recording CF evidence and source.
- Candidates are sorted by TMDB ID and carry their catalogue row index and `FilmFeatures` when available for later scoring/ranking.

### Content-only recommendations

`letty.recommendations` builds and persists calibrated content-only recommendation runs:

```python
from letty.modeling.calibration import ReliabilityCurve
from letty.recommendations import (
    DiversityConfig,
    build_and_persist_content_recommendations,
)

run = build_and_persist_content_recommendations(
    db,
    session,
    catalogue=catalogue,
    reliability_curve=ReliabilityCurve.identity(),  # test fixture; production loads an artifact
    diversity=DiversityConfig(max_per_genre=3, max_per_collection=1, max_per_director=2),
)
```

- Trains the per-user content model on rated films present in the catalogue feature matrix (`y = 1` iff rating ≥ 3.5) and raises `IneligibleUserError` before persisting for users below the data threshold.
- Scores unseen catalogue-backed candidates, ranks by calibrated probability with deterministic tie-breaks, and applies configurable diversity caps (default 3 per genre, 1 per collection, 2 per director).
- Persists a new `RecommendationRun` with up to 20 `Recommendation` rows: calibrated `score`, rounded/capped `display_percent` (max 95%), feature and neighbour evidence, and film metadata. Confidence intervals stay `None` until bootstrap intervals land.
- Rebuilds append new runs and keep earlier runs as history; the session becomes `ready` with the run's deterministic model version. Re-uploading clears recommendation history.

## Implementation notes and known limits

- **Artifacts** have a local filesystem adapter only; the TMDB catalogue, reliability-curve, and MovieLens SVD++ item-factor builder/loader paths are implemented, while object storage is not built yet.
- **Candidate pools** include catalogue films meeting the vote floor plus ≥4★ neighbour/CF sources. Content-only scoring, ranking, diversity caps, evidence, top-20 persistence, API serving, and inline/RQ scoring jobs are implemented; filters and CF/stacker paths are not wired yet.
- **TMDB matching** uses search results only; runtime/director disambiguation and manual free-search (for unmatched rows with no candidates) are not built yet.
- **Eligibility:** the content model needs ≥20 usable ratings, both classes, and at least 5 positives and 5 negatives so the outer 5-fold CV is stratified. Inner folds adapt down from 5 when an outer-training fold has fewer minority rows.
- **Calibration:** the isotonic calibrator blends the user curve with a supplied `ReliabilityCurve` by `n / (n + prior_strength)`. The API and worker resolve the latest unexpired reliability-curve artifact and refuse with `503` rather than showing percentages when it is unavailable or invalid.
- **Hybrid scoring:** eligible users with at least 10 mapped ratings receive ridge-folded SVD++ scores. A regularized logistic stacker combines content and CF OOF probabilities with shrinkage toward a 50/50 global blend; users below the CF threshold or candidates absent from the CF artifact receive content-only scoring.
- **Bootstrap intervals, SVD++ fold-in, and the stacker** are not implemented yet; the trained item factors are ready for fold-in. See [docs/MILESTONES.md](docs/MILESTONES.md).
- **Frontend** does not exist yet; browsers must parse exports themselves when it lands.

## Data and attribution

- This product uses the TMDB API but is not endorsed or certified by TMDB. TMDB data is for non-commercial use with attribution and must not be cached beyond six months; a commercial launch requires a licence.
- MovieLens data is not bundled; `letty.cf` builds the SVD++ item-factor artifact from a local MovieLens Latest export offline. Its licence must be confirmed before use, and commercial collaborative filtering needs licensed or opt-in data.
- Confidence is conditional on watching. Selection bias from only-rated films must be disclosed in the UI and monitored in evaluation.
- Raw ZIP/CSV uploads, watched dates, and Letterboxd URIs are never persisted by the API.
