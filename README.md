# Letty

Letty turns a Letterboxd export into calibrated film recommendations. It combines a per-user
content model, frozen MovieLens SVD++ item factors, nested-CV hybrid stacking, and a deterministic
candidate-ranking pipeline. The Next.js frontend parses exports in the browser and sends only
normalized rows to the FastAPI backend.

## Documentation

- [Technical specification](docs/TECHNICAL_SPEC.md)
- [Milestones](docs/MILESTONES.md)

## Architecture

```text
Normalized JSON rows
  -> import and TMDB matching
  -> candidate pool
  -> content model + optional SVD++ fold-in
  -> nested-CV stacker and calibration
  -> diversity ranking and persisted top-20 run
```

Main backend areas:

- `api.py`, `main.py`: FastAPI routes and application dependencies.
- `import_service.py`, `normalize.py`, `matching.py`, `tmdb.py`: import, merge, matching, and TMDB integration.
- `artifacts/`: immutable, checksummed, expiry-aware artifact storage.
- `catalogue/`: TMDB catalogue and sparse feature artifact.
- `cf/`: MovieLens loading, SVD++ training, item-factor artifacts, and ridge fold-in.
- `features/`: film metadata and sparse film-feature encoding.
- `modeling/content.py`: nested-CV logistic content model and isotonic calibration.
- `modeling/hybrid.py`: regularized hybrid stacker and nested-CV inputs.
- `candidates.py`, `recommendations.py`: candidate generation, ranking, evidence, persistence, and feedback.
- `jobs.py`: inline and RQ job orchestration.

## Current implementation

- Anonymous session and normalized rating/watch/watchlist upload APIs.
- Strict TMDB title/year matching with a manual review queue.
- Seen exclusions without treating watchlist rows as ratings or candidate filters.
- Versioned TMDB catalogue, reliability curve, and MovieLens SVD++ artifacts.
- Sparse film features with configurable frequency floors.
- Per-user L2 logistic model with nested 5-fold regularization selection.
- Nested out-of-fold isotonic calibration and shrinkage toward a global reliability curve.
- Dedicated regression fixtures cover fully separable and pure-noise content users.
- Ridge SVD++ fold-in for users with at least 10 mapped ratings.
- Regularized logistic hybrid stacker with shrinkage toward content-only or the 50/50 blend.
- Candidate vote floors, TMDB neighbour edges, diversity caps, evidence, top-20 persistence, and feedback.
- Optional recommendation filters support genre, language, certification, year, and runtime constraints.
- A Next.js foundation is implemented with browser-only JSZip/PapaParse normalization and normalized API upload.
- The frontend can display upload progress, rating thresholds, matching status, and manual TMDB match review.
- Unsupported titles with no TMDB movie candidates are automatically excluded from scoring and
  listed in an expandable summary; ambiguous matches remain available for manual review.
- The frontend can serve the recommendation grid with percentages, intervals, evidence, TMDB attribution, and feedback controls.
- The frontend includes keyboard focus styles, skip navigation, live status/error announcements, labeled controls, and 360px-responsive layouts.
- Per-run model cards persist artifact versions, training counts, CV selections, calibration weights, hybrid eligibility, and ranking parameters.
- Recommendation evidence includes strongest feature contributions, nearest rated films, TMDB neighbour provenance, and CF provenance.
- Inline and retry-aware RQ recommendation jobs.

Remaining major work is tracked in [MILESTONES.md](docs/MILESTONES.md), including bootstrap
uncertainty, offline benchmarks, release gates, and compliance.

## Running locally

Requirements:

- Python 3.13+
- [uv](https://docs.astral.sh/uv/)
- [Bun](https://bun.sh/)
- Docker only for PostgreSQL, Redis, and RQ mode

### Run the backend and frontend

From the repository root, create the backend environment file:

```bash
cp .env.example .env
```

In terminal 1, start the API:

```bash
cd backend
uv sync
uv run uvicorn letty.main:create_app --factory --reload
```

In terminal 2, start the frontend:

```bash
cd frontend
cp .env.example .env.local
bun install
bun run dev
```

The frontend is at `http://localhost:3000`; the API and interactive OpenAPI docs are at
`http://localhost:8000` and `http://localhost:8000/docs`. The frontend's
`NEXT_PUBLIC_API_BASE_URL` defaults to `http://localhost:8000`.

Local backend development defaults to SQLite and inline jobs, so Docker is not needed for this
workflow. Set `LETTY_TMDB_API_KEY` or `LETTY_TMDB_BEARER_TOKEN` in the root `.env` to enable live
TMDB matching. ZIP and CSV parsing happens in the browser; only normalized rating, watched, and
watchlist rows are sent to the API.

### Build local recommendation artifacts

The Letterboxd export is not the recommendation catalogue. Before recommendations can be served,
the artifact store needs a TMDB film catalogue and a MovieLens-derived reliability curve. For a
local development setup, download MovieLens Latest Small and build both artifacts:

```bash
mkdir -p backend/.data
curl --fail --location --output backend/.data/ml-latest-small.zip \
  https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
unzip -o backend/.data/ml-latest-small.zip -d backend/.data
cd backend
uv run python -m letty.artifact_setup --movielens-dir .data/ml-latest-small
```

This uses the TMDB credentials in the root `.env`, discovers up to 500 pages of movies, fetches
their details, and derives the reliability curve from nested out-of-fold predictions for up to
100 eligible MovieLens users. The catalogue build can make thousands of TMDB requests and may
take a while. MovieLens Latest Small is suitable for local development, not as a production
calibration source. Artifacts are written to `LETTY_ARTIFACT_DIR` (default: `backend/artifacts`).

### Run with Docker Compose

```bash
cp .env.example .env
docker compose up --build
```

Compose starts the frontend, API, PostgreSQL, and Redis. The frontend and API are available at the
same localhost URLs listed above. Set `LETTY_QUEUE_MODE=rq` in `.env` to route matching and
scoring through the Redis worker.

## Development checks

```bash
cd backend
uv run pytest
uv run ruff check src tests
uv run mypy src
```

The same backend and frontend checks run in `.github/workflows/ci.yml`. CI uses Bun for frontend
install, typecheck, lint, tests, and production build.

## API surface

- `POST /sessions`: create an anonymous session.
- `GET /sessions/{session_id}`: inspect status and errors.
- `POST /sessions/{session_id}/ratings`: replace normalized ratings, watched rows, and watchlist rows.
- `GET /sessions/{session_id}/matches`: list ambiguous or unmatched review items.
- `POST /sessions/{session_id}/matches`: confirm one or more stored TMDB candidates.
- `GET /sessions/{session_id}/recommendations`: return or build the latest top-20 run.
- `POST /sessions/{session_id}/feedback`: set `seen` or `not_interested` for a recommendation.

Session status is:

```text
created -> queued/matching -> needs_review -> matched -> scoring -> ready
```

Job failures set `failed` with an inspectable error. Inline mode scores synchronously; RQ mode
returns `202` while a worker builds the run.

## Modeling

### Content model

The content target is binary: a usable rating is positive when it is at least 3.5 stars.
The current eligibility rule requires at least 20 usable catalogue-backed ratings, both classes,
and at least five ratings per class. Nested stratified CV selects L2 regularization and generates
out-of-fold probabilities. The production model is refit on all eligible ratings.

### Hybrid model

When at least 10 mapped ratings are present and the SVD++ item-factor artifact contains the
mapped items, ridge fold-in produces a 64-factor user vector by default. Missing artifact items
receive no CF score. A logistic stacker combines content and CF out-of-fold probabilities.
Stacker output shrinks toward a global blend according to the configured user-data strength.

Users below the hybrid eligibility threshold remain content-only.

### Calibration

Nested out-of-fold content scores are passed through an isotonic calibrator, then shrunk toward
a versioned global reliability curve. The API refuses to display percentages when the global
curve or enough user calibration data is unavailable.

## Versioned artifacts

Artifacts use `ArtifactStore`. The default implementation is local filesystem; S3-compatible
object storage is also available for deployed workers and API instances:

```text
<root>/<kind>/<version>/manifest.json
<root>/<kind>/<version>/<payload files>
<root>/.staging/
```

Manifests record schema identity, timestamps, metadata, file sizes, and SHA-256 checksums.
Publishing is immutable and atomic; resolution selects the newest unexpired version. Payload
verification rejects missing, modified, unlisted, or traversal-invalid files.

Current artifact kinds:

- `tmdb_film_catalogue`: films, sparse feature matrix, vectorizer state, and candidate-only edges.
- `reliability_curve`: piecewise-linear global calibration prior.
- `movielens_svdpp_item_factors`: item biases and explicit/implicit factors.

Catalogue and reliability artifacts have expiry limits. SVD++ item-factor artifacts are immutable
and do not expire.

## Data and attribution

Letty uses TMDB data but is not endorsed or certified by TMDB. TMDB attribution and caching rules
must be preserved. MovieLens data is loaded locally for offline artifact builds and is not bundled.

Raw Letterboxd ZIP/CSV data is not persisted. The API stores normalized rows and TMDB mappings;
feedback is kept separately from user ratings.
