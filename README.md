# Letty

Letty turns a Letterboxd export into calibrated film recommendations. It combines a per-user
content model, frozen MovieLens SVD++ item factors, nested-CV hybrid stacking, and a deterministic
candidate-ranking pipeline. The Next.js frontend parses exports in the browser and sends only
normalized rows to the FastAPI backend.

## Documentation

- [Technical specification](docs/TECHNICAL_SPEC.md)
- [Milestones](docs/MILESTONES.md)
- [Compliance, integration, and bias notes](docs/COMPLIANCE.md)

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
- `evaluation/`, `backtest.py`: offline benchmarks, release gates, and persisted in-app holdout backtests.
- `jobs.py`: inline and RQ job orchestration.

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
uv run python -m letty.artifact_setup --movielens-dir .data/ml-latest-small --with-svdpp
```

This uses the TMDB credentials in the root `.env`, discovers up to 500 pages of movies, fetches
their details, and derives the reliability curve from nested out-of-fold predictions for up to
100 eligible MovieLens users. Pass `--with-svdpp` to also train and publish the MovieLens SVD++
item-factor artifact needed for CF and hybrid serving or evaluation. The catalogue build can
make thousands of TMDB requests and may take a while. MovieLens Latest Small is suitable for
local development, not as a production calibration source; see
[the MovieLens licence check](docs/COMPLIANCE.md#4-movielens-licence-check). Artifacts are
written to `LETTY_ARTIFACT_DIR` (default: `backend/artifacts`).

TMDB catalogue metadata is cached only in an expiry-limited artifact: `LETTY_TMDB_CACHE_DAYS`
is bounded to 1–180 days (default 180). Refresh/purge expired TMDB catalogue versions with the
operational job:

```bash
cd backend
uv run python -m letty.tmdb_cache
```

Run it at least weekly (or schedule via cron); it is a no-op while the current artifact has more
than seven days of validity and does not require a TMDB token in that case. It rebuilds the
catalogue when missing, expiring, or expired, and deletes expired catalogue versions.

### Run the offline evaluation benchmark

The offline holdout benchmark compares four MovieLens models on the same eligible users:
popularity, content-only, CF-only, and hybrid. It reports NDCG@10, Recall@20, Brier, and ECE.

```bash
cd backend
uv run python -m letty.evaluation --movielens-dir .data/ml-latest-small \
  --output artifacts/offline_evaluation.json
```

Each user's catalogue-backed ratings are split deterministically into a stratified 80/20
train/holdout set; held-out ratings at or above 3.5★ are relevant. Use `--skip-cf` to run only
popularity and content-only when no SVD++ artifact is available, or pass artifact version flags
to pin specific catalogue, SVD++ or reliability-curve versions.

### Evaluate release gates

Release gates compare the offline benchmark plus match-rate and latency measurements against
the M7 thresholds: hybrid NDCG@10 must strictly beat the best single component, aggregate ECE
must be ≤ 0.05 for users with ≥50 ratings, TMDB match rate must be ≥95%, and top-20 readiness
p95 latency must be <20 seconds for a 1,000-rating workload.

```bash
cd backend
uv run python -m letty.evaluation.gates \
  --benchmark-report artifacts/offline_evaluation.json \
  --match-report artifacts/match_counts.json \
  --latency-report artifacts/latency.json \
  --latency-min-rating-count 1000 \
  --output artifacts/release_gates.json
```

`--match-report` accepts `{"matched": 96, "total": 100}` (or a `counts` object/status list);
`--latency-report` accepts a JSON list of seconds or
`{"durations_seconds": [...], "rating_count": 1000}`. Missing evidence fails closed. The
command prints a summary table, writes a deterministic JSON report with per-gate pass/fail
details, and exits non-zero when any gate fails, making it usable directly in CI.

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

The default suite skips the live-service tests when their dependencies are absent:

- **Redis/RQ integration:** start Redis and run
  `LETTY_TEST_REDIS_URL=redis://localhost:6379/15 uv run pytest -m redis_integration -rs`
  (CI runs these tests against a `redis:7-alpine` service).
- **Live TMDB smoke test:** with a TMDB credential configured (environment or `.env`), run
  `uv run pytest -m live_tmdb -rs` or `uv run python -m letty.tmdb_smoke`.

The same backend and frontend checks run in `.github/workflows/ci.yml`. CI uses Bun for frontend
install, typecheck, lint, tests, and production build, and passes an optional
`LETTY_TMDB_BEARER_TOKEN` secret to enable the live smoke test.

## API surface

- `POST /sessions`: create an anonymous session.
- `GET /sessions/{session_id}`: inspect status and errors.
- `POST /sessions/{session_id}/ratings`: replace normalized ratings, watched rows, and watchlist rows.
- `GET /sessions/{session_id}/matches`: list ambiguous or unmatched review items.
- `POST /sessions/{session_id}/matches`: confirm one or more stored TMDB candidates.
- `GET /sessions/{session_id}/recommendations`: return or build the latest top-20 run.
- `GET /sessions/{session_id}/backtest`: return or build the persisted stratified 20% holdout backtest for users with ≥30 usable ratings.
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

## Data, licence, and bias notes

Letty uses the TMDB API but is not endorsed or certified by TMDB. The frontend footer displays
the TMDB logo and the notice **"This product uses the TMDB API but is not endorsed or certified by
TMDB."** TMDB catalogue caches expire within 180 days and are refreshed/pruned by
`python -m letty.tmdb_cache`. TMDB and MovieLens data are for non-commercial prototype use;
commercial launch requires separate licences.

MovieLens data is loaded locally from a user-provided directory for offline artifact builds and
is not bundled or committed. Its GroupLens licence permits research use, requires citation and
non-endorsement, and requires permission for commercial/revenue-bearing use. See
[docs/COMPLIANCE.md](docs/COMPLIANCE.md) for the full TMDB cache/attribution audit, MovieLens
licence check, and bias/selection-bias disclosure and monitoring notes.

Raw Letterboxd ZIP/CSV data is not persisted. The API stores normalized rows and TMDB mappings;
feedback is kept separately from user ratings. Predictions and backtests are conditioned on
films the user rated, so selection bias is disclosed and monitored rather than treated as an
unbiased view of future enjoyment.
