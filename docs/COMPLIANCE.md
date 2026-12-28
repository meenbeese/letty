# Integration, data, and compliance notes

This document records the integration checks, TMDB cache/attribution audit, MovieLens licence
check, and bias/selection-bias disclosure for the non-commercial Letty prototype. It should be
reviewed before any public or commercial launch.

## 1. Integration checks

### Redis/RQ integration test

- **Test:** `backend/tests/test_recommendation_jobs.py` contains two tests marked
  `redis_integration`. They connect to a real Redis server (default
  `redis://localhost:6379/15`, override with `LETTY_TEST_REDIS_URL`), enqueue matching and
  recommendation jobs with RQ, inspect the queued job payload, and run the recommendation job
  through an RQ `SimpleWorker` against a temporary SQLite database and artifact store.
- **Skip behaviour:** the tests skip with an explicit reason when Redis is unreachable, so the
  default local test suite does not require Docker. CI starts a `redis:7-alpine` service and sets
  `LETTY_TEST_REDIS_URL=redis://localhost:6379/15`, so the integration path runs on every CI
  build.
- **Run locally with Redis:**
  `cd backend && LETTY_TEST_REDIS_URL=redis://localhost:6379/15 uv run pytest -m redis_integration -rs`.

### Live TMDB smoke test

- **Helper:** `letty.tmdb_smoke.run_tmdb_smoke` searches TMDB and fetches movie details using the
  configured v4 bearer token (preferred) or v3 API key. It validates the response shape and title
  without printing credentials.
- **Pytest:** `backend/tests/test_tmdb_live.py::test_live_tmdb_smoke_with_optional_token` is
  marked `live_tmdb` and skips when neither `LETTY_TMDB_BEARER_TOKEN` nor `LETTY_TMDB_API_KEY` is
  configured.
- **Manual run:**
  `cd backend && LETTY_TMDB_BEARER_TOKEN=... uv run python -m letty.tmdb_smoke`.
- CI passes the optional `LETTY_TMDB_BEARER_TOKEN` repository secret into the test job; when the
  secret is absent the smoke test is skipped cleanly.

## 2. TMDB cache/expiry audit

| Requirement | Finding / control | Evidence |
|---|---|---|
| No TMDB caching beyond six months | Catalogue cache expiry defaults to and is capped at 180 days. `LETTY_TMDB_CACHE_DAYS` and `CatalogueConfig.expiry_days` both reject values outside 1–180. | `backend/src/letty/config.py`, `backend/src/letty/catalogue/models.py`, `backend/tests/test_tmdb_cache.py` |
| Expired data is not served | Catalogue manifests record `expires_at`; `load_catalogue_artifact` rejects expired or over-limit manifests and `ArtifactStore.resolve` ignores expired versions. | `backend/src/letty/catalogue/builder.py`, `backend/src/letty/artifacts/store.py` |
| Cache is refreshed before expiry | `python -m letty.tmdb_cache` checks the newest catalogue version and rebuilds it when missing, expired, or within the refresh window (default 7 days), or with `--force`. A fresh cache does not require a TMDB token. | `backend/src/letty/tmdb_cache.py` |
| Expired cached TMDB metadata is removed | The refresh job deletes expired catalogue artifact versions through `ArtifactStore.delete` (filesystem and S3 adapters). | `backend/src/letty/tmdb_cache.py`, `backend/src/letty/artifacts/store.py`, `backend/src/letty/artifacts/object_store.py` |
| Operational schedule | Run `cd backend && uv run python -m letty.tmdb_cache` at least every 7 days (for example a weekly cron/systemd timer) with a TMDB credential available. The job is idempotent when fresh. | `README.md` |
| Session-level TMDB snapshots | Matching candidate snapshots and recommendation film metadata live with anonymous sessions for user-facing matching/history. They are not a shared TMDB cache, but production deployments must apply a session retention policy ≤180 days or refresh/delete them on the same cadence. | Residual operational action for production deployment |

The `tmdb_cache_days` value is passed from settings into `CatalogueConfig` in both the one-shot
artifact bootstrap (`letty.artifact_setup`) and the refresh job (`letty.tmdb_cache`). Raw TMDB API
responses are not separately cached; outside the per-session snapshots noted above, the only
shared TMDB cache is the expiry-limited catalogue artifact.

## 3. TMDB attribution audit

TMDB's attribution requirements require (a) the TMDB logo used less prominently than the
application's own mark, (b) the notice **"This product uses the TMDB API but is not endorsed or
certified by TMDB."** prominently placed, and (c) no implication of endorsement.

| Surface | Status | Implementation |
|---|---|---|
| Frontend logo | Present | `frontend/public/tmdb-logo.svg` (official TMDB logo asset, unmodified) rendered in the About dialog opened from the top-right info button, linking to <https://www.themoviedb.org>. It is smaller than the Letty heading. |
| Frontend notice | Present | Exact notice in the `frontend/app/page.tsx` About dialog. Recommendation cards also link to each film's TMDB page. |
| API metadata | Present | FastAPI app description includes the exact TMDB notice in `backend/src/letty/main.py`; recommendation payloads include `tmdb_url`. |
| Posters/images | Present | Poster images are loaded directly from `image.tmdb.org` (not stored) and each card retains its TMDB link/attribution. |
| Non-commercial positioning | Documented | `.env.example`, `README.md`, and `docs/TECHNICAL_SPEC.md` state TMDB non-commercial use; a commercial launch requires separate TMDB and MovieLens permissions. |
| TMDB logo provenance | Recorded | The footer asset is the TMDB logo SVG sourced from the official TMDB branding asset via <https://commons.wikimedia.org/wiki/File:Tmdb.new.logo.svg> (source URL recorded there as `https://www.themoviedb.org/assets/2/v4/logos/v2/blue_square_2-...svg`). |

**Review note:** the TMDB API terms also restrict using TMDB Content in connection with training
or operating machine-learning/AI applications without TMDB's permission. Letty is a
non-commercial prototype; obtain written clarification or a commercial agreement before any
public/commercial launch.

## 4. MovieLens licence check

The project uses a locally downloaded MovieLens Latest dataset (`ml-latest-small` in local
development; the loader accepts a user-provided directory containing `ratings.csv` and
`links.csv`). The dataset's bundled `README.txt` contains the GroupLens usage licence:

- The dataset may be used for research purposes.
- The University of Minnesota / GroupLens does not endorse the project; no endorsement may be
  stated or implied.
- Redistribution, including transformed data, is permitted only under the same licence
  conditions.
- **Commercial or revenue-bearing use requires prior permission** from a faculty member of the
  GroupLens Research Project at the University of Minnesota.
- Publications using the data must acknowledge/cite Harper and Konstan (2015), *The MovieLens
  Datasets: History and Context*, ACM TiiS 5(4), <https://doi.org/10.1145/2827872>.

**Repository check:** `backend/.data/` and `backend/artifacts/` are git-ignored; no MovieLens CSV
files or derived MovieLens artifacts are bundled in the repository or Docker images. The loader
requires a user-supplied directory. The reliability-curve and SVD++ artifacts derived from
MovieLens remain subject to the same non-commercial restriction and must be removed if the
licence is terminated. Before commercial launch, replace or obtain explicit permission for both
the MovieLens-derived artifacts and the MovieLens source data.

## 5. Bias and selection-bias notes

**Disclosure.** Letty's predictions and backtest metrics are conditional on the films a user
chose to watch and rate. They are not estimates of how much the user would enjoy films they did
not watch, and they are not causal estimates of recommendation impact.

Key biases to disclose and monitor:

- **Selection/exposure bias:** Ratings are only available for watched films; films the user
  skipped, abandoned, or never encountered are unobserved, so training labels and held-out
  relevance are drawn from a self-selected set. Users with ≥30 usable catalogue-backed ratings
  are further selected for backtesting, and users below thresholds receive no percentage.
- **Rating-scale and threshold bias:** The label collapses ratings at 3.5★. Half-star scales,
  lenient/harsh raters, and differences in what a 3.5★ means across users can shift calibration.
  The in-app backtest uses a single deterministic split, so metrics have high variance for users
  near 30 ratings (only ~6 hidden rows).
- **Catalogue and popularity bias:** Candidates require a TMDB vote floor (default 50) and the
  TMDB catalogue is discovered by popularity; unseen/obscure films are under-covered. The
  MovieLens source is an older (for `ml-latest-small`, 2018) research snapshot with its own
  demographic and catalogue skew, so its global reliability curve is only a prior, not a
  neutral truth. Films absent from MovieLens receive no CF score.
- **Self-selection of Letterboxd users:** The user base skews toward engaged film watchers,
  which limits generalisation to casual viewers or other regions/languages.
- **Temporal drift:** User taste, TMDB metadata, and MovieLens coverage change over time. The
  catalogue cache is refreshed/expired on a 180-day bound; evaluation should be rerun after
  refresh.
- **Feedback bias:** `not_interested` is stored separately and never converted into a negative
  rating, but feedback coverage itself is non-random (users respond to shown recommendations).

**Monitoring notes (production):**

- Track backtest NDCG@10, Recall@20, Brier, and ECE over time and by history-size bucket
  (30–49, 50–99, 100+), rating-distribution shape, language/year/genre coverage, and
  eligibility/exclusion reasons.
- Monitor TMDB match rate, unmatched/ambiguous rates, and usable catalogue-backed rating counts;
  alert if match rate falls below the 95% release-gate target or if the eligible cohort drifts.
- Monitor probability calibration by user segment and compare isotonic/global-prior weights;
  track feedback (`seen` vs `not_interested`) rates and recommendation coverage by genre,
  decade, language, director, and collection.
- Report all holdout metrics on the observed-rating distribution only, include held-out
  positive/negative counts (already returned by the backtest API), and avoid treating them as
  unbiased estimates for unobserved films.
- Add fairness slices only when sample sizes support them; disclose uncertainty for small
  slices and avoid optimising away coverage gaps without reviewing effects on user experience.
