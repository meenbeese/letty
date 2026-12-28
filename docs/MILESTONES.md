# Milestones — “Letty”

Each milestone ends with a demonstrable result and automated checks where practical. Status is updated as work lands.

## M0 — Foundation and contracts
**Outcome:** The repo runs locally, the spec and API contract are written down, and CI can execute tests.

- [x] Technical spec and milestone plan in `docs/`
- [x] Python backend project (`uv`, FastAPI, SQLAlchemy, scikit-learn/scipy)
- [x] Local development config (`.env.example`, SQLite fallback for dev/tests, Postgres/Redis via Docker Compose)
- [x] Lint, typecheck, and test commands documented in `README.md`
- [x] CI workflow running backend lint, mypy, and tests
- [x] Extend CI with frontend typecheck/build once the Next.js app exists

**Exit check:** `uv run pytest` passes; docs describe how to run the stack. (Backend passes: 205 tests; CI workflow added.)

## M1 — Session API, import, and TMDB matching
**Outcome:** A parsed Letterboxd export can be uploaded, matched against TMDB, reviewed, and corrected without storing raw ZIP data.

- [x] Anonymous session creation and persistence
- [x] Normalised rating/watched upload and merge rules; watchlist stays in the browser
- [x] Strict TMDB matcher: unique title + year (±1), original title, never guess
- [x] Ambiguous/unmatched review queue with candidate snapshots
- [x] Manual match confirmation endpoint (validated against stored candidates only)
- [x] Seen/watched-only exclusions; watchlist is not an algorithm input
- [x] Inline matching and RQ enqueue path with real Redis integration test coverage
- [x] Live TMDB smoke test with an optional real API token (`live_tmdb` marker)
- [x] Next.js ZIP parser (JSZip + PapaParse) and manual match UI

**Exit check:** Fixture export yields matched, ambiguous, and unmatched rows deterministically; corrections persist. (Covered by API tests, real Redis integration test, optional live TMDB smoke test, and UI.)

## M2 — Versioned data artifacts and feature store
**Outcome:** Offline artifacts can be built, versioned, loaded by the API, and refreshed safely.

- [x] TMDB film feature extraction and frequency-floor configuration
- [x] Artifact manifest schema (schema version, kind/version, created/expiry timestamps, per-file SHA-256/size, metadata)
- [x] Local filesystem adapter: atomic immutable publish, checksum verification, expiry-aware latest-version resolution
- [x] Object-storage adapter implementing the `ArtifactStore` protocol
- [x] Candidate catalogue snapshot (vote count ≥ 50) with TMDB similar/recommendations as candidate edges only
- [x] MovieLens Latest loader, `links.csv` linkage, and SVD++ 64-factor training job
- [x] Tests for feature leakage guards (neighbours never enter features)

**Exit check:** A rebuild produces a new immutable artifact version loadable by the scorer. (TMDB catalogue builder/loader and MovieLens SVD++ item-factor builder/loader implemented with immutable timestamp versions; object storage pending; scorer wiring via fold-in pending.)

## M3 — Content model and out-of-fold evaluation
**Outcome:** For a user with ≥20 ratings and both classes, the service trains a per-user content ranker and reports honest out-of-fold scores.

- [x] Sparse film feature vectorizer with configurable frequency floors
- [x] L2 logistic regression with nested 5-fold regularisation selection
- [x] Threshold checks (≥20 usable ratings, positives and negatives; ≥5 per class for 5-fold outer CV)
- [x] Nested out-of-fold score generation (inner folds adapt down from 5 only when an outer-train fold has fewer minority rows)
- [x] Leakage-guard test: unique one-hot rows show no in-fold target leakage
- [x] Per-user model card/debug summary persisted with job metadata
- [x] Dedicated tests for a fully separable user and a pure-noise user beyond the existing synthetic fixtures

**Exit check:** Nested CV never trains on the fold it scores; tests fail if it does. (Satisfied by `test_outer_fold_target_is_never_used_for_training`.)

## M4 — Collaborative fold-in, stacker, and calibration
**Outcome:** Eligible users receive a hybrid score and a calibrated probability with uncertainty.

- [x] SVD++ fold-in (ridge least squares) from frozen item factors
- [x] CF eligibility check (≥10 mapped ratings); absent films get no CF score
- [x] Regularised logistic stacker with shrinkage toward global blend/content-only
- [x] Inner/outer nested CV wired for all stacker inputs
- [x] Isotonic calibrator on nested OOF scores, shrunk toward a supplied global reliability curve (content-only path)
- [ ] 200-resample bootstrap confidence interval
- [x] Refuse to show a percentage when user or global calibration data is insufficient (serving layer)
- [x] Reliability curve import pipeline and artifact versioning; wire `ReliabilityCurve` loading to an artifact

**Exit check:** Outputs pass calibration sanity tests; Brier/ECE reported on holdout evaluation.

## M5 — Candidate generation, ranking, diversity, and serving
**Outcome:** A ready session serves a top-20 list with capped percentages, ranges, and evidence.

- [x] Candidate pool (seen/watched excluded, watchlist ignored, vote floor, neighbours, CF top items of ≥4★ films)
- [x] Batch scoring and diversity caps (genre/franchise/director)
- [x] Optional recommendation filters
- [x] Evidence generation (strongest feature contributions, nearest rated films)
- [x] Top-20 persistence and recommendation history
- [x] Recommendation serving endpoint (`GET /sessions/{id}/recommendations`)
- [x] Feedback endpoint (`seen` with optional rating; `not_interested` stored separately)
- [x] End-to-end fixture test with no external services
- [x] Background worker path (Redis queue) with idempotent job retries

**Exit check:** Fixture user receives 20 ranked, diversified recommendations in under a second in tests; feedback does not become a rating. (Covered for inline and RQ job paths by `test_recommendations_api.py` and `test_recommendation_jobs.py`, including a real Redis/RQ worker integration test.)

## M6 — Next.js frontend
**Outcome:** A user can go from ZIP upload to review and recommendations entirely in the browser.

- [x] Client-side ZIP/CSV parsing with JSZip + PapaParse; only normalised rows sent
- [x] Upload progress and data-threshold messaging
- [x] Match review / manual picker
- [x] Recommendations grid with percentage, interval, evidence, TMDB attribution/logo
- [x] Feedback controls (`seen`, `not_interested`)
- [x] Accessibility and mobile layout pass

**Exit check:** Production build passes; network inspection confirms no raw CSV/ZIP is uploaded.

## M7 — Evaluation, release gates, and compliance
**Outcome:** The prototype can be measured against the release gates and has documented compliance posture.

- [x] Offline MovieLens holdout benchmark (popularity, content-only, CF-only, hybrid)
- [x] Metrics: NDCG@10, Recall@20, Brier, ECE
- [x] In-app stratified 20% backtest for users with ≥30 ratings
- [x] Gate: hybrid beats best single component on NDCG@10
- [x] Gate: aggregate ECE ≤ 0.05 for users with ≥50 ratings
- [x] Gate: ≥95% TMDB match rate on test exports
- [x] Gate: top-20 ready <20s p95 at 1,000 ratings
- [x] Bias/selection-bias disclosure and monitoring notes
- [x] TMDB caching/expiry job and attribution audit; MovieLens licence check

See [COMPLIANCE.md](COMPLIANCE.md) for integration checks, the TMDB cache/expiry and attribution audit, the MovieLens licence check, and bias/selection-bias monitoring notes.
