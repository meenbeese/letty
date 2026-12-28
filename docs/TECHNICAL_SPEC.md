# Technical Spec — “Letty”

**Status:** Draft v0.1  
**Product goal:** Upload a Letterboxd export, predict how likely the user is to rate each unseen film ≥3.5★, and return ranked recommendations with a calibrated confidence percentage.  
**Scope:** Films only; no Letterboxd login. Non-commercial prototype using TMDB and MovieLens.

---

## 1. Architecture

- **Frontend:** Next.js. Parses the ZIP in-browser with JSZip + PapaParse; sends only normalised rating rows to the API.
- **Backend:** FastAPI + Postgres + Redis queue. Python workers run TMDB matching, feature building, model training, and scoring with scikit-learn / scipy.sparse.
- **Offline artifacts:** TMDB film feature matrix and MovieLens SVD++ item factors, stored in object storage and versioned. TMDB data is refreshed within its caching limit.
- **Flow:** upload → parse → TMDB match → feature vector → train per-user ranker → calibrate → score candidates → diversify → store top 20.

### 1.1 Trust boundaries

- Raw ZIP contents and unparsed CSV files never leave the browser and are never stored by the API.
- The API accepts only normalised rating and watched rows (title, year, rating). Watchlist rows
  stay in the browser and are never sent to the API.
- Anonymous session IDs are opaque UUIDs and carry no account or Letterboxd identity.
- TMDB and MovieLens data are retained only as long as their licences and caching limits allow.

---

## 2. Import and matching

Read `ratings.csv` and `watched.csv`; ignore watchlist and all other files.

Merge rows by normalised title + year and TMDB ID:
- `ratings.csv` provides the rating label for a film.
- `watched.csv` entries without ratings are used **only** to exclude seen films.
- Duplicate rows (for example the same film in `ratings.csv` and `watched.csv`) collapse into one user-film record with the rating retained.

Match to TMDB via title + year (±1), original title, runtime, and director:
- Automatically accept unique title/year matches and confident rankings across matching titles.
  Ranking prioritizes exact year, then one-year differences, and uses TMDB rating, vote count,
  overview, and poster availability as supporting evidence.
- Close rankings stay in the optional manual picker. Users can also bulk auto-match remaining
  candidates from the top of the review panel. Automatically exclude rows with no TMDB movie
  candidates from scoring and report them in an expandable unsupported-titles summary.
- Persist candidate IDs shown to the user so a manual selection can be validated.

---

## 3. ML pipeline

### 3.1 Label

`y = 1` if `rating >= 3.5★`, else `y = 0`.

### 3.2 Film features (TMDB)

- genres
- keywords
- director
- top cast
- collection
- decade
- runtime bucket
- original language
- certification
- `vote_average`
- `log1p(vote_count)`

Representation: sparse, frequency-floored, versioned. A film's TMDB similar/recommendations results are **candidate sources only, never features**.

### 3.3 Model A — content preference

- L2-regularised logistic regression trained per user on their ratings.
- Regularisation chosen by nested 5-fold CV.
- Requires at least 20 usable ratings, with both positive and negative examples.

### 3.4 Model B — collaborative

- Biased matrix factorisation (SVD++, 64 factors) trained offline on MovieLens Latest, linked through `links.csv`.
- For each user, freeze item factors and solve a ridge least-squares fold-in for their user bias and latent vector using their mapped ratings.
- Disabled when fewer than 10 ratings map to MovieLens films.
- Films absent from MovieLens receive no CF score.

### 3.5 Stacker

Regularised logistic regression over:
- out-of-fold content logit,
- CF prediction (when available),
- quality prior.

Sparse histories shrink toward a global fallback blend or content-only.

### 3.6 Calibration

Nested out-of-fold procedure:

1. Inner CV generates scores to train the stacker.
2. Outer CV generates unbiased stacker scores for calibration.
3. Fit isotonic regression on those scores against `y`, shrunk toward a global reliability curve derived from MovieLens users.
4. Refit base models on all user ratings and apply the calibrator.

Output is:

`p_{u,i} ≈ P(rating ≥ 3.5 | user watched film i)`

- A 200-resample bootstrap over the user's ratings gives a confidence interval.
- Users below the data threshold receive no percentage.

### 3.7 Candidate generation, ranking, serving

- **Candidate pool:** unseen films with ≥50 TMDB votes, plus TMDB neighbours and CF top items of the user's ≥4★ films.
- Score all candidates.
- Apply diversity caps (genre / franchise / director) and optional filters.
- Return the top 20.
- **Display:** rounded match percentage and plain-language reasons derived on the frontend from strongest feature contributions, TMDB neighbours, and nearest rated films; technical provenance stays in the API payload.
- Display is capped at 95%.

---

## 4. API

| Endpoint | Purpose |
|---|---|
| `POST /sessions` | Create anonymous session |
| `POST /sessions/{id}/ratings` | Upload parsed rating/watched rows |
| `GET /sessions/{id}/matches` | Review ambiguous TMDB matches |
| `POST /sessions/{id}/matches` | Confirm corrections |
| `GET /sessions/{id}/recommendations` | Ranked results, confidence, reasons |
| `GET /sessions/{id}/backtest` | Stratified 20% holdout metrics for users with ≥30 usable ratings |
| `POST /sessions/{id}/feedback` | Seen rating or `not_interested` |

`not_interested` is not a negative rating. Raw ZIP data is never stored.

Persist only:
- TMDB IDs,
- ratings,
- matched metadata,
- recommendation history.

---

## 5. Evaluation

### 5.1 Offline

Per-user temporal / 20% holdout on MovieLens + TMDB features.

Baselines:
- popularity,
- content-only,
- CF-only,
- hybrid.

Metrics:
- NDCG@10,
- Recall@20,
- Brier,
- ECE.

### 5.2 In-app backtest

- Hide a stratified 20% of ratings for users with ≥30 ratings.
- Report ranking accuracy and calibration on the hidden set.

The backtest trains the calibrated content model on the remaining ratings and reports NDCG@10,
Recall@20, Brier, and ECE plus train/test counts. Results are persisted in the session metadata
and served by `GET /sessions/{id}/backtest`.

### 5.3 Release gates

- Hybrid beats the best single-component model on NDCG@10.
- Aggregate ECE ≤ 0.05 for users with ≥50 ratings.
- ≥95% TMDB match rate on test exports.
- Top-20 ready in <20s p95 for 1,000 ratings.

---

## 6. Constraints and compliance

- **TMDB:** non-commercial use with the TMDB logo and the notice "This product uses the TMDB API but is not endorsed or certified by TMDB." The frontend About dialog, opened from the top-right info button, renders both. Catalogue metadata is cached only in an expiry-limited artifact capped at 180 days; `python -m letty.tmdb_cache` refreshes it before/on expiry and deletes expired catalogue versions (`ArtifactStore.delete`). Commercial launch requires a separate TMDB licence, and TMDB terms restrict ML/AI use without permission.
- **MovieLens:** datasets are downloaded locally and are not bundled or committed. The GroupLens licence permits research use with citation/non-endorsement; redistribution requires the same terms, and commercial/revenue-bearing use requires prior GroupLens permission.
- **Bias:** confidence is conditional on watching and rating. Selection bias from only-rated films, rating-scale/threshold effects, popularity/catalogue coverage, MovieLens demographic/era skew, temporal drift, and feedback non-response are disclosed and monitored. Backtest metrics are reported only on held-out observed ratings, with positive/negative counts and history-size context.

See [COMPLIANCE.md](COMPLIANCE.md) for the full cache/expiry and attribution audit, MovieLens licence check, bias disclosure, and monitoring notes.

---

## 7. Open questions / decisions to record

These are implementation decisions not yet fixed by the product spec:

- Exact diversity caps (initial proposal: max 3 films per genre, 1 per franchise/collection, 2 per director in the top 20).
- Whether the top-20 request blocks or streams progress over SSE/polling while training runs.
- What runtime/director metadata a user supplies for TMDB matching, given Letterboxd exports do not include either field. Initial rule: title + year uniqueness is mandatory; runtime/director break ties only when the user or matched metadata provides them.
- Whether bootstrap intervals resample only calibration rows or refit the base model. Initial proposal: resample user ratings, refit the selected base specification and calibrator, and report a percentile interval.
- Cold-start behaviour when the global reliability curve artifact is missing. Initial rule: refuse to display percentages rather than show an uncalibrated number.

## 8. Implementation notes (current)

Decisions made while building Milestones M0–M3 that clarify the spec:

- **Strict matching:** TMDB search is called without its exact `year` filter, then candidates are checked locally for normalized title/original-title equality and `|candidate_year - query_year| <= 1`. A missing query year, missing candidate year, or more than one surviving candidate is never auto-matched. Title matching is exact after normalization (no fuzzy/substring matches). Runtime/director are not fetched during matching yet.
- **Candidate checks on correction:** A manual correction must choose one of the candidate snapshots stored during matching. Rows with no TMDB movie candidates are automatically excluded from that session; excluded ratings do not contribute to the user's model. TV series are not recommendation inputs.
- **Deduplication:** Rows are first merged by normalized title + year. Rows that resolve to the same TMDB ID are then collapsed into one film record (flags OR-ed, rating preserved).
- **Eligibility guard:** In addition to ≥20 ratings and both classes, at least 5 positives and 5 negatives are required for the outer 5-fold split. When an outer-training fold has fewer than 5 minority rows, inner CV adapts down from 5 folds (never below 2) rather than failing. The eligible-user threshold and these fold details should be confirmed as product policy.
- **Vectorizer:** Categorical blocks are binary multi-hot; numeric `vote_average` and `log1p(vote_count)` are standardized on the fit corpus with missing values imputed to the mean. Frequency floors default to `min_df=3` with per-group overrides. Version is a hash of schema, floors, vocabulary, and numeric statistics.
- **L2 logistic regression:** scikit-learn's `l1_ratio=0.0` form is used for explicit L2 (requires scikit-learn ≥1.10). Inverse L2 strength C is chosen by log loss on shared stratified folds (ties going to stronger regularization) and passed to scikit-learn as `alpha=1/C`.
- **Calibration:** Isotonic regression is fit on outer-fold OOF probabilities and blended with the supplied `ReliabilityCurve` using weight `n / (n + prior_strength)`, default `prior_strength=20`. `letty.artifact_setup` builds a versioned global prior from nested out-of-fold predictions for eligible MovieLens users; tests can inject curves. The MovieLens Latest Small setup is for local development, not production calibration. Display capping belongs to the serving/ranking layer.
- **Raw-row persistence:** Only title, year, rating, watched/seen flags, TMDB IDs, candidate snapshots, and matched metadata are stored. Watchlist rows, watched dates, and Letterboxd URIs are not accepted by the API.
- **Background jobs:** `LETTY_QUEUE_MODE=inline` matches inside the upload request and builds recommendations inline. `LETTY_QUEUE_MODE=rq` stores pending rows and enqueues `letty.jobs.match_session_job` on Redis/RQ; failure to enqueue marks the session failed. In `rq` mode, recommendation requests mark the session `scoring`, enqueue `letty.jobs.recommend_session_job` with up to three retries (10/30/60s backoff), and return `202` until a run exists. The recommendation worker is idempotent (an existing run is returned instead of rebuilt), skips sessions no longer awaiting scoring, marks permanent input/curve/catalogue failures failed without retrying, and marks unexpected failures failed before re-raising so RQ retries can recover. No uncalibrated percentages are persisted or served.
- **TMDB catalogue artifact:** `letty.catalogue` discovers films via TMDB with `vote_count.gte` (default 50), fetches details with `credits,keywords,release_dates`, and re-checks the vote floor before including a film. Films are sorted by TMDB ID and encoded with configurable `min_df` / per-group floors into a sparse CSR matrix. The artifact (`kind=tmdb_film_catalogue`) contains `films.json`, `vectorizer.json`, `features.npz`, and `edges.json`; similar/recommendation results are fetched only after feature fitting and stored exclusively as `CandidateEdge` records, never in `FilmFeatures` or the matrix. Versions default to UTC build timestamps (`tmdb-YYYYMMDDTHHMMSSZ`); expiry defaults to and is capped at 180 days. The loader validates schema, counts, checksums, vote floor, expiry limit, and rejects expired artifacts by default.
- **MovieLens SVD++ item-factor artifact:** `letty.cf` loads a local MovieLens Latest export (`ratings.csv` with required `userId,movieId,rating` and optional `timestamp`; `links.csv` with required `movieId,tmdbId` and optional `imdbId`). Parsing is strict: malformed headers/rows, duplicate `(userId, movieId)` ratings, duplicate link rows, non-positive IDs, and non-finite or out-of-range ratings are rejected; blank/`nan` TMDB links are skipped and timestamps are ignored. Ratings for unlinked movies remain in the parsed dataset but are dropped from training. Multiple MovieLens movie IDs linked to one TMDB ID are merged by averaging that user's ratings; items are sorted by TMDB ID. Training fits biased SVD++ with implicit feedback (default 64 factors; configurable epochs, learning rate, regularization, bias regularization, and seed), using each user's rated items as the implicit set, and records training RMSE. The artifact (`kind=movielens_svdpp_item_factors`) contains `items.json` (sorted unique `tmdb_ids`) and `factors.npz` (`item_bias`, `item_factors`, `implicit_factors`); manifest metadata holds counts, global mean, training RMSE, and hyperparameters. Versions default to UTC build timestamps (`movielens-YYYYMMDDTHHMMSSZ`) and artifacts do not expire. The loader validates schema, metadata, exact file set, checksums, shapes, and finite values, and returns global mean plus item arrays indexed by TMDB ID for later ridge fold-in. Fold-in and CF scoring are not wired yet.
- **Candidate pools:** `letty.candidates.generate_candidate_pool` takes a loaded catalogue and user-film rows. It excludes films that are rated or watched/seen. It includes unseen catalogue films meeting the configured vote floor (default 50) and expands TMDB similar/recommendation edges only from films rated at or above the seed threshold (default 4.0★). Neighbour targets outside the catalogue remain candidates with provenance and no feature row yet. An optional `cf_top_items` mapping seeds CF top items from the same ≥4★ films once the CF artifact exists. Candidate records preserve catalogue row index, feature metadata, neighbour edges, and CF evidence for scoring and reasons, and are returned in deterministic TMDB-ID order.
- **Content-only recommendations:** `letty.recommendations` trains the calibrated per-user content model on rated user films that have catalogue feature rows (`y=1` iff rating ≥3.5), using the catalogue's frozen sparse matrix and the supplied global `ReliabilityCurve`. Ineligible users raise `IneligibleUserError` before any persistence. Content-only scoring uses catalogue-backed candidates only; external neighbour targets remain in the pool metadata but have no feature row yet. Selection ranks calibrated probabilities descending (TMDB ID tie-break) and applies default greedy diversity caps of 3 per genre, 1 per collection, and 2 per director while filling up to top 20. Each run persists immutable item rows with calibrated score, reasons (top positive feature contributions plus TMDB neighbour provenance), film metadata, and `display_percent` rounded and capped at 95%. Confidence intervals remain `None` until bootstrap intervals are implemented. Rebuilds append a new `RecommendationRun`, set the session to `ready`, store the deterministic model version on session/run, and keep prior runs as history.
- **Recommendation API and feedback:** `GET /sessions/{id}/recommendations` serves the latest persisted run, or builds/persists one when the session is `matched`/`ready` and no run exists (loading the newest unexpired TMDB catalogue and reliability-curve artifacts from the configured artifact store). Inline mode builds synchronously; `rq` mode returns `202` with `status=scoring` and empty items while a retry-aware worker job loads the artifacts, scores, and switches the session to `ready`; polling the endpoint returns the persisted run. It returns `409` before matching/review completes or after failure, `422` with an ineligibility reason for insufficient user history, and `503` when the catalogue, global reliability curve, or queue is unavailable—never percentages on error. Tests inject catalogues and curves to avoid artifact setup. `POST /sessions/{id}/feedback` updates only an item in the latest run (`seen` with optional half-star rating, or `not_interested` with no rating) and leaves `UserFilm` ratings untouched; `not_interested` is stored separately and never becomes a negative rating.
- **Offline evaluation framework:** `letty.evaluation` provides standalone binary-relevance `ndcg_at_k`, `recall_at_k`, `brier_score`, and equal-width binned `expected_calibration_error`, plus `run_offline_benchmark` and the `python -m letty.evaluation` CLI. MovieLens ratings are merged per user/TMDB link and restricted to catalogue-backed films, then split deterministically with a per-user stratified holdout (default 20%, at least one row per class held out when a class has ≥2 rows). Users must have an eligible training split for the content model and, when SVD++ item factors are supplied, at least 10 mapped CF training ratings; all models are compared on the same held-out users. Popularity ranks unseen catalogue films by training rating count (excluding the target user's held-out rows) and predicts smoothed item like rates; content-only uses the calibrated per-user content model; CF-only uses ridge fold-in mapped through `cf_probability`; hybrid uses the nested-CV stacker with outer-fold CF OOF scores (non-finite OOF fallbacks use the global-mean CF probability). Held-out ratings ≥3.5★ define relevant ranking items and binary outcomes. Ranking candidate sets contain all unseen catalogue films; CF-only items without item factors receive no score and sort last. Brier and ECE are computed over held-out rows with finite predictions (equal-width 10-bin ECE by default). CLI prints a summary table and can write a JSON report with config, artifact versions, aggregate metrics, and per-user metrics.
- **In-app backtest:** `letty.evaluation.backtest.run_in_app_backtest` applies the same deterministic stratified per-user holdout (20%, seed 42) to a session's usable catalogue-backed ratings. Users with fewer than 30 usable ratings raise `IneligibleUserError(reason="too_few_ratings")`; the training split must retain both classes (at least 3 per class for nested CV). The calibrated content model is trained on the visible split and evaluates ranking against all unseen catalogue films (NDCG@10 and Recall@20 with held-out ratings ≥3.5★ relevant) and calibration on the hidden rows (Brier and 10-bin ECE). `letty.backtest.get_or_build_session_backtest` serves the report from `session.metadata_json["backtest"]` and recomputes it when the rated TMDB IDs/ratings, catalogue version, config, or schema changes. `GET /sessions/{id}/backtest` returns the report after matching (`409` before ready, `422` for insufficient usable ratings, `503` when the catalogue or reliability curve is unavailable).
- **Integration and compliance checks:** Redis/RQ integration tests marked `redis_integration` are skipped when Redis is unreachable and run in CI against a `redis:7-alpine` service; they enqueue matching/scoring jobs over real Redis and execute the recommendation job through an RQ `SimpleWorker`. `letty.tmdb_smoke` and the `live_tmdb` pytest marker provide an optional live TMDB search/details smoke test that skips without `LETTY_TMDB_BEARER_TOKEN` or `LETTY_TMDB_API_KEY`. `letty.tmdb_cache` is an idempotent operational refresh/prune job: `LETTY_TMDB_CACHE_DAYS` and `CatalogueConfig.expiry_days` are bounded to 1–180 days, the current catalogue is rebuilt when missing/expired/within seven days of expiry (or `--force`), expired catalogue versions are deleted through `ArtifactStore.delete`, and a fresh check needs no TMDB token. Frontend/API attribution and MovieLens licence findings are documented in `docs/COMPLIANCE.md`.
- **Release gates:** `letty.evaluation.gates` evaluates four fail-closed release gates: `hybrid_ndcg` (hybrid NDCG@10 strictly exceeds the best single component among content-only and CF-only, with an optional margin), `aggregate_ece` (pooled held-out ECE ≤0.05 for users with ≥50 ratings, computed from per-user probability samples recorded in benchmark reports), `tmdb_match` (matched rows / matchable export rows ≥95%, with optional explicit exclusions), and `latency` (configurable p95, default 95th percentile, of top-20 readiness durations <20s; CLI enforces a minimum 1,000-rating workload). Missing inputs or insufficient data fail the affected gate rather than skipping it. `evaluate_release_gates` returns a `GateReport` containing per-gate status, actual value, threshold, comparison operator, and details; `write_gate_report` exports deterministic JSON (`schema_version=release-gates-v1`) with overall pass/fail and failed-gate summary. `python -m letty.evaluation.gates` accepts benchmark, match-count, and latency JSON inputs (or inline match/latency arguments) and exits non-zero when any gate fails. Recommendation build metadata now records `timing.build_seconds` so CI can collect top-20 readiness samples.
