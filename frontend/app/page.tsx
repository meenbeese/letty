"use client";

import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import {
  ArrowTopRightOnSquareIcon,
  BookOpenIcon,
  ChartBarIcon,
  CodeBracketIcon,
  Cog6ToothIcon,
  CpuChipIcon,
  FilmIcon,
  InformationCircleIcon,
  ShieldCheckIcon,
  SparklesIcon,
  XMarkIcon,
} from "@heroicons/react/24/outline";
import {
  confirmMatches,
  createSession,
  getBacktest,
  getMatches,
  getRecommendations,
  getSession,
  submitFeedback,
  uploadNormalizedRows,
  type BacktestResponse,
  type MatchItem,
  type RecommendationItem,
  type Session,
} from "@/lib/api";
import { parseLetterboxdExport, type NormalizedExport } from "@/lib/letterboxd";
import {
  formatRuntime,
  friendlyReasons,
  recommendationMeta,
} from "@/lib/recommendations";

function formatMetric(value: number): string {
  return value.toFixed(3);
}

type ThemePreference = "system" | "light" | "dark";
const settingsChangeEvent = "letty-settings-change";

function subscribeToSettings(onChange: () => void) {
  window.addEventListener("storage", onChange);
  window.addEventListener(settingsChangeEvent, onChange);
  return () => {
    window.removeEventListener("storage", onChange);
    window.removeEventListener(settingsChangeEvent, onChange);
  };
}

function readThemeSetting(): ThemePreference {
  const stored = window.localStorage.getItem("letty-theme");
  return stored === "light" || stored === "dark" ? stored : "system";
}

function readRecommendationCountSetting(): number {
  const stored = Number(
    window.localStorage.getItem("letty-recommendation-count"),
  );
  return [5, 10, 20, 50].includes(stored) ? stored : 10;
}

function saveSetting(key: string, value: string) {
  window.localStorage.setItem(key, value);
  window.dispatchEvent(new Event(settingsChangeEvent));
}

function AboutCard({ onClose }: { onClose: () => void }) {
  return (
    <aside className="about-card" aria-labelledby="about-heading">
      <div className="about-card-glow" aria-hidden="true" />
      <button
        type="button"
        className="about-close"
        onClick={onClose}
        aria-label="Close about dialog"
        autoFocus
      >
        <XMarkIcon aria-hidden="true" />
      </button>
      <div className="about-intro">
        <p className="about-eyebrow">
          <SparklesIcon aria-hidden="true" />
          About Letty
        </p>
        <h2 id="about-heading">Taste, calibrated.</h2>
        <p>
          Private, explained film picks built from your Letterboxd ratings and a
          hybrid recommendation stack.
        </p>
      </div>

      <ul className="about-points">
        <li>
          <FilmIcon aria-hidden="true" />
          <div>
            <strong>Import &amp; match</strong>
            <span>
              Browser-local ZIP parsing, TMDB matching, and manual review when
              titles are ambiguous.
            </span>
          </div>
        </li>
        <li>
          <CpuChipIcon aria-hidden="true" />
          <div>
            <strong>Hybrid model</strong>
            <span>
              Nested-CV logistic content scoring, MovieLens SVD++ factors, and a
              regularised stacker.
            </span>
          </div>
        </li>
        <li>
          <ChartBarIcon aria-hidden="true" />
          <div>
            <strong>Calibrated &amp; checked</strong>
            <span>
              Isotonic probabilities, diversity caps, and a 20% holdout backtest
              shown in-app.
            </span>
          </div>
        </li>
        <li>
          <ShieldCheckIcon aria-hidden="true" />
          <div>
            <strong>Private by design</strong>
            <span>
              Only normalised film rows reach the API; raw exports stay on your
              device.
            </span>
          </div>
        </li>
      </ul>

      <div className="about-stack" aria-label="Technology stack">
        <span>Next.js</span>
        <span>FastAPI</span>
        <span>scikit-learn</span>
        <span>NumPy · SciPy</span>
        <span>Redis/RQ</span>
        <span>SQLAlchemy</span>
      </div>

      <div className="about-credits">
        <a
          className="credit-row"
          href="https://letterboxd.com"
          target="_blank"
          rel="noreferrer"
        >
          <span className="credit-mark">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src="/letterboxd-logo.svg"
              alt=""
              className="credit-logo letterboxd-logo"
              width={22}
              height={22}
            />
          </span>
          <span className="credit-copy">
            <strong>Letterboxd</strong>
            <span>Import your own export. Not affiliated with Letterboxd.</span>
          </span>
          <ArrowTopRightOnSquareIcon aria-hidden="true" />
        </a>
        <a
          className="credit-row"
          href="https://www.themoviedb.org"
          target="_blank"
          rel="noreferrer"
        >
          <span className="credit-mark">
            {/* Official TMDB logo; keep it less prominent than the Letty wordmark. */}
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src="/tmdb-logo.svg"
              alt="TMDB"
              className="credit-logo tmdb-credit-logo"
              width={34}
              height={24}
            />
          </span>
          <span className="credit-copy">
            <strong>TMDB</strong>
            <span>
              This product uses the TMDB API but is not endorsed or certified by
              TMDB.
            </span>
          </span>
          <ArrowTopRightOnSquareIcon aria-hidden="true" />
        </a>
        <a
          className="credit-row"
          href="https://grouplens.org/datasets/movielens/"
          target="_blank"
          rel="noreferrer"
        >
          <span className="credit-mark">
            <BookOpenIcon aria-hidden="true" />
          </span>
          <span className="credit-copy">
            <strong>MovieLens</strong>
            <span>
              SVD++ factors and offline benchmarks use the MovieLens Latest
              dataset from GroupLens Research.
            </span>
          </span>
          <ArrowTopRightOnSquareIcon aria-hidden="true" />
        </a>
      </div>

      <a
        className="repo-link"
        href="https://github.com/meenbeese/letty"
        target="_blank"
        rel="noreferrer"
      >
        <CodeBracketIcon aria-hidden="true" />
        <span>View source on GitHub</span>
        <ArrowTopRightOnSquareIcon aria-hidden="true" />
      </a>
    </aside>
  );
}

export default function Home() {
  const theme = useSyncExternalStore(
    subscribeToSettings,
    readThemeSetting,
    () => "system" as ThemePreference,
  );
  const [file, setFile] = useState<File | null>(null);
  const [parsed, setParsed] = useState<NormalizedExport | null>(null);
  const [progress, setProgress] = useState(0);
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [session, setSession] = useState<Session | null>(null);
  const [matchItems, setMatchItems] = useState<MatchItem[]>([]);
  const [unsupportedItems, setUnsupportedItems] = useState<MatchItem[]>([]);
  const [selections, setSelections] = useState<Record<number, number>>({});
  const [uploading, setUploading] = useState(false);
  const [recommendations, setRecommendations] = useState<RecommendationItem[]>(
    [],
  );
  const recommendationCount = useSyncExternalStore(
    subscribeToSettings,
    readRecommendationCountSetting,
    () => 10,
  );
  const [unavailablePosters, setUnavailablePosters] = useState<
    Record<number, true>
  >({});
  const [backtest, setBacktest] = useState<BacktestResponse | null>(null);
  const [backtestError, setBacktestError] = useState("");
  const [aboutOpen, setAboutOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [scrollingPane, setScrollingPane] = useState<
    "workflow" | "results" | null
  >(null);
  const infoButtonRef = useRef<HTMLButtonElement>(null);
  const settingsButtonRef = useRef<HTMLButtonElement>(null);
  const scrollTimerRef = useRef<number | null>(null);

  function markPaneScrolling(pane: "workflow" | "results") {
    setScrollingPane(pane);
    if (scrollTimerRef.current !== null) {
      window.clearTimeout(scrollTimerRef.current);
    }
    scrollTimerRef.current = window.setTimeout(() => {
      setScrollingPane(null);
      scrollTimerRef.current = null;
    }, 700);
  }

  useEffect(() => {
    return () => {
      if (scrollTimerRef.current !== null) {
        window.clearTimeout(scrollTimerRef.current);
      }
    };
  }, []);

  function closeAbout() {
    setAboutOpen(false);
    infoButtonRef.current?.focus();
  }

  useEffect(() => {
    if (!aboutOpen) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setAboutOpen(false);
        infoButtonRef.current?.focus();
      }
    };
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      document.body.style.overflow = previousOverflow;
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [aboutOpen]);

  useEffect(() => {
    if (!settingsOpen) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setSettingsOpen(false);
        settingsButtonRef.current?.focus();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [settingsOpen]);

  useEffect(() => {
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    const applyTheme = () => {
      const resolved =
        theme === "system" ? (media.matches ? "dark" : "light") : theme;
      document.documentElement.dataset.theme = resolved;
    };
    applyTheme();
    if (theme === "system") media.addEventListener("change", applyTheme);
    return () => media.removeEventListener("change", applyTheme);
  }, [theme]);

  async function handleUpload() {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".zip") || file.webkitRelativePath) {
      setError(
        "Choose a .zip file. Folders and other file types aren’t supported.",
      );
      return;
    }
    setError("");
    setParsed(null);
    setBacktest(null);
    setBacktestError("");
    setUploading(true);
    setStatus("Parsing export locally...");
    setProgress(0.05);
    try {
      const parsedExport = await parseLetterboxdExport(file, setProgress);
      setParsed(parsedExport);
      setStatus("Creating session...");
      const session = await createSession();
      setSession(session);
      setMatchItems([]);
      setUnsupportedItems([]);
      setRecommendations([]);
      setStatus("Uploading normalized rows...");
      const result = await uploadNormalizedRows(session.id, parsedExport);
      setSession(result.session);
      setStatus(
        `Uploaded ${result.counts.rated ?? parsedExport.ratings.length} ratings and ${result.counts.seen ?? parsedExport.watched.length} watched rows.`,
      );
      await pollUntilMatched(session.id, parsedExport.ratings.length);
    } catch (caught) {
      setError(
        caught instanceof Error ? caught.message : "Could not import export.",
      );
      setStatus("");
    } finally {
      setUploading(false);
    }
  }

  async function pollUntilMatched(sessionId: string, ratingTotal: number) {
    for (let attempt = 0; attempt < 30; attempt += 1) {
      await new Promise((resolve) => window.setTimeout(resolve, 500));
      const current = await getSession(sessionId);
      setSession(current);
      if (current.status === "needs_review") {
        const response = await getMatches(sessionId);
        setMatchItems(response.items);
        setUnsupportedItems(response.unsupported_items);
        setSelections({});
        setStatus(`${response.items.length} film match(es) need review.`);
        return;
      }
      if (current.status === "matched" || current.status === "ready") {
        setMatchItems([]);
        const response = await getMatches(sessionId);
        setUnsupportedItems(response.unsupported_items);
        await loadRecommendations(sessionId);
        await loadBacktest(sessionId, ratingTotal);
        return;
      }
      if (current.status === "failed") {
        throw new Error(current.error ?? "Matching failed.");
      }
      setStatus(`Matching films (${current.status})...`);
    }
    throw new Error(
      "Matching is taking longer than expected. Refresh this page to continue.",
    );
  }

  async function handleConfirmMatches() {
    if (!session) return;
    const corrections = matchItems
      .filter((item) => selections[item.film_id] !== undefined)
      .map((item) => ({
        film_id: item.film_id,
        tmdb_id: selections[item.film_id],
      }));
    if (corrections.length === 0) {
      setError("Choose at least one TMDB match.");
      return;
    }
    setError("");
    setStatus("Applying manual matches...");
    try {
      const response = await confirmMatches(session.id, corrections);
      setSession(response.session);
      setMatchItems(response.items);
      setUnsupportedItems(response.unsupported_items);
      setSelections({});
      if (response.items.length === 0) {
        await loadRecommendations(session.id);
        await loadBacktest(session.id, ratingCount);
      } else {
        setStatus(`${response.items.length} film match(es) still need review.`);
      }
    } catch (caught) {
      setError(
        caught instanceof Error ? caught.message : "Could not confirm matches.",
      );
    }
  }

  async function loadRecommendations(sessionId: string) {
    setStatus("Loading recommendations...");
    try {
      for (let attempt = 0; attempt < 30; attempt += 1) {
        const response = await getRecommendations(sessionId);
        if (response.items.length > 0) {
          setRecommendations(response.items);
          setStatus(`${response.items.length} recommendations ready.`);
          return;
        }
        if (response.status === "failed") {
          throw new Error("Recommendation scoring failed.");
        }
        await new Promise((resolve) => window.setTimeout(resolve, 500));
      }
      throw new Error("Recommendations are taking longer than expected.");
    } catch (caught) {
      setError(
        caught instanceof Error
          ? caught.message
          : "Could not load recommendations.",
      );
      setStatus("");
    }
  }

  async function loadBacktest(sessionId: string, ratingTotal: number) {
    if (ratingTotal < 30) {
      setBacktest(null);
      setBacktestError("");
      return;
    }
    setBacktestError("");
    try {
      const response = await getBacktest(sessionId);
      setBacktest(response);
    } catch (caught) {
      setBacktest(null);
      setBacktestError(
        caught instanceof Error ? caught.message : "Could not load backtest.",
      );
    }
  }

  async function handleFeedback(
    tmdbId: number,
    action: "seen" | "not_interested",
  ) {
    if (!session) return;
    setError("");
    try {
      await submitFeedback(session.id, tmdbId, action);
      setRecommendations((current) =>
        current.map((item) =>
          item.tmdb_id === tmdbId ? { ...item, feedback: action } : item,
        ),
      );
    } catch (caught) {
      setError(
        caught instanceof Error ? caught.message : "Could not save feedback.",
      );
    }
  }

  const ratingCount = parsed?.ratings.length ?? 0;

  return (
    <>
      <a className="skip-link" href="#main-content">
        Skip to main content
      </a>
      <main className="shell" id="main-content">
        <section className="panel">
          <div className="top-actions">
            <button
              ref={infoButtonRef}
              type="button"
              className="info-button"
              onClick={() => {
                setSettingsOpen(false);
                setAboutOpen(true);
              }}
              aria-haspopup="dialog"
              aria-expanded={aboutOpen}
            >
              <InformationCircleIcon aria-hidden="true" />
              <span>About</span>
            </button>
            <button
              ref={settingsButtonRef}
              type="button"
              className="settings-button"
              onClick={() => setSettingsOpen((open) => !open)}
              aria-expanded={settingsOpen}
              aria-controls="settings-popover"
            >
              <Cog6ToothIcon aria-hidden="true" />
              <span>Settings</span>
            </button>
            {settingsOpen && (
              <div
                className="settings-popover"
                id="settings-popover"
                aria-label="Settings"
              >
                <label htmlFor="theme-setting">Theme</label>
                <select
                  id="theme-setting"
                  value={theme}
                  onChange={(event) =>
                    saveSetting("letty-theme", event.target.value)
                  }
                >
                  <option value="system">System</option>
                  <option value="light">Light</option>
                  <option value="dark">Dark</option>
                </select>
                <label htmlFor="recommendation-count">Recommendations</label>
                <select
                  id="recommendation-count"
                  value={recommendationCount}
                  onChange={(event) =>
                    saveSetting(
                      "letty-recommendation-count",
                      event.target.value,
                    )
                  }
                >
                  {[5, 10, 20, 50].map((count) => (
                    <option key={count} value={count}>
                      {count} films
                    </option>
                  ))}
                </select>
              </div>
            )}
          </div>
          <div className="workspace">
            <section
              className={`workflow${scrollingPane === "workflow" ? " is-scrolling" : ""}`}
              onScroll={() => markPaneScrolling("workflow")}
              aria-labelledby="import-heading"
            >
              <p className="eyebrow">Letty</p>
              <h1 id="import-heading">Import a Letterboxd export</h1>
              <p className="privacy-note">
                On-device import · Local-first · Private by design
              </p>
              <p className="lede">
                Your ZIP is parsed on this device. Only normalized film details
                are sent to your configured API; TMDB receives title and year
                searches for matching.
              </p>

              <label className="file-picker" htmlFor="letterboxd-export">
                <span>Letterboxd ZIP</span>
                <input
                  id="letterboxd-export"
                  type="file"
                  accept=".zip"
                  onChange={(event) => {
                    setParsed(null);
                    setBacktest(null);
                    setBacktestError("");
                    setStatus("");
                    setError("");
                    setProgress(0);
                    const selected = event.target.files?.[0] ?? null;
                    if (
                      selected &&
                      (!selected.name.toLowerCase().endsWith(".zip") ||
                        selected.webkitRelativePath)
                    ) {
                      setFile(null);
                      setError(
                        "Choose a .zip file. Folders and other file types aren’t supported.",
                      );
                      event.currentTarget.value = "";
                      return;
                    }
                    setFile(selected);
                  }}
                />
              </label>

              <div className="actions">
                <button
                  type="button"
                  onClick={handleUpload}
                  disabled={!file || uploading}
                >
                  Parse and upload
                </button>
              </div>

              {progress > 0 && progress < 1 && (
                <progress
                  aria-label="Parsing progress"
                  value={progress}
                  max={1}
                />
              )}
              {parsed && (
                <div className="threshold" aria-live="polite">
                  <strong>Data threshold</strong>
                  <span>
                    {ratingCount >= 20
                      ? `${ratingCount} ratings meet the 20-rating content threshold.`
                      : `${ratingCount} of 20 usable ratings; recommendations will remain unavailable until the threshold is met.`}
                  </span>
                  {ratingCount >= 20 && ratingCount < 30 && (
                    <span>Interactive backtesting requires 30 ratings.</span>
                  )}
                </div>
              )}
              {status && (
                <p
                  className="status"
                  role="status"
                  aria-live="polite"
                  aria-atomic="true"
                >
                  {status}
                </p>
              )}
              {error && (
                <p className="error" role="alert">
                  {error}
                </p>
              )}
              {unsupportedItems.length > 0 && (
                <details className="unsupported-summary">
                  <summary>
                    {unsupportedItems.length} unsupported title
                    {unsupportedItems.length === 1 ? "" : "s"} excluded — click
                    to see details
                  </summary>
                  <ul>
                    {unsupportedItems.map((item) => (
                      <li key={item.film_id}>
                        {item.title}
                        {item.year ? ` (${item.year})` : ""}
                        {item.rating !== null ? ` — ${item.rating}★` : ""}
                      </li>
                    ))}
                  </ul>
                </details>
              )}
            </section>

            <div
              className={`results-column${scrollingPane === "results" ? " is-scrolling" : ""}`}
              onScroll={() => markPaneScrolling("results")}
            >
              {matchItems.length > 0 && (
                <section
                  className="matches"
                  aria-labelledby="match-review-heading"
                >
                  <div className="matches-heading">
                    <div>
                      <p className="eyebrow">Manual review</p>
                      <h2 id="match-review-heading">Choose TMDB matches</h2>
                    </div>
                    <span>{matchItems.length} remaining</span>
                  </div>
                  {matchItems.map((item) => (
                    <fieldset className="match-card" key={item.film_id}>
                      <legend>
                        {item.title}
                        {item.year ? ` (${item.year})` : ""}
                        {item.rating ? ` — ${item.rating}★` : ""}
                      </legend>
                      {item.candidates.map((candidate) => (
                        <div
                          className="candidate-option"
                          key={candidate.tmdb_id}
                        >
                          <label className="candidate">
                            <input
                              type="radio"
                              name={`match-${item.film_id}`}
                              value={candidate.tmdb_id}
                              checked={
                                selections[item.film_id] === candidate.tmdb_id
                              }
                              onChange={() =>
                                setSelections((current) => ({
                                  ...current,
                                  [item.film_id]: candidate.tmdb_id,
                                }))
                              }
                            />
                            <span className="candidate-info">
                              <strong>
                                {candidate.title}
                                {candidate.year ? ` (${candidate.year})` : ""}
                              </strong>
                              <span className="candidate-meta">
                                {candidate.vote_average
                                  ? `TMDB rating ${candidate.vote_average.toFixed(1)} · `
                                  : ""}
                                ID {candidate.tmdb_id}
                              </span>
                            </span>
                          </label>
                          <a
                            className="candidate-tmdb-link"
                            href={`https://www.themoviedb.org/movie/${candidate.tmdb_id}`}
                            target="_blank"
                            rel="noreferrer"
                          >
                            View
                          </a>
                          {candidate.overview && (
                            <p className="candidate-overview">
                              {candidate.overview}
                            </p>
                          )}
                        </div>
                      ))}
                    </fieldset>
                  ))}
                  <button
                    type="button"
                    onClick={handleConfirmMatches}
                    disabled={uploading || Object.keys(selections).length === 0}
                  >
                    Confirm selected matches
                  </button>
                </section>
              )}

              {recommendations.length > 0 && (
                <section
                  className="recommendations"
                  aria-labelledby="recommendations-heading"
                >
                  <div className="matches-heading">
                    <div>
                      <p className="eyebrow">Top matches</p>
                      <h2 id="recommendations-heading">Recommendations</h2>
                    </div>
                  </div>
                  <div className="recommendation-grid">
                    {recommendations
                      .slice(0, recommendationCount)
                      .map((item) => {
                        const posterPath =
                          typeof item.film_metadata.poster_path === "string"
                            ? item.film_metadata.poster_path
                            : null;
                        const tmdbUrl =
                          typeof item.film_metadata.tmdb_url === "string"
                            ? item.film_metadata.tmdb_url
                            : `https://www.themoviedb.org/movie/${item.tmdb_id}`;
                        const meta = recommendationMeta(item);
                        const reasons = friendlyReasons(item.reasons);
                        const interval =
                          item.confidence_low !== null &&
                          item.confidence_high !== null
                            ? `${Math.round(item.confidence_low * 100)}–${Math.round(item.confidence_high * 100)}%`
                            : null;
                        const matchTitle = `Estimated chance you'll rate this 3.5★ or higher${
                          interval ? ` (typical range ${interval})` : ""
                        }`;
                        return (
                          <article
                            className="recommendation-card"
                            key={item.tmdb_id}
                          >
                            <div className="poster-frame">
                              {posterPath &&
                              !unavailablePosters[item.tmdb_id] ? (
                                // TMDB poster assets are external and attributed in the about panel.
                                // eslint-disable-next-line @next/next/no-img-element
                                <img
                                  src={`https://image.tmdb.org/t/p/w342${posterPath}`}
                                  alt={`Poster for ${item.title}`}
                                  className="poster"
                                  onError={() =>
                                    setUnavailablePosters((current) => ({
                                      ...current,
                                      [item.tmdb_id]: true,
                                    }))
                                  }
                                />
                              ) : (
                                <div
                                  className="poster poster-placeholder"
                                  aria-hidden="true"
                                >
                                  {item.title.slice(0, 1)}
                                </div>
                              )}
                              <span className="rank-badge">
                                #{item.position}
                              </span>
                              <span className="match-badge" title={matchTitle}>
                                <strong>{item.display_percent}%</strong> match
                              </span>
                            </div>
                            <div className="recommendation-copy">
                              <div className="recommendation-title">
                                <h3>{item.title}</h3>
                                {item.year && <span>{item.year}</span>}
                              </div>
                              {(meta.genres.length > 0 ||
                                meta.runtime !== null ||
                                meta.rating !== null) && (
                                <div className="recommendation-meta">
                                  {meta.rating !== null && (
                                    <span className="rating-chip">
                                      ★ {meta.rating.toFixed(1)}
                                    </span>
                                  )}
                                  {meta.runtime !== null && (
                                    <span>{formatRuntime(meta.runtime)}</span>
                                  )}
                                  {meta.genres.slice(0, 2).map((genre) => (
                                    <span key={genre}>{genre}</span>
                                  ))}
                                </div>
                              )}
                              {reasons.length > 0 && (
                                <ul
                                  className="match-reasons"
                                  aria-label="Why this was recommended"
                                >
                                  {reasons.map((reason, index) => (
                                    <li key={`${item.tmdb_id}-${index}`}>
                                      <SparklesIcon aria-hidden="true" />
                                      <span>{reason}</span>
                                    </li>
                                  ))}
                                </ul>
                              )}
                              <div className="recommendation-actions">
                                <div className="feedback">
                                  <button
                                    type="button"
                                    onClick={() =>
                                      handleFeedback(item.tmdb_id, "seen")
                                    }
                                    disabled={item.feedback === "seen"}
                                  >
                                    {item.feedback === "seen"
                                      ? "Marked seen"
                                      : "Seen"}
                                  </button>
                                  <button
                                    type="button"
                                    className="secondary-action"
                                    onClick={() =>
                                      handleFeedback(
                                        item.tmdb_id,
                                        "not_interested",
                                      )
                                    }
                                    disabled={
                                      item.feedback === "not_interested"
                                    }
                                  >
                                    Not interested
                                  </button>
                                </div>
                                <a
                                  className="tmdb-link"
                                  href={tmdbUrl}
                                  target="_blank"
                                  rel="noreferrer"
                                >
                                  View on TMDB
                                  <ArrowTopRightOnSquareIcon aria-hidden="true" />
                                </a>
                              </div>
                            </div>
                          </article>
                        );
                      })}
                  </div>
                </section>
              )}
              {backtestError && !backtest && (
                <p className="backtest-note" role="status">
                  {backtestError}
                </p>
              )}
              {backtest && (
                <section
                  className="backtest"
                  aria-labelledby="backtest-heading"
                >
                  <div className="matches-heading">
                    <div>
                      <p className="eyebrow">In-app backtest</p>
                      <h2 id="backtest-heading">Held-out evaluation</h2>
                    </div>
                    <span>
                      {backtest.counts.test_ratings} of{" "}
                      {backtest.counts.total_ratings} ratings hidden
                    </span>
                  </div>
                  <p className="backtest-note">
                    A stratified{" "}
                    {Math.round(backtest.config.holdout_fraction * 100)}%
                    holdout ({backtest.counts.test_positives} positive,{" "}
                    {backtest.counts.test_negatives} negative) was hidden from
                    the calibrated content model, which trained on the other{" "}
                    {backtest.counts.train_ratings} ratings. Ranking metrics
                    reward ordering at least 3.5★ films higher; Brier and ECE
                    measure probability calibration (lower is better). These
                    metrics reflect only films in your rated history, not
                    unrated or future viewing.
                  </p>
                  <dl className="backtest-metrics">
                    <div>
                      <dt>NDCG@10</dt>
                      <dd>{formatMetric(backtest.metrics.ndcg_at_10)}</dd>
                    </div>
                    <div>
                      <dt>Recall@20</dt>
                      <dd>{formatMetric(backtest.metrics.recall_at_20)}</dd>
                    </div>
                    <div>
                      <dt>Brier</dt>
                      <dd>{formatMetric(backtest.metrics.brier)}</dd>
                    </div>
                    <div>
                      <dt>ECE</dt>
                      <dd>{formatMetric(backtest.metrics.ece)}</dd>
                    </div>
                  </dl>
                </section>
              )}
              {!matchItems.length && !backtest && !recommendations.length && (
                <section
                  className="results-empty"
                  aria-label="Recommendations preview"
                >
                  <div className="empty-art" aria-hidden="true">
                    <FilmIcon />
                  </div>
                  <p className="eyebrow">Your next watch, considered</p>
                  <h2>Good taste deserves a good shortlist.</h2>
                  <p>
                    Import your Letterboxd ratings to see personal picks, why
                    they fit, and how well the model predicts your taste.
                  </p>
                  <div className="empty-steps">
                    <span>
                      <b>01</b> Import your ZIP
                    </span>
                    <span>
                      <b>02</b> Review matches
                    </span>
                    <span>
                      <b>03</b> Explore picks
                    </span>
                  </div>
                </section>
              )}
            </div>
          </div>
        </section>
      </main>
      {aboutOpen && (
        <div
          className="about-backdrop"
          onClick={(event) => {
            if (event.target === event.currentTarget) closeAbout();
          }}
        >
          <div
            className="about-dialog"
            role="dialog"
            aria-modal="true"
            aria-labelledby="about-heading"
          >
            <AboutCard onClose={closeAbout} />
          </div>
        </div>
      )}
    </>
  );
}
