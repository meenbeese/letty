"use client";

import { useState } from "react";
import {
  confirmMatches,
  createSession,
  getMatches,
  getRecommendations,
  getSession,
  ignoreMatch,
  searchMatchCandidates,
  submitFeedback,
  uploadNormalizedRows,
  type MatchItem,
  type RecommendationItem,
  type Session,
} from "@/lib/api";
import { parseLetterboxdExport, type NormalizedExport } from "@/lib/letterboxd";

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [parsed, setParsed] = useState<NormalizedExport | null>(null);
  const [progress, setProgress] = useState(0);
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [session, setSession] = useState<Session | null>(null);
  const [matchItems, setMatchItems] = useState<MatchItem[]>([]);
  const [selections, setSelections] = useState<Record<number, number>>({});
  const [searchQueries, setSearchQueries] = useState<Record<number, string>>({});
  const [busyMatchId, setBusyMatchId] = useState<number | null>(null);
  const [uploading, setUploading] = useState(false);
  const [recommendations, setRecommendations] = useState<RecommendationItem[]>([]);
  const [feedbackRatings, setFeedbackRatings] = useState<Record<number, number>>({});
  const [unavailablePosters, setUnavailablePosters] = useState<Record<number, true>>({});

  async function handleParse() {
    if (!file) return;
    setError("");
    setStatus("Parsing in browser...");
    setProgress(0.05);
    try {
      const result = await parseLetterboxdExport(file, setProgress);
      setParsed(result);
      setStatus(
        `${result.ratings.length} ratings, ${result.watched.length} watched, ${result.watchlist.length} watchlist rows`,
      );
    } catch (caught) {
      setParsed(null);
      setError(caught instanceof Error ? caught.message : "Could not parse export.");
      setStatus("");
    }
  }

  async function handleUpload() {
    if (!parsed) return;
    setError("");
    setUploading(true);
    setStatus("Creating session...");
    try {
      const session = await createSession();
      setSession(session);
      setStatus("Uploading normalized rows...");
      const result = await uploadNormalizedRows(session.id, parsed);
      setSession(result.session);
      setStatus(
        `Uploaded ${result.counts.rated ?? parsed.ratings.length} ratings and ${result.counts.seen ?? parsed.watched.length} watched rows.`,
      );
      await pollUntilMatched(session.id);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not upload rows.");
      setStatus("");
    } finally {
      setUploading(false);
    }
  }

  async function pollUntilMatched(sessionId: string) {
    for (let attempt = 0; attempt < 30; attempt += 1) {
      await new Promise((resolve) => window.setTimeout(resolve, 500));
      const current = await getSession(sessionId);
      setSession(current);
      if (current.status === "needs_review") {
        const response = await getMatches(sessionId);
        setMatchItems(response.items);
        setSelections({});
        setStatus(`${response.items.length} film match(es) need review.`);
        return;
      }
      if (current.status === "matched" || current.status === "ready") {
        setMatchItems([]);
        if (current.status === "ready") {
          await loadRecommendations(sessionId);
        } else {
          setStatus("Matching complete.");
        }
        return;
      }
      if (current.status === "failed") {
        throw new Error(current.error ?? "Matching failed.");
      }
      setStatus(`Matching films (${current.status})...`);
    }
    throw new Error("Matching is taking longer than expected. Refresh this page to continue.");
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
      setSelections({});
      if (response.items.length === 0) {
        await loadRecommendations(session.id);
      } else {
        setStatus(`${response.items.length} film match(es) still need review.`);
      }
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not confirm matches.");
    }
  }

  async function handleSearchCandidates(item: MatchItem) {
    if (!session) return;
    setError("");
    setBusyMatchId(item.film_id);
    setStatus(`Searching TMDB movies for ${item.title}...`);
    try {
      const query = searchQueries[item.film_id] ?? item.title;
      const response = await searchMatchCandidates(session.id, item.film_id, query);
      setSession(response.session);
      setMatchItems(response.items);
      setSelections((current) => {
        const next = { ...current };
        delete next[item.film_id];
        return next;
      });
      const updatedItem = response.items.find((candidate) => candidate.film_id === item.film_id);
      setStatus(
        updatedItem?.candidates.length
          ? `Found ${updatedItem.candidates.length} TMDB movie candidate(s).`
          : "No TMDB movies found. Try another title or exclude this row.",
      );
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not search TMDB movies.");
      setStatus("");
    } finally {
      setBusyMatchId(null);
    }
  }

  async function handleIgnoreMatch(item: MatchItem) {
    if (!session) return;
    setError("");
    setBusyMatchId(item.film_id);
    try {
      const response = await ignoreMatch(session.id, item.film_id);
      setSession(response.session);
      setMatchItems(response.items);
      setSelections({});
      if (response.items.length === 0 && response.session.status === "matched") {
        await loadRecommendations(session.id);
      } else {
        setStatus(`${response.items.length} film match(es) still need review.`);
      }
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not exclude this row.");
    } finally {
      setBusyMatchId(null);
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
      setError(caught instanceof Error ? caught.message : "Could not load recommendations.");
      setStatus("");
    }
  }

  async function handleFeedback(
    tmdbId: number,
    action: "seen" | "not_interested",
  ) {
    if (!session) return;
    setError("");
    try {
      const rating =
        action === "seen" ? feedbackRatings[tmdbId] : undefined;
      await submitFeedback(session.id, tmdbId, action, rating);
      setRecommendations((current) =>
        current.map((item) =>
          item.tmdb_id === tmdbId
            ? {
                ...item,
                feedback: action,
                feedback_rating: action === "seen" ? rating ?? null : null,
              }
            : item,
        ),
      );
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not save feedback.");
    }
  }

  const ratingCount = parsed?.ratings.length ?? 0;

  return (
    <>
      <a className="skip-link" href="#main-content">Skip to main content</a>
      <main className="shell" id="main-content">
      <section className="panel">
        <p className="eyebrow">Letty</p>
        <h1>Import a Letterboxd export</h1>
        <p className="lede">
          The ZIP and CSV files are read locally. Only normalized title, year, rating,
          watched, and watchlist rows are sent to the API.
        </p>

        <label className="file-picker" htmlFor="letterboxd-export">
          <span>Letterboxd ZIP</span>
          <input
            id="letterboxd-export"
            type="file"
            accept=".zip,application/zip"
            onChange={(event) => {
              setFile(event.target.files?.[0] ?? null);
              setParsed(null);
              setStatus("");
              setError("");
              setProgress(0);
            }}
          />
        </label>

        <div className="actions">
          <button type="button" onClick={handleParse} disabled={!file || uploading}>
            Parse locally
          </button>
          <button type="button" onClick={handleUpload} disabled={!parsed || uploading}>
            Create session and upload
          </button>
        </div>

        {progress > 0 && progress < 1 && (
          <progress aria-label="Parsing progress" value={progress} max={1} />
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
        {status && <p className="status" role="status" aria-live="polite" aria-atomic="true">{status}</p>}
        {error && <p className="error" role="alert">{error}</p>}

        {matchItems.length > 0 && (
          <section className="matches" aria-labelledby="match-review-heading">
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
                {item.candidates.length === 0 ? (
                  <div className="no-candidates">
                    <p>
                      No TMDB movie candidates are available. Search by another title, or exclude
                      this row. TV series cannot be used for film recommendations. Excluding a
                      row removes its rating from this session.
                    </p>
                    <label htmlFor={`tmdb-search-${item.film_id}`}>Search TMDB movies</label>
                    <div className="match-search">
                      <input
                        id={`tmdb-search-${item.film_id}`}
                        type="search"
                        value={searchQueries[item.film_id] ?? item.title}
                        onChange={(event) =>
                          setSearchQueries((current) => ({
                            ...current,
                            [item.film_id]: event.target.value,
                          }))
                        }
                      />
                      <button
                        type="button"
                        onClick={() => handleSearchCandidates(item)}
                        disabled={busyMatchId !== null}
                      >
                        Search
                      </button>
                    </div>
                    <button
                      type="button"
                      className="secondary-action"
                      onClick={() => handleIgnoreMatch(item)}
                      disabled={busyMatchId !== null}
                    >
                      Exclude from this session
                    </button>
                  </div>
                ) : (
                  item.candidates.map((candidate) => (
                    <div className="candidate-option" key={candidate.tmdb_id}>
                      <label className="candidate">
                        <input
                          type="radio"
                          name={`match-${item.film_id}`}
                          value={candidate.tmdb_id}
                          checked={selections[item.film_id] === candidate.tmdb_id}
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
                        <p className="candidate-overview">{candidate.overview}</p>
                      )}
                    </div>
                  ))
                )}
              </fieldset>
            ))}
            <button
              type="button"
              onClick={handleConfirmMatches}
              disabled={uploading || busyMatchId !== null || Object.keys(selections).length === 0}
            >
              Confirm selected matches
            </button>
          </section>
        )}

        {recommendations.length > 0 && (
          <section className="recommendations" aria-labelledby="recommendations-heading">
            <div className="matches-heading">
              <div>
                <p className="eyebrow">Top matches</p>
                <h2 id="recommendations-heading">Recommendations</h2>
              </div>
              <span>{recommendations.length} films</span>
            </div>
            <div className="recommendation-grid">
              {recommendations.map((item) => {
                const posterPath =
                  typeof item.film_metadata.poster_path === "string"
                    ? item.film_metadata.poster_path
                    : null;
                const tmdbUrl =
                  typeof item.film_metadata.tmdb_url === "string"
                    ? item.film_metadata.tmdb_url
                    : `https://www.themoviedb.org/movie/${item.tmdb_id}`;
                const interval =
                  item.confidence_low !== null && item.confidence_high !== null
                    ? `${Math.round(item.confidence_low * 100)}–${Math.round(item.confidence_high * 100)}%`
                    : null;
                return (
                  <article className="recommendation-card" key={item.tmdb_id}>
                    {posterPath && !unavailablePosters[item.tmdb_id] ? (
                      // TMDB poster assets are external and attributed below.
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
                      <div className="poster poster-placeholder" aria-hidden="true">
                        {item.title.slice(0, 1)}
                      </div>
                    )}
                    <div className="recommendation-copy">
                      <div className="recommendation-title">
                        <h3>{item.title}</h3>
                        {item.year && <span>{item.year}</span>}
                      </div>
                      <p className="probability">
                        <strong>{item.display_percent}%</strong>
                        {interval && <span> {interval} range</span>}
                      </p>
                      {item.reasons.length > 0 && (
                        <ul className="evidence" aria-label="Recommendation evidence">
                          {item.reasons.slice(0, 4).map((reason, index) => (
                            <li key={`${reason.kind}-${reason.label}-${index}`}>
                              <strong>{reason.label}</strong>
                              {reason.detail && <span>{reason.detail}</span>}
                            </li>
                          ))}
                        </ul>
                      )}
                      <div className="feedback">
                        <label htmlFor={`seen-rating-${item.tmdb_id}`}>
                          <span>Seen rating</span>
                          <select
                            id={`seen-rating-${item.tmdb_id}`}
                            value={feedbackRatings[item.tmdb_id] ?? ""}
                            onChange={(event) =>
                              setFeedbackRatings((current) => ({
                                ...current,
                                [item.tmdb_id]: Number(event.target.value),
                              }))
                            }
                          >
                            <option value="">Optional</option>
                            {[0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5].map((value) => (
                              <option key={value} value={value}>{value}★</option>
                            ))}
                          </select>
                        </label>
                        <button
                          type="button"
                          onClick={() => handleFeedback(item.tmdb_id, "seen")}
                          disabled={item.feedback === "seen"}
                        >
                          {item.feedback === "seen" ? "Marked seen" : "Seen"}
                        </button>
                        <button
                          type="button"
                          className="secondary-action"
                          onClick={() => handleFeedback(item.tmdb_id, "not_interested")}
                          disabled={item.feedback === "not_interested"}
                        >
                          {item.feedback === "not_interested"
                            ? "Not interested"
                            : "Not interested"}
                        </button>
                      </div>
                      <a
                        className="tmdb-link"
                        href={tmdbUrl}
                        target="_blank"
                        rel="noreferrer"
                      >
                        View on TMDB
                      </a>
                      <p className="attribution">Data provided by TMDB.</p>
                    </div>
                  </article>
                );
              })}
            </div>
          </section>
        )}
      </section>
      </main>
    </>
  );
}
