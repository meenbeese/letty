"use client";

import { useState } from "react";
import {
  confirmMatches,
  createSession,
  getMatches,
  getSession,
  uploadNormalizedRows,
  type MatchItem,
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
  const [uploading, setUploading] = useState(false);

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
        setStatus(
          current.status === "ready"
            ? "Matching complete. Recommendations are ready."
            : "Matching complete.",
        );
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
        setStatus("Matching complete.");
      } else {
        setStatus(`${response.items.length} film match(es) still need review.`);
      }
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not confirm matches.");
    }
  }

  const ratingCount = parsed?.ratings.length ?? 0;

  return (
    <main className="shell">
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
        {status && <p className="status" role="status">{status}</p>}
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
                  <p>No stored candidate is available for this row.</p>
                ) : (
                  item.candidates.map((candidate) => (
                    <label className="candidate" key={candidate.tmdb_id}>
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
                      <span>
                        <strong>{candidate.title}</strong>
                        {candidate.year ? ` (${candidate.year})` : ""}
                        {candidate.vote_average
                          ? ` — TMDB ${candidate.vote_average.toFixed(1)}`
                          : ""}
                      </span>
                    </label>
                  ))
                )}
              </fieldset>
            ))}
            <button type="button" onClick={handleConfirmMatches} disabled={uploading}>
              Confirm selected matches
            </button>
          </section>
        )}
      </section>
    </main>
  );
}
