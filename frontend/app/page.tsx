"use client";

import { useState } from "react";
import { createSession, uploadNormalizedRows } from "@/lib/api";
import { parseLetterboxdExport, type NormalizedExport } from "@/lib/letterboxd";

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [parsed, setParsed] = useState<NormalizedExport | null>(null);
  const [progress, setProgress] = useState(0);
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");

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
    setStatus("Creating session...");
    try {
      const session = await createSession();
      setStatus("Uploading normalized rows...");
      const result = await uploadNormalizedRows(session.id, parsed);
      setStatus(
        `Uploaded ${result.counts.rated ?? parsed.ratings.length} ratings and ${result.counts.seen ?? parsed.watched.length} watched rows.`,
      );
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not upload rows.");
      setStatus("");
    }
  }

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
          <button type="button" onClick={handleParse} disabled={!file}>
            Parse locally
          </button>
          <button type="button" onClick={handleUpload} disabled={!parsed}>
            Create session and upload
          </button>
        </div>

        {progress > 0 && progress < 1 && (
          <progress aria-label="Parsing progress" value={progress} max={1} />
        )}
        {status && <p className="status" role="status">{status}</p>}
        {error && <p className="error" role="alert">{error}</p>}
      </section>
    </main>
  );
}
