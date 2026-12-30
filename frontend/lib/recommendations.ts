import Papa from "papaparse";

import type { RecommendationItem, RecommendationReason } from "./api";

const KIND_PRIORITY: Record<RecommendationReason["kind"], number> = {
  rated: 0,
  neighbour: 1,
  cf: 2,
  feature: 3,
  prior: 4,
};

function ratingFromDetail(detail: string | null): string | null {
  if (!detail) return null;
  const match = detail.match(/rated\s+([0-9]+(?:\.[0-9]+)?)★/);
  return match?.[1] ?? null;
}

function sourceFromPrefix(label: string, prefixes: string[]): string | null {
  for (const prefix of prefixes) {
    if (!label.startsWith(prefix)) continue;
    const source = label.slice(prefix.length).trim();
    if (!source || /^film\s+\d+$/i.test(source)) return null;
    return source;
  }
  return null;
}

function friendlyReason(reason: RecommendationReason): string | null {
  switch (reason.kind) {
    case "rated": {
      const source = sourceFromPrefix(reason.label, ["Similar to rated film "]);
      if (!source) return null;
      const rating = ratingFromDetail(reason.detail);
      return rating
        ? `Because you rated ${source} ${rating}★`
        : `Because you loved ${source}`;
    }
    default:
      return null;
  }
}

export function friendlyReasons(
  reasons: RecommendationReason[],
  limit = 3,
): string[] {
  const candidates = reasons
    .map((reason, index) => ({
      text: friendlyReason(reason),
      priority: KIND_PRIORITY[reason.kind] ?? Number.MAX_SAFE_INTEGER,
      index,
    }))
    .filter(
      (
        candidate,
      ): candidate is { text: string; priority: number; index: number } =>
        candidate.text !== null,
    )
    .sort(
      (left, right) =>
        left.priority - right.priority || left.index - right.index,
    );

  const seen = new Set<string>();
  const result: string[] = [];
  for (const candidate of candidates) {
    const key = candidate.text.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    result.push(candidate.text);
    if (result.length >= limit) break;
  }
  if (result.length === 0 && reasons.length > 0) {
    return ["Matches your taste from your ratings"];
  }
  return result;
}

export type RecommendationMeta = {
  genres: string[];
  runtime: number | null;
  rating: number | null;
};

export function recommendationMeta(
  item: RecommendationItem,
): RecommendationMeta {
  const metadata = item.film_metadata;
  const rawGenres = metadata.genres;
  const genres = Array.isArray(rawGenres)
    ? rawGenres.filter(
        (genre): genre is string =>
          typeof genre === "string" && genre.trim().length > 0,
      )
    : [];
  const runtime =
    typeof metadata.runtime === "number" &&
    Number.isFinite(metadata.runtime) &&
    metadata.runtime > 0
      ? Math.round(metadata.runtime)
      : null;
  const rating =
    typeof metadata.vote_average === "number" &&
    Number.isFinite(metadata.vote_average) &&
    metadata.vote_average > 0
      ? metadata.vote_average
      : null;
  return { genres, runtime, rating };
}

export function recommendationOverview(
  item: RecommendationItem,
): string | null {
  const overview = item.film_metadata.overview;
  return typeof overview === "string" && overview.trim().length > 0
    ? overview.trim()
    : null;
}

export type RecommendationDetails = {
  director: string | null;
  collection: string | null;
  certification: string | null;
  voteCount: number | null;
};

function nonEmptyString(value: unknown): string | null {
  return typeof value === "string" && value.trim().length > 0
    ? value.trim()
    : null;
}

export function recommendationDetails(
  item: RecommendationItem,
): RecommendationDetails {
  const metadata = item.film_metadata;
  const voteCount =
    typeof metadata.vote_count === "number" &&
    Number.isFinite(metadata.vote_count) &&
    metadata.vote_count > 0
      ? Math.round(metadata.vote_count)
      : null;
  return {
    director: nonEmptyString(metadata.director),
    collection: nonEmptyString(metadata.collection),
    certification: nonEmptyString(metadata.certification),
    voteCount,
  };
}

export function formatVoteCount(count: number): string {
  if (count >= 1000) {
    const scaled = count / 1000;
    return `${scaled >= 100 ? Math.round(scaled) : scaled.toFixed(1).replace(/\.0$/, "")}k`;
  }
  return String(count);
}

export function formatRuntime(minutes: number): string {
  const hours = Math.floor(minutes / 60);
  const remainder = minutes % 60;
  if (hours === 0) return `${remainder}m`;
  return remainder === 0 ? `${hours}h` : `${hours}h ${remainder}m`;
}

export const RECOMMENDATION_CSV_COLUMNS = [
  "Rank",
  "Title",
  "Year",
  "Match %",
  "TMDB Rating",
  "Duration (min)",
  "TMDB Link",
] as const;

/** Serialize the shortlist to CSV, in rank order, for spreadsheet import. */
export function recommendationsToCsv(items: RecommendationItem[]): string {
  const sorted = [...items].sort(
    (left, right) =>
      left.position - right.position || left.tmdb_id - right.tmdb_id,
  );
  const rows = sorted.map((item) => {
    const meta = recommendationMeta(item);
    const tmdbUrl =
      typeof item.film_metadata.tmdb_url === "string" &&
      item.film_metadata.tmdb_url.length > 0
        ? item.film_metadata.tmdb_url
        : `https://www.themoviedb.org/movie/${item.tmdb_id}`;
    return {
      Rank: item.position,
      Title: item.title,
      Year: item.year ?? "",
      "Match %": item.display_percent,
      "TMDB Rating": meta.rating !== null ? meta.rating.toFixed(1) : "",
      "Duration (min)": meta.runtime ?? "",
      "TMDB Link": tmdbUrl,
    };
  });
  // BOM so spreadsheet apps detect UTF-8 and render accented titles correctly.
  return (
    "\uFEFF" + Papa.unparse(rows, { columns: [...RECOMMENDATION_CSV_COLUMNS] })
  );
}
