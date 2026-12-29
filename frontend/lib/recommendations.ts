import Papa from "papaparse";

import type { RecommendationItem, RecommendationReason } from "./api";

const RUNTIME_REASONS: Record<string, string> = {
  under_80: "Short and easy to fit into an evening",
  "80_99": "A crisp 80–100 minute watch, right in your sweet spot",
  "100_119": "Around two hours, a runtime you tend to enjoy",
  "120_139": "A longer film, like many you rate highly",
  "140_plus": "An epic runtime, like films you rate highly",
};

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

function friendlyFeature(label: string): string | null {
  const separator = label.indexOf(":");
  if (separator < 1) return null;
  const group = label.slice(0, separator);
  const rawValue = label.slice(separator + 1).trim();
  if (!rawValue || rawValue === "unknown" || rawValue === "unrated")
    return null;
  const value = rawValue.replace(/_/g, " ");

  switch (group) {
    case "genre":
      return `${value} is one of your go-to genres`;
    case "keyword":
      return `Matches your taste for ${value.toLowerCase()} films`;
    case "decade":
      return `Fits your love of ${value} films`;
    case "runtime":
      return RUNTIME_REASONS[rawValue] ?? null;
    case "director":
      return `You rate films by ${value} highly`;
    case "cast":
      return `Features ${value}, whose work you rate highly`;
    case "collection":
      return `Part of the ${value} series you enjoy`;
    case "numeric":
      if (rawValue === "vote_average") return "Highly rated by viewers";
      if (rawValue === "log_vote_count") return "Popular with audiences";
      return null;
    default:
      return null;
  }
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
    case "neighbour": {
      const match = reason.label.match(/^TMDB\s+(\w+)\s+from\s+(.+)$/);
      if (!match) return null;
      const kind = match[1];
      const source = match[2].trim();
      if (!source || /^film\s+\d+$/i.test(source)) return null;
      const rating = ratingFromDetail(reason.detail);
      if (kind === "recommendation") {
        return `${source} fans also liked this`;
      }
      return rating
        ? `Similar to ${source}, which you rated ${rating}★`
        : `Similar to ${source}, which you loved`;
    }
    case "cf": {
      const source = sourceFromPrefix(reason.label, [
        "Collaborative top item from ",
      ]);
      if (!source) return null;
      return `Viewers who liked ${source} also enjoyed this`;
    }
    case "prior":
      return "A reliable match for your overall taste";
    case "feature":
      return friendlyFeature(reason.label);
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
