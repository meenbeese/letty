import JSZip from "jszip";
import Papa from "papaparse";

export type NormalizedRatingRow = {
  title: string;
  year?: number;
  rating: number;
};

export type NormalizedFilmRow = {
  title: string;
  year?: number;
};

export type NormalizedExport = {
  ratings: NormalizedRatingRow[];
  watched: NormalizedFilmRow[];
  watchlist: NormalizedFilmRow[];
};

function normalizeTitle(value: unknown): string {
  if (typeof value !== "string") return "";
  return value.trim();
}

function normalizeYear(value: unknown): number | undefined {
  if (typeof value !== "string" && typeof value !== "number") return undefined;
  const cleaned = String(value).trim();
  if (!cleaned) return undefined;
  const year = Number(cleaned);
  if (!Number.isInteger(year) || year < 1870 || year > 2100) return undefined;
  return year;
}

function parseHalfStar(value: unknown): number | undefined {
  if (typeof value !== "string" && typeof value !== "number") return undefined;
  const rating = Number(String(value).trim());
  if (!Number.isFinite(rating)) return undefined;
  if (
    rating < 0.5 ||
    rating > 5 ||
    Math.abs(rating * 2 - Math.round(rating * 2)) > 1e-9
  ) {
    return undefined;
  }
  return rating;
}

function column(row: Record<string, unknown>, names: string[]): unknown {
  for (const name of names) {
    const direct = row[name];
    if (direct !== undefined) return direct;
    const foldedName = name.toLowerCase();
    const key = Object.keys(row).find(
      (candidate) => candidate.toLowerCase() === foldedName,
    );
    if (key !== undefined) return row[key];
  }
  return undefined;
}

function parseCsv(text: string): Record<string, unknown>[] {
  const result = Papa.parse<Record<string, unknown>>(text, {
    header: true,
    skipEmptyLines: "greedy",
  });
  if (result.errors.length > 0) {
    throw new Error(`CSV parsing failed: ${result.errors[0].message}`);
  }
  return result.data;
}

function parseFilmCsv(text: string): NormalizedFilmRow[] {
  return parseCsv(text).flatMap((row) => {
    const title = normalizeTitle(column(row, ["Name", "Title", "Film"]));
    if (!title) return [];
    const year = normalizeYear(column(row, ["Year", "Release Year"]));
    return [{ title, ...(year === undefined ? {} : { year }) }];
  });
}

function parseRatingsCsv(text: string): NormalizedRatingRow[] {
  return parseCsv(text).flatMap((row) => {
    const title = normalizeTitle(column(row, ["Name", "Title", "Film"]));
    const rating = parseHalfStar(column(row, ["Rating", "Your Rating"]));
    if (!title || rating === undefined) return [];
    const year = normalizeYear(column(row, ["Year", "Release Year"]));
    return [{ title, ...(year === undefined ? {} : { year }), rating }];
  });
}

export async function parseLetterboxdExport(
  file: File,
  onProgress?: (fraction: number) => void,
): Promise<NormalizedExport> {
  const zip = await JSZip.loadAsync(await file.arrayBuffer());
  onProgress?.(0.35);

  const readCsv = async (filename: string): Promise<string | null> => {
    const entry = Object.keys(zip.files).find(
      (path) => path.replace(/^.*\//, "").toLowerCase() === filename,
    );
    if (!entry || zip.files[entry].dir) return null;
    return zip.files[entry].async("string");
  };

  const [ratingsCsv, watchedCsv, watchlistCsv] = await Promise.all([
    readCsv("ratings.csv"),
    readCsv("watched.csv"),
    readCsv("watchlist.csv"),
  ]);
  onProgress?.(0.8);

  const exportRows: NormalizedExport = {
    ratings: ratingsCsv ? parseRatingsCsv(ratingsCsv) : [],
    watched: watchedCsv ? parseFilmCsv(watchedCsv) : [],
    watchlist: watchlistCsv ? parseFilmCsv(watchlistCsv) : [],
  };

  const total =
    exportRows.ratings.length +
    exportRows.watched.length +
    exportRows.watchlist.length;
  if (total === 0) {
    throw new Error("No supported Letterboxd CSV rows were found.");
  }

  onProgress?.(1);
  return exportRows;
}
