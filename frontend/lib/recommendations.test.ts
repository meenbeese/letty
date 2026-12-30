import { describe, expect, it } from "bun:test";
import Papa from "papaparse";

import type { RecommendationItem, RecommendationReason } from "./api";
import {
  formatRuntime,
  formatVoteCount,
  friendlyReasons,
  recommendationDetails,
  recommendationMeta,
  recommendationsToCsv,
} from "./recommendations";

function reason(
  partial: Pick<RecommendationReason, "kind" | "label"> &
    Partial<RecommendationReason>,
): RecommendationReason {
  return { detail: null, weight: null, ...partial };
}

describe("friendlyReasons", () => {
  it("turns technical evidence into plain-language reasons", () => {
    const reasons = [
      reason({
        kind: "feature",
        label: "keyword:psychological horror",
        detail: "positive contribution 0.114",
        weight: 0.114,
      }),
      reason({
        kind: "feature",
        label: "decade:2010s",
        detail: "positive contribution 0.107",
        weight: 0.107,
      }),
      reason({
        kind: "feature",
        label: "numeric:log_vote_count",
        detail: "positive contribution 0.094",
        weight: 0.094,
      }),
      reason({
        kind: "rated",
        label: "Similar to rated film Backrooms",
        detail: "cosine similarity 0.260; source_tmdb_id=1083381; rated 4★",
        weight: 0.26,
      }),
      reason({
        kind: "neighbour",
        label: "TMDB recommendation from Arrival",
        detail: "source_tmdb_id=329865; rated 4.5★",
      }),
      reason({
        kind: "cf",
        label: "Collaborative top item from Dune",
        detail: "rank=1; source_tmdb_id=438631",
      }),
    ];

    const result = friendlyReasons(reasons);
    expect(result).toEqual(["Because you rated Backrooms 4★"]);
    const displayed = result.join(" ");
    expect(displayed).not.toContain("contribution");
    expect(displayed).not.toContain("source_tmdb_id");
    expect(displayed).not.toContain("cosine");
    expect(displayed).not.toContain("keyword");
    expect(displayed).not.toContain("numeric");
  });

  it("explains feature-based matches in everyday language", () => {
    const result = friendlyReasons(
      [
        reason({ kind: "feature", label: "keyword:psychological horror" }),
        reason({ kind: "feature", label: "decade:2010s" }),
        reason({ kind: "feature", label: "numeric:log_vote_count" }),
        reason({ kind: "feature", label: "numeric:vote_average" }),
        reason({ kind: "feature", label: "genre:Horror" }),
        reason({ kind: "feature", label: "language:en" }),
        reason({
          kind: "neighbour",
          label: "TMDB similar from Backrooms",
          detail: "rated 4★",
        }),
      ],
      10,
    );

    expect(result).toEqual(["Matches your taste from your ratings"]);
  });

  it("falls back gracefully when no detail can be mapped", () => {
    expect(
      friendlyReasons([reason({ kind: "feature", label: "certification:R" })]),
    ).toEqual(["Matches your taste from your ratings"]);
  });
});

describe("recommendationMeta", () => {
  it("extracts display-ready metadata safely", () => {
    const item = {
      film_metadata: {
        genres: ["Horror", "Thriller", 42],
        runtime: 104,
        vote_average: 7.42,
      },
    } as unknown as RecommendationItem;

    expect(recommendationMeta(item)).toEqual({
      genres: ["Horror", "Thriller"],
      runtime: 104,
      rating: 7.42,
    });
  });

  it("formats runtimes in hours and minutes", () => {
    expect(formatRuntime(47)).toBe("47m");
    expect(formatRuntime(120)).toBe("2h");
    expect(formatRuntime(104)).toBe("1h 44m");
  });

  it("extracts extended film details and formats vote counts", () => {
    const item = {
      film_metadata: {
        director: " Christopher Nolan ",
        collection: "The Dark Knight Collection",
        certification: "PG-13",
        vote_count: 35240,
      },
    } as unknown as RecommendationItem;

    expect(recommendationDetails(item)).toEqual({
      director: "Christopher Nolan",
      collection: "The Dark Knight Collection",
      certification: "PG-13",
      voteCount: 35240,
    });
    expect(formatVoteCount(842)).toBe("842");
    expect(formatVoteCount(3000)).toBe("3k");
    expect(formatVoteCount(35240)).toBe("35.2k");
  });
});

function recommendationItem(
  partial: Partial<RecommendationItem> = {},
): RecommendationItem {
  return {
    tmdb_id: 27205,
    position: 1,
    title: "Inception",
    year: 2010,
    score: 0.91,
    confidence_low: null,
    confidence_high: null,
    display_percent: 91,
    reasons: [],
    feedback: null,
    feedback_rating: null,
    film_metadata: {
      runtime: 148,
      vote_average: 8.37,
      tmdb_url: "https://www.themoviedb.org/movie/27205",
    },
    ...partial,
  };
}

describe("recommendationsToCsv", () => {
  const header = "Rank,Title,Year,Match %,TMDB Rating,Duration (min),TMDB Link";

  it("exports sorted rows with proper quoting and fallbacks", () => {
    const csv = recommendationsToCsv([
      recommendationItem({
        tmdb_id: 194,
        position: 2,
        title: 'Amélie, "Director\'s Cut"',
        year: 2001,
        display_percent: 87,
        film_metadata: { runtime: 122, vote_average: 8.3 },
      }),
      recommendationItem(),
    ]);

    expect(csv.startsWith(`\uFEFF${header}`)).toBe(true);
    const parsed = Papa.parse<Record<string, string>>(
      csv.replace(/^\uFEFF/, ""),
      {
        header: true,
        skipEmptyLines: true,
      },
    );
    expect(parsed.data).toEqual([
      {
        Rank: "1",
        Title: "Inception",
        Year: "2010",
        "Match %": "91",
        "TMDB Rating": "8.4",
        "Duration (min)": "148",
        "TMDB Link": "https://www.themoviedb.org/movie/27205",
      },
      {
        Rank: "2",
        Title: 'Amélie, "Director\'s Cut"',
        Year: "2001",
        "Match %": "87",
        "TMDB Rating": "8.3",
        "Duration (min)": "122",
        // tmdb_url missing in metadata -> constructed from the TMDB id.
        "TMDB Link": "https://www.themoviedb.org/movie/194",
      },
    ]);
  });

  it("leaves missing year, rating, and duration blank", () => {
    const csv = recommendationsToCsv([
      recommendationItem({ year: null, film_metadata: {} }),
    ]);
    const parsed = Papa.parse<Record<string, string>>(
      csv.replace(/^\uFEFF/, ""),
      {
        header: true,
        skipEmptyLines: true,
      },
    );
    expect(parsed.data[0]).toMatchObject({
      Year: "",
      "TMDB Rating": "",
      "Duration (min)": "",
    });
  });

  it("still emits the header for an empty list", () => {
    const csv = recommendationsToCsv([]);
    expect(csv.replace(/^\uFEFF/, "").trim()).toBe(header);
  });
});
