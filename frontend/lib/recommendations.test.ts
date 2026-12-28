import { describe, expect, it } from "bun:test";
import type { RecommendationItem, RecommendationReason } from "./api";
import {
  formatRuntime,
  friendlyReasons,
  recommendationMeta,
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
    expect(result).toEqual([
      "Because you rated Backrooms 4★",
      "Arrival fans also liked this",
      "Viewers who liked Dune also enjoyed this",
    ]);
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

    expect(result).toEqual([
      "Similar to Backrooms, which you rated 4★",
      "Matches your taste for psychological horror films",
      "Fits your love of 2010s films",
      "Popular with audiences",
      "Highly rated by viewers",
      "Horror is one of your go-to genres",
    ]);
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
});
