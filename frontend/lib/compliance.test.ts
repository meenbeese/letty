import { describe, expect, it } from "bun:test";
import { readFile } from "node:fs/promises";
import { join } from "node:path";

describe("TMDB attribution", () => {
  it("keeps the required notice and logo in the app", async () => {
    const page = await readFile(
      join(import.meta.dir, "..", "app", "page.tsx"),
      "utf8",
    );
    expect(page).toContain(
      "This product uses the TMDB API but is not endorsed or certified by TMDB.",
    );
    expect(page).toContain("/tmdb-logo.svg");
    expect(page).toContain("https://www.themoviedb.org");
    expect(page).toContain("/letterboxd-logo.svg");
    expect(page).toContain("https://grouplens.org/datasets/movielens/");
    expect(page).toContain("https://github.com/meenbeese/letty");
    expect(page).toContain('aria-haspopup="dialog"');
    expect(page).toContain("{aboutOpen && (");

    const tmdbLogo = await readFile(
      join(import.meta.dir, "..", "public", "tmdb-logo.svg"),
      "utf8",
    );
    expect(tmdbLogo).toContain("<svg");

    const letterboxdLogo = await readFile(
      join(import.meta.dir, "..", "public", "letterboxd-logo.svg"),
      "utf8",
    );
    expect(letterboxdLogo).toContain("<svg");
  });
});
