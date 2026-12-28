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

    const logo = await readFile(
      join(import.meta.dir, "..", "public", "tmdb-logo.svg"),
      "utf8",
    );
    expect(logo).toContain("<svg");
  });
});
