import { describe, expect, it } from "bun:test";
import JSZip from "jszip";
import { parseLetterboxdExport } from "./letterboxd";

describe("parseLetterboxdExport", () => {
  it("returns only normalized rows from Letterboxd CSV files", async () => {
    const zip = new JSZip();
    zip.file(
      "ratings.csv",
      "Date,Name,Year,Letterboxd URI,Rating\n2026-01-01,Inception,2010,https://letterboxd.com/film/inception/,4.5\n",
    );
    zip.file(
      "watched.csv",
      "Name,Year,Watched Date\nArrival,2016,2026-01-01\n",
    );
    zip.file(
      "watchlist.csv",
      "Name,Year,Letterboxd URI\nDune,2021,https://letterboxd.com/film/dune/\n",
    );

    const blob = await zip.generateAsync({ type: "blob" });
    const file = new File([blob], "letterboxd.zip", {
      type: "application/zip",
    });
    const parsed = await parseLetterboxdExport(file);

    expect(parsed).toEqual({
      ratings: [{ title: "Inception", year: 2010, rating: 4.5 }],
      watched: [{ title: "Arrival", year: 2016 }],
      watchlist: [{ title: "Dune", year: 2021 }],
    });
  });

  it("rejects exports without supported rows", async () => {
    const zip = new JSZip();
    zip.file("reviews.csv", "Name,Year\nInception,2010\n");
    const blob = await zip.generateAsync({ type: "blob" });
    const file = new File([blob], "letterboxd.zip", {
      type: "application/zip",
    });

    await expect(parseLetterboxdExport(file)).rejects.toThrow(
      "No supported Letterboxd CSV rows were found.",
    );
  });
});
