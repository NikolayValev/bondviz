import { describe, it, expect } from "vitest";
import { marketSnapshot, nearestRow } from "@/lib/snapshot";

const row = (date: string, y3m: number, y2: number, y10: number) => ({
  date,
  BC_3MONTH: y3m,
  BC_2YEAR: y2,
  BC_10YEAR: y10,
});

describe("nearestRow", () => {
  const rows = [{ date: "2026-09-18" }, { date: "2026-09-21" }, { date: "2026-09-22" }];
  it("finds the closest date, ignoring order", () => {
    expect(nearestRow(rows, "2026-09-20")?.date).toBe("2026-09-21");
    expect(nearestRow([...rows].reverse(), "2026-09-01")?.date).toBe("2026-09-18");
  });
  it("returns null for no rows", () => {
    expect(nearestRow([], "2026-09-20")).toBeNull();
  });
});

describe("marketSnapshot", () => {
  const rows = [
    row("2026-10-13", 4.26, 4.79, 5.21), // latest, out of order on purpose
    row("2025-10-14", 4.02, 3.48, 4.03),
    row("2026-09-12", 4.3, 4.6, 5.0),
    row("2026-10-10", 4.25, 4.78, 5.2),
  ];

  it("reports key rates and their change over a day, a month and a year", () => {
    const s = marketSnapshot(rows)!;
    expect(s.date).toBe("2026-10-13");
    expect(s.keyRates.map((r) => r.label)).toEqual(["3-month", "2-year", "10-year", "2s10s", "3m10y"]); // no 5Y or 30Y in these rows
    const ten = s.keyRates.find((r) => r.label === "10-year")!;
    expect(ten.value).toBe(5.21);
    expect(ten.day).toBeCloseTo(1, 8);
    expect(ten.month).toBeCloseTo(21, 8);
    expect(ten.year).toBeCloseTo(118, 8);
    const slope = s.keyRates.find((r) => r.label === "2s10s")!;
    expect(slope.value).toBeCloseTo(42, 8); // spreads are in bps
    expect(slope.month).toBeCloseTo(2, 8);
    expect(slope.year).toBeCloseTo(42 - 55, 8);
  });

  it("includes the curve a year earlier", () => {
    const s = marketSnapshot(rows)!;
    expect(s.yearAgo?.date).toBe("2025-10-14");
    expect(s.curve.map((p) => p.label)).toEqual(["3M", "2Y", "10Y"]);
  });

  it("leaves out comparisons it has no data near", () => {
    const s = marketSnapshot([row("2026-10-13", 4.26, 4.79, 5.21), row("2026-07-01", 4, 4, 4)])!;
    expect(s.yearAgo).toBeNull();
    expect(s.keyRates[0]).toMatchObject({ day: null, month: null, year: null });
  });

  it("is null without rows", () => {
    expect(marketSnapshot([])).toBeNull();
  });
});
