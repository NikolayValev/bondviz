import { describe, expect, it } from "vitest";
import { homeAnswers } from "@/lib/homeAnswers";
import { marketSnapshot } from "@/lib/snapshot";
import type { YieldRow } from "@/lib/types";

const row = (date: string, y: number[]): YieldRow => ({
  date, BC_1MONTH: y[0], BC_3MONTH: y[1], BC_2YEAR: y[2], BC_5YEAR: y[3], BC_10YEAR: y[4], BC_30YEAR: y[5],
});
const answers = (rows: YieldRow[]) => {
  const snap = marketSnapshot(rows);
  if (!snap) throw new Error("no snapshot");
  return homeAnswers(snap, rows);
};

describe("homeAnswers", () => {
  const now = row("2026-12-30", [4.33, 4.46, 4.83, 4.87, 5.06, 5.47]);
  const yearAgo = row("2025-12-30", [3.65, 3.65, 3.45, 3.68, 4.14, 4.81]);

  it("answers from the same rows the tools use", () => {
    const a = answers([yearAgo, now]);
    expect(a["/yield-curve"]).toBe("Yields are up and the curve is flatter than a year ago. The 2Y moved most, by +138 bps.");
    expect(a["/signal"]).toBe("The curve isn’t inverted: ten-year yields are 60 bps above three-month bills.");
    expect(a["/pricing"]).toBe("A new 10-year Treasury would lose 7.4% if its yield rose one point from 5.06%.");
    expect(a["/portfolio"]).toMatch(/^The example, \$348,\d{3} of Treasuries, loses \$213 per basis point, the largest part at the 10Y point\.$/);
  });

  it("says so when the curve is inverted and nothing out-earns the bill", () => {
    const a = answers([row("2023-06-01", [5.4, 5.5, 4.3, 3.7, 3.6, 3.8])]);
    expect(a["/signal"]).toBe("The curve is inverted: ten-year yields are 190 bps below three-month bills.");
    expect(a["/carry"]).toBe("Over three months, no maturity covers the cost of borrowing at the 1M bill rate.");
  });

  it("leaves out what it has no data for", () => {
    const a = answers([now]);
    expect(a["/yield-curve"]).toBeUndefined();
    expect(a["/pca"]).toBeUndefined();
  });
});
