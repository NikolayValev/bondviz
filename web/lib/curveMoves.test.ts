import { describe, expect, it } from "vitest";
import { curveMove, largestChange } from "@/lib/curveMoves";
import type { CurvePoint } from "@/lib/types";

const curve = (y2: number, y10: number): CurvePoint[] => [
  { label: "2Y", years: 2, yield: y2 },
  { label: "10Y", years: 10, yield: y10 },
];
const base = curve(4, 4.5);

describe("curveMove", () => {
  it.each([
    [4.2, 5.0, "Yields are up and the curve is steeper", "bear steepening"],
    [4.6, 4.7, "Yields are up and the curve is flatter", "bear flattening"],
    [3.4, 4.3, "Yields are down and the curve is steeper", "bull steepening"],
    [3.9, 4.1, "Yields are down and the curve is flatter", "bull flattening"],
    [4.3, 4.82, "Yields are up by a similar amount across the curve", "bear parallel shift"],
    [3.8, 4.8, "Short yields are down, long yields are up", "twist steepening"],
    [4.2, 4.3, "Short yields are up, long yields are down", "twist flattening"],
    [4.02, 4.49, "The curve has barely moved", null],
  ])("2Y %f, 10Y %f → %s", (y2, y10, headline, name) => {
    expect(curveMove(curve(y2, y10), base)).toMatchObject({ headline, name });
  });

  it("compares only maturities both curves have", () => {
    const now = [...curve(4.1, 4.6), { label: "30Y" as const, years: 30, yield: 5 }];
    expect(curveMove(now, base).changes.map((c) => c.label)).toEqual(["2Y", "10Y"]);
    expect(curveMove(now, []).headline).toBeNull();
  });

  it("finds the largest change either way", () => {
    expect(largestChange(curveMove(curve(3.2, 4.9), base).changes)?.label).toBe("2Y");
    expect(largestChange([])).toBeNull();
  });
});
