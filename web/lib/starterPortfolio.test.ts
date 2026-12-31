import { describe, expect, it } from "vitest";
import { bondAnalytics } from "@/lib/finance";
import { couponFor, starterPortfolio, toBonds } from "@/lib/starterPortfolio";
import type { CurvePoint } from "@/lib/types";

const curve: CurvePoint[] = [
  { label: "2Y", years: 2, yield: 4.83 },
  { label: "5Y", years: 5, yield: 4.87 },
  { label: "10Y", years: 10, yield: 5.06 },
  { label: "30Y", years: 30, yield: 5.47 },
];

describe("couponFor", () => {
  it("is the eighth of a point at or below the yield", () => {
    expect(couponFor(4.83)).toBe(4.75);
    expect(couponFor(5)).toBe(5);
    expect(couponFor(5.47)).toBe(5.375);
  });
});

describe("starterPortfolio", () => {
  it("takes each holding's yield from the curve", () => {
    expect(starterPortfolio(curve).map((h) => [h.years, h.yieldPct, h.couponPct])).toEqual([
      [2, 4.83, 4.75],
      [5, 4.87, 4.75],
      [10, 5.06, 5],
      [30, 5.47, 5.375],
    ]);
  });
  it("prices every holding at or just below par, as a new Treasury would be", () => {
    for (const b of toBonds(starterPortfolio(curve))) {
      const per100 = (bondAnalytics(b).price / b.face) * 100;
      expect(per100).toBeLessThanOrEqual(100);
      expect(per100).toBeGreaterThan(98);
    }
  });
});
