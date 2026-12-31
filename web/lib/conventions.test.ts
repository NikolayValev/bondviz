import { describe, expect, it } from "vitest";
import {
  bondAnalytics,
  bondKeyRates,
  fromContinuous,
  horizonReturn,
  priceYieldCurve,
  scenarioShift,
  solveYield,
  toContinuous,
  type BondParams,
} from "@/lib/finance";
import { benchmarkImpacts } from "@/lib/curveShocks";
import { carryRollDown } from "@/lib/carry";
import { portfolioKeyRates, portfolioMetrics, portfolioScenario } from "@/lib/portfolio";
import { signedBps, ticks32 } from "@/lib/format";

const street = (over: Partial<BondParams> = {}): BondParams => ({
  face: 100, coupon: 0.05, yield_: 0.05, years: 10, freq: 2, convention: "street", ...over,
});

/** Textbook price: coupons and face discounted by (1 + y/m)^k, independent of the library. */
function textbook({ face, coupon, yield_, years, freq = 2 }: BondParams) {
  let p = 0;
  for (let k = 1; k <= years * freq; k++) p += (face * coupon) / freq / (1 + yield_ / freq) ** k;
  return p + face / (1 + yield_ / freq) ** (years * freq);
}

describe("street convention", () => {
  it.each([1, 2, 4])("prices a bond at par when coupon = yield (freq %i)", (freq) => {
    expect(bondAnalytics(street({ freq })).price).toBeCloseTo(100, 10);
  });

  it("matches textbook discounting away from par", () => {
    const p = street({ yield_: 0.04 });
    expect(bondAnalytics(p).price).toBeCloseTo(textbook(p), 10);
    expect(bondAnalytics(p).price).toBeCloseTo(108.1757, 4);
  });

  it("is where a continuous yield would misprice a par bond", () => {
    expect(bondAnalytics(street({ convention: "continuous" })).price).toBeCloseTo(99.51, 2);
  });

  it("round-trips between conventions", () => {
    expect(fromContinuous(toContinuous(0.0506, 2), 2)).toBeCloseTo(0.0506, 14);
    expect(toContinuous(0.05, 2)).toBeLessThan(0.05);
  });

  it("states duration and convexity per unit of the quoted yield (finite differences)", () => {
    const p = street({ yield_: 0.043, years: 7.5 });
    const h = 1e-4;
    const at = (dy: number) => textbook({ ...p, yield_: p.yield_ + dy });
    const a = bondAnalytics(p);
    expect(a.duration).toBeCloseTo(-(at(h) - at(-h)) / (2 * h) / at(0), 5);
    expect(a.convexity).toBeCloseTo((at(h) - 2 * at(0) + at(-h)) / (h * h) / at(0), 3);
    expect(a.duration).toBeCloseTo(a.macaulay / (1 + p.yield_ / 2), 12);
  });

  it("solves the quoted yield back from its price", () => {
    const p = street({ yield_: 0.0506, coupon: 0.04, years: 30 });
    expect(solveYield(100, 0.04, 30, 2, bondAnalytics(p).price, "street")).toBeCloseTo(0.0506, 9);
  });

  it("key-rate durations sum to duration, and their dollars to DV01", () => {
    const p = street({ years: 30, yield_: 0.047 });
    const a = bondAnalytics(p);
    const k = bondKeyRates(p);
    expect(k.reduce((s, x) => s + x.krd, 0)).toBeCloseTo(a.duration, 10);
    expect(k.reduce((s, x) => s + x.dv01, 0)).toBeCloseTo(a.dv01, 10);
  });

  it("reprices scenarios and the price–yield curve in the same convention", () => {
    const [up] = scenarioShift(street(), [100]);
    expect(up.newPrice).toBeCloseTo(textbook(street({ yield_: 0.06 })), 10);
    expect(priceYieldCurve(100, 0.05, 10, 2, [0.06], "street")[0].price).toBeCloseTo(up.newPrice, 10);
  });

  it("earns exactly the starting yield when held with reinvestment and no shift", () => {
    for (const horizon of [1, 3, 10]) {
      const r = horizonReturn(street({ yield_: 0.045 }), horizon, 0, { reinvest: true });
      expect(r.annualizedReturn).toBeCloseTo(0.045, 10);
    }
  });

  it("starts every shocked benchmark at par", () => {
    const [b] = benchmarkImpacts([{ label: "10Y", years: 10, yield: 5 }], { kind: "parallel-up", sizeBps: 100 }, ["10Y"]);
    expect(b.pctChange).toBeCloseTo(textbook(street({ yield_: 0.06 })) / 100 - 1, 10);
  });

  it("carries through a portfolio", () => {
    const book = [street({ face: 50_000 }), street({ face: 25_000, years: 2, coupon: 0.04, yield_: 0.048 })];
    const m = portfolioMetrics(book);
    const each = book.map(bondAnalytics);
    expect(m.totalValue).toBeCloseTo(each[0].price + each[1].price, 8);
    expect(m.dv01).toBeCloseTo(each[0].dv01 + each[1].dv01, 10);
    expect(portfolioKeyRates(book).reduce((s, k) => s + k.krd, 0)).toBeCloseTo(m.weightedDuration, 10);
    const [flat, up] = portfolioScenario(book, [0, 50]);
    expect(flat.dollarChange).toBeCloseTo(0, 8);
    expect(up.newPrice).toBeCloseTo(book.reduce((s, b) => s + textbook({ ...b, yield_: b.yield_ + 0.005 }), 0), 6);
  });
});

describe("repo financing", () => {
  const curve = [
    { years: 1 / 12, yieldPct: 4.3, label: "1M" },
    { years: 2, yieldPct: 4.8, label: "2Y" },
    { years: 10, yieldPct: 5.0, label: "10Y" },
  ];
  const at = (repo?: number) => carryRollDown(curve, 0.25, repo).find((p) => p.label === "10Y")!;

  it("charges repo interest on actual/360", () => {
    expect(at(4.3).financingBps).toBeCloseTo(4.3 * 100 * 0.25 * (365 / 360), 8);
    expect(at(4.3).totalBps).toBeCloseTo(at().carryBps + at().rollBps - at(4.3).financingBps, 8);
  });

  it("nets to zero at the breakeven repo rate", () => {
    expect(at(at().breakevenRepoPct).totalBps).toBeCloseTo(0, 8);
    expect(at(at().breakevenRepoPct).breakevenBps).toBeCloseTo(0, 8);
  });

  it("is unchanged when unfunded", () => {
    expect(at(0)).toEqual(at());
    expect(at().financingBps).toBe(0);
  });
});

describe("quote formatting", () => {
  it.each([[100, "100-00"], [108.1757, "108-05+"], [99.5, "99-16"], [99.999, "100-00"], [98.015625, "98-00+"]])(
    "%f → %s",
    (v, s) => expect(ticks32(v)).toBe(s),
  );
  it("signs basis points and never prints −0", () => {
    expect([signedBps(60.4), signedBps(-13), signedBps(-0.2)]).toEqual(["+60 bps", "−13 bps", "+0 bps"]);
  });
});
