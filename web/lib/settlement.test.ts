import { describe, expect, it } from "vitest";
import { bondAnalytics, bondKeyRates, horizonReturn, priceYieldCurve, scenarioShift, solveYield, type BondParams } from "@/lib/finance";
import { accruedInterest, couponSchedule, days30360, nextBusinessDay, typicalMaturity, type DayCount } from "@/lib/settlement";

interface Case {
  settle: string; maturity: string; coupon: number; yield_: number; freq: number; dayCount: DayCount;
  previous: string; next: string; days: number; accrued: number; clean: number; duration: number; convexity: number;
}

// Reference values from QuantLib 1.44 (FixedRateBond; yields compounded per coupon period, simple in
// the last one), which shares no code with this library. The 2008 row is also Excel's documented
// PRICE example, 94.63436162.
const QUANTLIB: Case[] = [
  { settle: "2027-01-04", maturity: "2036-11-15", coupon: 0.0425, yield_: 0.0521, freq: 2, dayCount: "act/act", previous: "2026-11-15", next: "2027-05-15", days: 50, accrued: 0.58701657, clean: 92.66397886, duration: 7.82454763, convexity: 73.617547 },
  { settle: "2027-01-04", maturity: "2056-11-15", coupon: 0.04625, yield_: 0.0559, freq: 2, dayCount: "act/act", previous: "2026-11-15", next: "2027-05-15", days: 50, accrued: 0.63881215, clean: 86.05805734, duration: 14.89764686, convexity: 334.823718 },
  { settle: "2027-01-04", maturity: "2028-12-31", coupon: 0.0475, yield_: 0.0498, freq: 2, dayCount: "act/act", previous: "2026-12-31", next: "2027-06-30", days: 4, accrued: 0.05248619, clean: 99.56891574, duration: 1.87360051, convexity: 4.496671 },
  { settle: "2027-03-01", maturity: "2031-08-31", coupon: 0.04, yield_: 0.045, freq: 2, dayCount: "act/act", previous: "2027-02-28", next: "2027-08-31", days: 1, accrued: 0.01086957, clean: 97.98455348, duration: 4.06436430, convexity: 19.334332 },
  { settle: "2027-03-01", maturity: "2029-02-28", coupon: 0.04, yield_: 0.045, freq: 2, dayCount: "act/act", previous: "2027-02-28", next: "2027-08-31", days: 1, accrued: 0.01086957, clean: 99.05492441, duration: 1.89624122, convexity: 4.585213 },
  { settle: "2028-02-29", maturity: "2032-02-29", coupon: 0.0375, yield_: 0.04, freq: 2, dayCount: "act/act", previous: "2028-02-29", next: "2028-08-31", days: 0, accrued: 0.00000000, clean: 99.08431482, duration: 3.67667501, convexity: 15.867548 },
  { settle: "2027-02-15", maturity: "2037-02-15", coupon: 0.05, yield_: 0.05, freq: 2, dayCount: "act/act", previous: "2027-02-15", next: "2027-08-15", days: 0, accrued: 0.00000000, clean: 100.00000000, duration: 7.79458114, convexity: 73.628731 },
  { settle: "2027-01-04", maturity: "2027-05-15", coupon: 0.0225, yield_: 0.0466, freq: 2, dayCount: "act/act", previous: "2026-11-15", next: "2027-05-15", days: 50, accrued: 0.31077348, clean: 99.13718234, duration: 0.35587711, convexity: 0.253297 },
  { settle: "2008-02-15", maturity: "2017-11-15", coupon: 0.0575, yield_: 0.065, freq: 2, dayCount: "30/360", previous: "2007-11-15", next: "2008-05-15", days: 90, accrued: 1.43750000, clean: 94.63436162, duration: 7.18303603, convexity: 64.897745 },
  { settle: "2027-01-04", maturity: "2034-06-15", coupon: 0.061, yield_: 0.058, freq: 2, dayCount: "30/360", previous: "2026-12-15", next: "2027-06-15", days: 19, accrued: 0.32194444, clean: 101.78943027, duration: 5.91884951, convexity: 42.569091 },
  { settle: "2027-01-31", maturity: "2034-06-15", coupon: 0.061, yield_: 0.058, freq: 4, dayCount: "30/360", previous: "2026-12-15", next: "2027-03-15", days: 46, accrued: 0.77944444, clean: 101.78647438, duration: 5.87637822, convexity: 41.016205 },
  { settle: "2027-01-04", maturity: "2030-03-20", coupon: 0.03, yield_: 0.031, freq: 1, dayCount: "act/act", previous: "2026-03-20", next: "2027-03-20", days: 290, accrued: 2.38356164, clean: 99.69177625, duration: 2.94251031, convexity: 11.864387 },
];

const bond = (c: Case): BondParams => ({
  face: 100, coupon: c.coupon, yield_: c.yield_, years: 0, freq: c.freq, convention: "street",
  times: couponSchedule(c.settle, c.maturity, c.freq, c.dayCount).times,
});

describe("settling between coupons, against QuantLib", () => {
  it.each(QUANTLIB)("$coupon due $maturity, settling $settle ($dayCount, $freq a year)", (c) => {
    const s = couponSchedule(c.settle, c.maturity, c.freq, c.dayCount);
    expect([s.previous, s.dates[0], s.accruedDays]).toEqual([c.previous, c.next, c.days]);
    expect(s.dates.at(-1)).toBe(c.maturity);
    const accrued = accruedInterest(100, c.coupon, c.freq, s);
    expect(accrued).toBeCloseTo(c.accrued, 7);
    const a = bondAnalytics(bond(c));
    expect(a.price - accrued).toBeCloseTo(c.clean, 6);
    expect(a.duration).toBeCloseTo(c.duration, 6);
    expect(a.convexity).toBeCloseTo(c.convexity, 4);
  });
});

describe("the rest of the library off the coupon grid", () => {
  const long = bond(QUANTLIB[0]);
  const last = bond(QUANTLIB.find((c) => c.next === c.maturity)!);

  it.each([["several coupons left", long], ["only the last payment left", last]])("agrees with the full price (%s)", (_, b) => {
    const a = bondAnalytics(b);
    expect(solveYield(b, a.price)).toBeCloseTo(b.yield_, 9);
    expect(priceYieldCurve(b, [b.yield_])[0].price).toBeCloseTo(a.price, 10);
    expect(bondKeyRates(b).reduce((t, k) => t + k.krd, 0)).toBeCloseTo(a.duration, 10);
    const [up] = scenarioShift(b, [1]);
    expect(-up.dollarChange).toBeCloseTo(a.dv01, 4);
    // Held with no change in yields, it earns its yield.
    expect(horizonReturn(b, a.times.at(-1)! / 2, 0, { reinvest: true }).annualizedReturn).toBeCloseTo(b.yield_, 10);
  });

  it("matches the whole-period schedule when it settles on a coupon date", () => {
    const { times, accruedDays } = couponSchedule("2027-02-15", "2037-02-15", 2);
    expect(accruedDays).toBe(0);
    const terms = { face: 100, coupon: 0.04, yield_: 0.05, years: 10, freq: 2, convention: "street" as const };
    expect(bondAnalytics({ ...terms, times }).price).toBeCloseTo(bondAnalytics(terms).price, 12);
  });
});

describe("coupon dates", () => {
  it("pays on month-ends when the bond matures on one", () => {
    expect(couponSchedule("2027-01-04", "2028-11-30", 2).dates).toEqual(["2027-05-31", "2027-11-30", "2028-05-31", "2028-11-30"]);
  });
  it("doesn't drift when a month is too short", () => {
    expect(couponSchedule("2027-01-04", "2028-08-30", 2).dates).toEqual(["2027-02-28", "2027-08-30", "2028-02-29", "2028-08-30"]);
  });
  it("counts 30/360 days the U.S. way", () => {
    expect(days30360("2007-11-15", "2008-02-15")).toBe(90);
    expect(days30360("2027-01-31", "2027-03-31")).toBe(60);
    expect(days30360("2027-02-28", "2027-08-31")).toBe(180);
    expect(days30360("2027-01-15", "2027-01-31")).toBe(16);
  });
});

describe("nextBusinessDay", () => {
  it.each([
    ["2026-12-31", "2027-01-04"], // New Year's Day is a Friday, then the weekend
    ["2027-01-15", "2027-01-19"], // Martin Luther King Jr. Day
    ["2027-05-28", "2027-06-01"], // Memorial Day
    ["2027-07-02", "2027-07-06"], // July 4 is a Sunday, kept on Monday
    ["2027-06-17", "2027-06-18"], // Juneteenth is a Saturday: the Friday before is open
    ["2027-09-03", "2027-09-07"], // Labor Day
    ["2027-10-08", "2027-10-12"], // Columbus Day
    ["2027-11-10", "2027-11-12"], // Veterans Day
    ["2027-11-24", "2027-11-26"], // Thanksgiving
    ["2027-03-10", "2027-03-11"],
  ])("%s → %s", (day, next) => expect(nextBusinessDay(day)).toBe(next));
});

describe("typicalMaturity", () => {
  it.each([
    ["2027-01-04", 10, "2036-11-15"],
    ["2027-02-14", 10, "2036-11-15"],
    ["2027-02-15", 10, "2037-02-15"],
    ["2027-03-31", 30, "2057-02-15"],
    ["2027-12-01", 2, "2029-11-15"],
    ["2027-04-10", 0.5, "2027-08-15"],
  ])("%s plus %d years → %s", (settle, years, maturity) => expect(typicalMaturity(settle, years)).toBe(maturity));
});
