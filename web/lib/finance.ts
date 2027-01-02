import { interp } from "@/lib/interp";
import { CurvePoint, Kpis, TenorLabel, YieldRow } from "@/lib/types";

export const TENOR_YEARS: Record<TenorLabel, number> = {
  "1M": 1 / 12, "2M": 2 / 12, "3M": 3 / 12, "6M": 6 / 12,
  "1Y": 1, "2Y": 2, "3Y": 3, "5Y": 5, "7Y": 7, "10Y": 10, "20Y": 20, "30Y": 30,
};

export const BC_TO_TENOR: Record<string, TenorLabel> = {
  BC_1MONTH: "1M", BC_2MONTH: "2M", BC_3MONTH: "3M", BC_6MONTH: "6M",
  BC_1YEAR: "1Y", BC_2YEAR: "2Y", BC_3YEAR: "3Y", BC_5YEAR: "5Y",
  BC_7YEAR: "7Y", BC_10YEAR: "10Y", BC_20YEAR: "20Y", BC_30YEAR: "30Y",
};

/** Convert a spread/level in percentage points to basis points. */
export const toBps = (pp: number): number => pp * 100;

// --- Bond pricing & risk analytics (continuous compounding) -----------------
// Mirrors src/bondviz/pricing.py and scenarios.py. The single source of truth
// for a bond's cashflows is bondCashflows; pricing and the duration/convexity
// analytics both build on it so they stay numerically consistent.

export interface Cashflows {
  cashflows: number[];
  times: number[];
}

/** Discrete coupon schedule: payment dates 1/freq … years and per-period
 *  coupons (face·coupon/freq) with the face value added to the final payment. */
export function bondCashflows(face: number, coupon: number, years: number, freq = 2): Cashflows {
  const n = Math.max(1, Math.round(years * freq));
  const times = Array.from({ length: n }, (_, i) => (i + 1) / freq);
  return { cashflows: paymentsAt(times, face, coupon, freq), times };
}

/** A coupon at each time, and the face value with the last. */
const paymentsAt = (times: number[], face: number, coupon: number, freq: number): number[] =>
  times.map((_, i) => (face * coupon) / freq + (i === times.length - 1 ? face : 0));

/** Present value of explicit cashflows under continuous compounding. */
export function priceFromCashflows(cashflows: number[], times: number[], yieldRate: number): number {
  let pv = 0;
  for (let i = 0; i < cashflows.length; i++) pv += cashflows[i] * Math.exp(-yieldRate * times[i]);
  return pv;
}

/** Present value of a fixed-coupon bond — discounts a discrete schedule so the
 *  price is consistent with the duration/convexity analytics below. */
export function pvContinuous(face: number, coupon: number, yieldRate: number, years: number, freq = 2): number {
  const { cashflows, times } = bondCashflows(face, coupon, years, freq);
  return priceFromCashflows(cashflows, times, yieldRate);
}

/** Macaulay duration = Σ(tᵢ·CFᵢ·e^(−y·tᵢ)) / price. */
export function macaulayDuration(cashflows: number[], times: number[], yieldRate: number): number {
  const price = priceFromCashflows(cashflows, times, yieldRate);
  let weighted = 0;
  for (let i = 0; i < cashflows.length; i++) weighted += times[i] * cashflows[i] * Math.exp(-yieldRate * times[i]);
  return weighted / price;
}

/** Modified duration. Under continuous compounding it equals Macaulay duration
 *  (no 1/(1+y/m) adjustment); kept as its own function to document intent. */
export function modifiedDuration(cashflows: number[], times: number[], yieldRate: number): number {
  return macaulayDuration(cashflows, times, yieldRate);
}

/** Convexity = Σ(tᵢ²·CFᵢ·e^(−y·tᵢ)) / price. */
export function convexity(cashflows: number[], times: number[], yieldRate: number): number {
  const price = priceFromCashflows(cashflows, times, yieldRate);
  let weighted = 0;
  for (let i = 0; i < cashflows.length; i++) weighted += times[i] * times[i] * cashflows[i] * Math.exp(-yieldRate * times[i]);
  return weighted / price;
}

// --- Yield conventions --------------------------------------------------------
// The functions above take a continuously compounded yield, like the Python reference. Markets
// quote bonds differently: a "street" (bond-equivalent) yield compounds once per coupon period,
// so a 5% semiannual bond at a 5% yield is worth par. Treasury's own par yields are quoted this
// way. bondAnalytics converts at the edge and restates the risk measures per unit of the quoted
// yield, so both conventions share one discounting core.

export type YieldConvention = "street" | "continuous";

/** A yield compounded `freq` times a year → the continuous yield with the same discount factors. */
export const toContinuous = (y: number, freq: number): number => freq * Math.log(1 + y / freq);

/** The inverse of toContinuous. */
export const fromContinuous = (yc: number, freq: number): number => freq * (Math.exp(yc / freq) - 1);

/** The continuous yield behind a quoted one. */
const quotedToContinuous = (y: number, freq: number, convention: YieldConvention): number =>
  convention === "street" ? toContinuous(y, freq) : y;

/** How often a street yield compounds: once per coupon period. In a bond's last period the market
 *  switches to simple interest up to the only payment left, which is compounding once over that
 *  shorter time. The two agree when a whole period remains. */
const compounding = (times: number[], freq: number): number => (times.length === 1 ? 1 / times[0] : freq);

export interface BondParams {
  face: number;
  coupon: number;
  yield_: number;
  years: number;
  /** Years to each payment, for a bond settling between coupons (lib/settlement). When given, it
   *  replaces the whole periods implied by `years`, and prices include accrued interest. */
  times?: number[];
  freq?: number;
  /** How `yield_` is quoted. Defaults to continuous (the Python reference); the app's pages pass "street". */
  convention?: YieldConvention;
}

/** A bond before its yield is known. */
export type BondTerms = Omit<BondParams, "yield_">;

const flows = ({ face, coupon, years, times, freq = 2 }: BondTerms): Cashflows =>
  times ? { cashflows: paymentsAt(times, face, coupon, freq), times } : bondCashflows(face, coupon, years, freq);

export interface BondAnalytics {
  cashflows: number[];
  times: number[];
  /** The quoted yield restated with continuous compounding, for discounting. */
  continuousYield: number;
  /** What the payments are worth: the full price, with any accrued interest in it. */
  price: number;
  /** Macaulay duration: the value-weighted average time to each cashflow, in years. */
  macaulay: number;
  /** −(1/P)·dP/dy per unit of the quoted yield. */
  duration: number;
  /** (1/P)·d²P/dy² per unit of the quoted yield, squared. */
  convexity: number;
  /** Dollar price change for a 1bp move in the quoted yield. */
  dv01: number;
}

/**
 * Price and risk of a bond at a quoted yield. With street compounding (m periods a year) and
 * v = 1 + y/m: duration = Macaulay / v and convexity = Σ tᵢ(tᵢ + 1/m)·PVᵢ / (P·v²). As m → ∞
 * both become the continuous formulas.
 */
export function bondAnalytics(p: BondParams): BondAnalytics {
  const convention = p.convention ?? "continuous";
  const { cashflows, times } = flows(p);
  const freq = compounding(times, p.freq ?? 2);
  const yc = quotedToContinuous(p.yield_, freq, convention);
  const price = priceFromCashflows(cashflows, times, yc);
  const macaulay = macaulayDuration(cashflows, times, yc);
  const rawConvexity = convexity(cashflows, times, yc);
  const v = convention === "street" ? 1 + p.yield_ / freq : 1;
  const duration = macaulay / v;
  return {
    cashflows,
    times,
    continuousYield: yc,
    price,
    macaulay,
    duration,
    convexity: convention === "street" ? (rawConvexity + macaulay / freq) / (v * v) : rawConvexity,
    dv01: duration * price * 1e-4,
  };
}

/** Key-rate durations per unit of the quoted yield; they sum to bondAnalytics(p).duration. */
export function bondKeyRates(p: BondParams, keyLabels?: TenorLabel[]): KeyRateDuration[] {
  const { cashflows, times, continuousYield } = bondAnalytics(p);
  const v = p.convention === "street" ? 1 + p.yield_ / compounding(times, p.freq ?? 2) : 1;
  return keyRateDurations(cashflows, times, continuousYield, keyLabels).map((k) => ({
    ...k,
    krd: k.krd / v,
    dv01: k.dv01 / v,
  }));
}

export interface ScenarioRow {
  shiftBps: number;
  newYield: number;
  newPrice: number;
  dollarChange: number;
  pctChange: number;
  approxPctChange: number;
}

/** Re-price a bond across parallel yield shifts (bps). Each row carries the
 *  full reprice and the duration+convexity approximation of the % change
 *  (ΔP/P ≈ −D·Δy + ½·C·Δy²) so the UI can show how the quadratic tracks. */
export function scenarioShift(params: BondParams, shiftsBps: number[]): ScenarioRow[] {
  const { cashflows, times, price: basePrice, duration: dur, convexity: conv } = bondAnalytics(params);
  const freq = compounding(times, params.freq ?? 2);

  return shiftsBps.map((shiftBps) => {
    const dy = shiftBps / 10_000;
    const newYield = params.yield_ + dy;
    const newPrice = priceFromCashflows(
      cashflows,
      times,
      quotedToContinuous(newYield, freq, params.convention ?? "continuous"),
    );
    const dollarChange = newPrice - basePrice;
    return {
      shiftBps,
      newYield,
      newPrice,
      dollarChange,
      pctChange: dollarChange / basePrice,
      approxPctChange: -dur * dy + 0.5 * conv * dy * dy,
    };
  });
}

// --- Key-rate durations --------------------------------------------------------

/** Key-rate tenors used for bucketed risk (labels from TENOR_YEARS). */
export const KEY_RATES: TenorLabel[] = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"];

/** Weight of key k at time t: a "tent" that is 1 at key k and falls linearly to 0 at the
 *  neighbouring keys (flat beyond the first and last). The weights sum to 1 at every t. */
export function keyRateWeight(t: number, keys: number[], k: number): number {
  const n = keys.length;
  if (t <= keys[0]) return k === 0 ? 1 : 0;
  if (t >= keys[n - 1]) return k === n - 1 ? 1 : 0;
  const prev = keys[k - 1];
  const next = keys[k + 1];
  if (k > 0 && t > prev && t <= keys[k]) return (t - prev) / (keys[k] - prev);
  if (k < n - 1 && t >= keys[k] && t < next) return (next - t) / (next - keys[k]);
  return 0;
}

export interface KeyRateDuration {
  label: TenorLabel;
  years: number;
  /** Partial duration: −(1/P)·∂P/∂(key rate), in years. */
  krd: number;
  /** Dollar value of a 1bp rise at this key rate alone. */
  dv01: number;
}

/**
 * Key-rate (partial) durations. Shifting the yield by a tent centred on key k moves each
 * cashflow's rate by w_k(tᵢ)·Δy, so −(1/P)·∂P/∂Δy = Σ tᵢ·w_k(tᵢ)·CFᵢ·e^(−y·tᵢ) / P. That is the
 * exact limit of bumping key k by 1bp and repricing. Because the tents sum to 1, the key-rate
 * durations sum to the bond's modified duration: the parallel risk, split into curve buckets.
 */
export function keyRateDurations(
  cashflows: number[],
  times: number[],
  yieldRate: number,
  keyLabels: TenorLabel[] = KEY_RATES,
): KeyRateDuration[] {
  const keys = keyLabels.map((l) => TENOR_YEARS[l]);
  const price = priceFromCashflows(cashflows, times, yieldRate);
  return keyLabels.map((label, k) => {
    let weighted = 0;
    for (let i = 0; i < cashflows.length; i++) {
      weighted += times[i] * keyRateWeight(times[i], keys, k) * cashflows[i] * Math.exp(-yieldRate * times[i]);
    }
    const krd = weighted / price;
    return { label, years: keys[k], krd, dv01: krd * price * 1e-4 };
  });
}

/** Turn selected ± magnitudes (bps) into a sorted symmetric set including 0. */
export function symmetricShifts(magnitudes: number[]): number[] {
  const set = new Set<number>([0]);
  for (const m of magnitudes) {
    set.add(m);
    set.add(-m);
  }
  return [...set].sort((a, b) => a - b);
}

/** DV01 — dollar value of a 1 bp yield rise (≈ modified duration · price · 1e-4). */
export function dv01(cashflows: number[], times: number[], yieldRate: number): number {
  const price = priceFromCashflows(cashflows, times, yieldRate);
  return modifiedDuration(cashflows, times, yieldRate) * price * 1e-4;
}

/** Current yield = annual coupon / price. */
export function currentYield(face: number, coupon: number, price: number): number {
  return (face * coupon) / price;
}

/** Annual coupon income in dollars. */
export function couponIncome(face: number, coupon: number): number {
  return face * coupon;
}

/** Solve for the yield that reprices the bond to a target price, quoted in the bond's convention.
 *  Price is monotonically decreasing in yield, so a bisection is robust. */
export function solveYield(bond: BondTerms, targetPrice: number): number {
  const { cashflows, times } = flows(bond);
  const yc = solveContinuousYield(cashflows, times, targetPrice);
  return bond.convention === "street" ? fromContinuous(yc, compounding(times, bond.freq ?? 2)) : yc;
}

function solveContinuousYield(cashflows: number[], times: number[], targetPrice: number): number {
  const priceAt = (y: number) => priceFromCashflows(cashflows, times, y);
  let lo = -0.5;
  let hi = 2.0;
  // priceAt(lo) is high, priceAt(hi) is low; find y with priceAt(y) == target.
  for (let i = 0; i < 200; i++) {
    const mid = (lo + hi) / 2;
    const p = priceAt(mid);
    if (Math.abs(p - targetPrice) < 1e-10) return mid;
    if (p > targetPrice) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

export interface PriceYieldPoint {
  yield: number;
  price: number;
}

/** Price as a function of the quoted yield — the convexity "bowl". */
export function priceYieldCurve(bond: BondTerms, yields: number[]): PriceYieldPoint[] {
  const { cashflows, times } = flows(bond);
  const freq = compounding(times, bond.freq ?? 2);
  return yields.map((y) => ({
    yield: y,
    price: priceFromCashflows(cashflows, times, quotedToContinuous(y, freq, bond.convention ?? "continuous")),
  }));
}

export interface DiscountedCashflow {
  t: number;
  cf: number;
  pv: number;
}

/** Per-period cashflows and their present values (these PVs sum to the price). */
export function discountedCashflows(
  cashflows: number[],
  times: number[],
  yieldRate: number,
): DiscountedCashflow[] {
  return cashflows.map((cf, i) => ({ t: times[i], cf, pv: cf * Math.exp(-yieldRate * times[i]) }));
}

export interface HorizonResult {
  couponIncome: number; // cashflows received on/before the horizon (incl. face if matured)
  reinvestmentIncome: number; // interest earned on those cashflows up to the horizon
  bondValue: number; // value of remaining cashflows, discounted to the horizon at the new yield
  totalValue: number; // couponIncome + reinvestmentIncome + bondValue
  initialPrice: number;
  totalReturn: number; // totalValue / initialPrice − 1
  annualizedReturn: number; // per year, compounded the way the bond's yield is quoted
}

/**
 * Holding-period total return: collect coupons to the horizon, then value the remaining bond
 * there under a parallel yield shift. By default coupons sit as cash, as in the Python
 * reference. With `reinvest` they earn the starting yield until the horizon, so with no shift
 * the annualized return is exactly the yield you bought at.
 */
export function horizonReturn(
  params: BondParams,
  horizonYears: number,
  shiftBps: number,
  { reinvest = false }: { reinvest?: boolean } = {},
): HorizonResult {
  const convention = params.convention ?? "continuous";
  const { cashflows, times, price: initialPrice, continuousYield } = bondAnalytics(params);
  const freq = compounding(times, params.freq ?? 2);
  const newYield = quotedToContinuous(params.yield_ + shiftBps / 10_000, freq, convention);

  let income = 0;
  let reinvested = 0;
  let bondValue = 0;
  const eps = 1e-9;
  for (let i = 0; i < cashflows.length; i++) {
    if (times[i] <= horizonYears + eps) {
      income += cashflows[i];
      if (reinvest) reinvested += cashflows[i] * (Math.exp(continuousYield * Math.max(0, horizonYears - times[i])) - 1);
    } else {
      bondValue += cashflows[i] * Math.exp(-newYield * (times[i] - horizonYears));
    }
  }
  const totalValue = income + reinvested + bondValue;
  const totalReturn = totalValue / initialPrice - 1;
  const continuousReturn = horizonYears > 0 ? Math.log(totalValue / initialPrice) / horizonYears : 0;
  const annualizedReturn = convention === "street" ? fromContinuous(continuousReturn, freq) : continuousReturn;
  return { couponIncome: income, reinvestmentIncome: reinvested, bondValue, totalValue, initialPrice, totalReturn, annualizedReturn };
}

export function discountFactors(yieldRate: number, tenors: number[]): { t: number; df: number }[] {
  return tenors.map((t) => ({ t, df: Math.exp(-yieldRate * t) }));
}

function numOrNull(v: unknown): number | null {
  return typeof v === "number" && !Number.isNaN(v) ? v : null;
}

export function computeCurveKpis(row: Record<string, unknown>): Kpis {
  const y10 = numOrNull(row.BC_10YEAR);
  const y2 = numOrNull(row.BC_2YEAR);
  const y3m = numOrNull(row.BC_3MONTH);
  return {
    tenYear: y10,
    twos10s: y10 !== null && y2 !== null ? y10 - y2 : null,
    threeM10Y: y10 !== null && y3m !== null ? y10 - y3m : null,
  };
}

export function rowToCurve(row: Record<string, unknown>): CurvePoint[] {
  const pts: CurvePoint[] = [];
  for (const [bc, label] of Object.entries(BC_TO_TENOR)) {
    const v = numOrNull(row[bc]);
    if (v !== null) pts.push({ label, years: TENOR_YEARS[label], yield: v });
  }
  return pts.sort((a, b) => a.years - b.years);
}

/** The curve's yield (percent) at any maturity: straight lines between quotes, flat past the ends. */
export function curveYieldAt(curve: CurvePoint[], years: number): number {
  return interp(years, curve.map((p) => p.years), curve.map((p) => p.yield));
}

export function spreadSeries(rows: YieldRow[]): {
  twos10s: [number, number][];
  threeM10Y: [number, number][];
} {
  const twos10s: [number, number][] = [];
  const threeM10Y: [number, number][] = [];
  for (const r of rows) {
    const t = new Date(r.date).getTime();
    const y10 = numOrNull(r.BC_10YEAR);
    const y2 = numOrNull(r.BC_2YEAR);
    const y3m = numOrNull(r.BC_3MONTH);
    if (y10 !== null && y2 !== null) twos10s.push([t, y10 - y2]);
    if (y10 !== null && y3m !== null) threeM10Y.push([t, y10 - y3m]);
  }
  return { twos10s, threeM10Y };
}
