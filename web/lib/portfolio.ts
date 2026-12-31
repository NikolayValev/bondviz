// Portfolio-level fixed-income analytics. Pure functions built on the
// single-bond primitives in finance.ts so a portfolio stays consistent with
// the individual bond views. Each holding's yield is read in its own convention (BondParams).
import {
  bondAnalytics,
  bondKeyRates,
  KEY_RATES,
  scenarioShift,
  TENOR_YEARS,
  type BondParams,
  type KeyRateDuration,
  type ScenarioRow,
} from "@/lib/finance";

export interface HoldingMetrics {
  value: number; // market value (present value of the position)
  weight: number; // share of total portfolio value
  duration: number; // modified duration (yrs)
  convexity: number;
  dv01: number; // dollar value of 1 bp for the position
  yield: number;
}

export interface PortfolioMetrics {
  totalValue: number;
  weightedDuration: number;
  weightedConvexity: number;
  weightedYield: number;
  weightedMaturity: number;
  dv01: number;
  weights: number[];
  holdings: HoldingMetrics[];
}

function analyse(h: BondParams) {
  const a = bondAnalytics(h);
  return { value: a.price, duration: a.duration, convexity: a.convexity, dv01: a.dv01, yield: h.yield_, years: h.years };
}

export function portfolioMetrics(holdings: BondParams[]): PortfolioMetrics {
  const rows = holdings.map(analyse);
  const totalValue = rows.reduce((a, r) => a + r.value, 0);

  const empty: PortfolioMetrics = {
    totalValue: 0,
    weightedDuration: 0,
    weightedConvexity: 0,
    weightedYield: 0,
    weightedMaturity: 0,
    dv01: 0,
    weights: [],
    holdings: [],
  };
  if (totalValue === 0) return rows.length === 0 ? empty : { ...empty, weights: rows.map(() => 0), holdings: rows.map((r) => ({ ...r, weight: 0 })) };

  const weights = rows.map((r) => r.value / totalValue);
  const wsum = (pick: (r: (typeof rows)[number]) => number) =>
    rows.reduce((a, r, i) => a + weights[i] * pick(r), 0);

  return {
    totalValue,
    weightedDuration: wsum((r) => r.duration),
    weightedConvexity: wsum((r) => r.convexity),
    weightedYield: wsum((r) => r.yield),
    weightedMaturity: wsum((r) => r.years),
    dv01: rows.reduce((a, r) => a + r.dv01, 0), // additive dollar measure
    weights,
    holdings: rows.map((r, i) => ({
      value: r.value,
      weight: weights[i],
      duration: r.duration,
      convexity: r.convexity,
      dv01: r.dv01,
      yield: r.yield,
    })),
  };
}

/** Re-price the whole portfolio across parallel yield shifts (every holding's
 *  yield moves by the same amount). Returns rows shaped like the single-bond
 *  ScenarioRow so the existing chart and tables can render them, where
 *  `newPrice` is total portfolio value and `newYield` is the value-weighted
 *  yield after the shift. */
export function portfolioScenario(holdings: BondParams[], shiftsBps: number[]): ScenarioRow[] {
  const base = holdings.map(analyse);
  const total = base.reduce((a, h) => a + h.value, 0);
  const baseYield = total > 0 ? base.reduce((a, h) => a + (h.value / total) * h.yield, 0) : 0;
  const perHolding = holdings.map((h) => scenarioShift(h, shiftsBps));

  return shiftsBps.map((shiftBps, i) => {
    const newPrice = perHolding.reduce((a, rows) => a + rows[i].newPrice, 0);
    const approxDollar = perHolding.reduce((a, rows, j) => a + rows[i].approxPctChange * base[j].value, 0);
    const dollarChange = newPrice - total;
    return {
      shiftBps,
      newYield: baseYield + shiftBps / 10_000,
      newPrice,
      dollarChange,
      pctChange: total > 0 ? dollarChange / total : 0,
      approxPctChange: total > 0 ? approxDollar / total : 0,
    };
  });
}

/**
 * Portfolio key-rate risk. Dollar DV01s are additive across holdings; the portfolio's
 * key-rate durations are those dollars over portfolio value, which equals the
 * value-weighted average of the holdings' KRDs and sums to the weighted duration.
 */
export function portfolioKeyRates(holdings: BondParams[]): KeyRateDuration[] {
  const perHolding = holdings.map((h) => ({ value: bondAnalytics(h).price, krds: bondKeyRates(h) }));
  const total = perHolding.reduce((a, h) => a + h.value, 0);
  return KEY_RATES.map((label, k) => {
    const dollar = perHolding.reduce((a, h) => a + h.krds[k].dv01, 0);
    return { label, years: TENOR_YEARS[label], dv01: dollar, krd: total > 0 ? dollar / (total * 1e-4) : 0 };
  });
}
