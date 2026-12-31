import { carryRollDown } from "@/lib/carry";
import { curveMove, largestChange } from "@/lib/curveMoves";
import { scenarioShift } from "@/lib/finance";
import { money0, signedBps } from "@/lib/format";
import { pca } from "@/lib/pca";
import { portfolioKeyRates, portfolioMetrics } from "@/lib/portfolio";
import { starterPortfolio, toBonds } from "@/lib/starterPortfolio";
import type { MarketSnapshot } from "@/lib/snapshot";
import type { YieldRow } from "@/lib/types";

// The one-line answers beside each tool on Home, worked out from the same rows and with the same
// functions as the tools themselves. A tool without an answer falls back to its description.

/** Href → today's answer. `rows` is about a year of daily curves, oldest first. */
export function homeAnswers(snap: MarketSnapshot, rows: YieldRow[]): Record<string, string> {
  const out: Record<string, string> = {};
  const { curve, yearAgo } = snap;

  if (yearAgo) {
    const move = curveMove(curve, yearAgo.curve);
    const most = largestChange(move.changes);
    if (move.headline && most) {
      const since = /(steeper|flatter)$/.test(move.headline) ? "than a year ago" : "since a year ago";
      out["/yield-curve"] = `${move.headline} ${since}. The ${most.label} moved most, by ${signedBps(most.bps)}.`;
    }
  }

  const bill = curve[0];
  const points = carryRollDown(curve.map((p) => ({ years: p.years, yieldPct: p.yield, label: p.label })), 0.25, bill?.yield ?? 0);
  if (points.length > 0) {
    const best = points.reduce((a, b) => (b.totalBps > a.totalBps ? b : a));
    out["/carry"] =
      best.totalBps > 0
        ? `Over three months, the ${best.label} earns the most: ${signedBps(best.totalBps)} after borrowing at the ${bill.label} bill rate.`
        : `Over three months, no maturity covers the cost of borrowing at the ${bill.label} bill rate.`;
  }

  const slope = snap.keyRates.find((r) => r.label === "3m10y");
  if (slope) {
    const bps = Math.round(Math.abs(slope.value));
    out["/signal"] =
      slope.value <= 0
        ? `The curve is inverted: ten-year yields are ${bps} bps below three-month bills.`
        : `The curve isn’t inverted: ten-year yields are ${bps} bps above three-month bills.`;
  }

  const factors = pca(rows, 3, "changes");
  if (factors) out["/pca"] = `Mostly one thing: ${Math.round(factors.explained[0] * 100)}% of daily moves over the past year were the whole curve shifting together.`;

  const ten = curve.find((p) => p.label === "10Y");
  if (ten) {
    const y = ten.yield / 100;
    const [r] = scenarioShift({ face: 100, coupon: y, yield_: y, years: 10, freq: 2, convention: "street" }, [100]);
    out["/pricing"] = `A new 10-year Treasury would lose ${Math.abs(r.pctChange * 100).toFixed(1)}% if its yield rose one point from ${ten.yield.toFixed(2)}%.`;
  }

  if (curve.length > 1) {
    const bonds = toBonds(starterPortfolio(curve));
    const m = portfolioMetrics(bonds);
    const krds = portfolioKeyRates(bonds);
    const top = krds.reduce((a, b) => (b.krd > a.krd ? b : a));
    out["/portfolio"] = `The example, $${money0(m.totalValue)} of Treasuries, loses $${money0(m.dv01)} per basis point, the largest part at the ${top.label} point.`;
  }
  return out;
}
