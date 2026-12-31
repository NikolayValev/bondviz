import { curveYieldAt, type BondParams } from "@/lib/finance";
import type { CurvePoint } from "@/lib/types";

/** One holding as it's typed in: percentages, not decimals. */
export interface Position {
  label: string;
  face: number;
  couponPct: number;
  yieldPct: number;
  years: number;
  freq: 1 | 2 | 4;
}

export const round2 = (v: number) => Math.round(v * 100) / 100;

/** The coupon a new Treasury would carry at this yield: the eighth of a point at or below it. */
export const couponFor = (yieldPct: number) => Math.floor(yieldPct * 8) / 8;

/** An example portfolio at today's yields: four Treasuries spread along the curve. */
export function starterPortfolio(curve: CurvePoint[]): Position[] {
  return [
    { label: "2-year note", years: 2, face: 100_000 },
    { label: "5-year note", years: 5, face: 100_000 },
    { label: "10-year note", years: 10, face: 100_000 },
    { label: "30-year bond", years: 30, face: 50_000 },
  ].map((h) => {
    const yieldPct = round2(curveYieldAt(curve, h.years));
    return { ...h, yieldPct, couponPct: couponFor(yieldPct), freq: 2 };
  });
}

/** Holdings as bonds for the risk library. Yields are bond-equivalent, as the market quotes them. */
export function toBonds(positions: Position[]): BondParams[] {
  return positions.map((h) => ({
    face: h.face, coupon: h.couponPct / 100, yield_: h.yieldPct / 100, years: h.years, freq: h.freq, convention: "street",
  }));
}
