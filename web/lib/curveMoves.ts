import type { CurvePoint, TenorLabel } from "@/lib/types";

// Names for how a curve moved between two dates, from its 2Y and 10Y points, the way rates
// commentary uses them: bear = yields up, bull = yields down; steeper = the 10Y–2Y gap widened.

/** Slope changes smaller than this read as parallel. */
const PARALLEL_BPS = 5;

export interface CurveMove {
  /** Change at each maturity both curves have, in bps. */
  changes: { label: TenorLabel; years: number; bps: number }[];
  /** "Yields are up and the curve is steeper", or null without 2Y and 10Y points. */
  headline: string | null;
  /** The market's name for it, e.g. "bear steepening"; null when yields barely moved. */
  name: string | null;
}

export function curveMove(now: CurvePoint[], then: CurvePoint[]): CurveMove {
  const before = new Map(then.map((p) => [p.label, p.yield]));
  const changes = now.flatMap((p) => {
    const b = before.get(p.label);
    return b === undefined ? [] : [{ label: p.label, years: p.years, bps: (p.yield - b) * 100 }];
  });
  const d2 = changes.find((c) => c.label === "2Y")?.bps;
  const d10 = changes.find((c) => c.label === "10Y")?.bps;
  if (d2 === undefined || d10 === undefined) return { changes, headline: null, name: null };

  const slope = d10 - d2;
  const shape = Math.abs(slope) < PARALLEL_BPS ? "parallel" : slope > 0 ? "steeper" : "flatter";
  const small = Math.max(Math.abs(d2), Math.abs(d10)) < PARALLEL_BPS;
  if (small) return { changes, headline: "The curve has barely moved", name: null };

  const mixed = d2 * d10 < 0 && Math.min(Math.abs(d2), Math.abs(d10)) >= 1;
  if (mixed) {
    return {
      changes,
      headline: slope > 0 ? "Short yields are down, long yields are up" : "Short yields are up, long yields are down",
      name: `twist ${slope > 0 ? "steepening" : "flattening"}`,
    };
  }
  const up = d2 + d10 > 0;
  const mood = up ? "bear" : "bull";
  return shape === "parallel"
    ? { changes, headline: `Yields are ${up ? "up" : "down"} by a similar amount across the curve`, name: `${mood} parallel shift` }
    : { changes, headline: `Yields are ${up ? "up" : "down"} and the curve is ${shape}`, name: `${mood} ${shape === "steeper" ? "steepening" : "flattening"}` };
}

/** The maturity whose yield changed most, for a one-line summary. */
export function largestChange(changes: CurveMove["changes"]): CurveMove["changes"][number] | null {
  return changes.reduce<CurveMove["changes"][number] | null>((a, c) => (a === null || Math.abs(c.bps) > Math.abs(a.bps) ? c : a), null);
}
