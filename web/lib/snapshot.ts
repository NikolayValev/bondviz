import { rowToCurve } from "@/lib/finance";
import type { CurvePoint, YieldRow } from "@/lib/types";
import { shiftMonths } from "@/lib/dates";

// The home page's market snapshot: the latest curve, the one a year earlier for comparison, and a
// table of key rates with their changes.

const DAY_MS = 86_400_000;

/** The row dated closest to `targetIso` (rows in any order); null when there are none. */
export function nearestRow<T extends { date: string }>(rows: T[], targetIso: string): T | null {
  const target = Date.parse(targetIso);
  let best: T | null = null;
  let bestDiff = Infinity;
  for (const r of rows) {
    const diff = Math.abs(Date.parse(r.date) - target);
    if (diff < bestDiff) {
      best = r;
      bestDiff = diff;
    }
  }
  return best;
}

/** A row near the target date, or null if the nearest one is more than `toleranceDays` away
 *  (missing data shouldn't pass for "a month ago"). */
function rowNear(rows: YieldRow[], targetIso: string, toleranceDays = 10): YieldRow | null {
  const r = nearestRow(rows, targetIso);
  return r && Math.abs(Date.parse(r.date) - Date.parse(targetIso)) <= toleranceDays * DAY_MS ? r : null;
}

export interface KeyRate {
  label: string;
  /** What it is, for spreads. */
  about?: string;
  kind: "yield" | "spread";
  /** Percent for a yield, bps for a spread. */
  value: number;
  /** Change in bps since the previous day, about a month and about a year earlier; null without
   *  data near that date. */
  day: number | null;
  month: number | null;
  year: number | null;
}

export interface MarketSnapshot {
  date: string;
  curve: CurvePoint[];
  yearAgo: { date: string; curve: CurvePoint[] } | null;
  keyRates: KeyRate[];
}

const yieldOf = (row: YieldRow | null, label: string): number | null => {
  const p = row && rowToCurve(row).find((c) => c.label === label);
  return p ? p.yield : null;
};

/** The rows of the key-rates table: yields, then spreads as "long minus short". */
const RATES: { label: string; about?: string; long: string; short?: string }[] = [
  { label: "3-month", long: "3M" },
  { label: "2-year", long: "2Y" },
  { label: "5-year", long: "5Y" },
  { label: "10-year", long: "10Y" },
  { label: "30-year", long: "30Y" },
  { label: "2s10s", about: "10-year minus 2-year", long: "10Y", short: "2Y" },
  { label: "3m10y", about: "10-year minus 3-month", long: "10Y", short: "3M" },
];

/** The latest curve, the one a year earlier, and how the key rates have changed. */
export function marketSnapshot(rows: YieldRow[]): MarketSnapshot | null {
  const sorted = [...rows].sort((a, b) => (a.date < b.date ? -1 : a.date > b.date ? 1 : 0));
  const latest = sorted.at(-1);
  if (!latest) return null;
  const before = (row: YieldRow | null) => (row === latest ? null : row);
  const day = before(rowNear(sorted.slice(0, -1), latest.date));
  const month = before(rowNear(sorted, shiftMonths(latest.date, -1)));
  const year = before(rowNear(sorted, shiftMonths(latest.date, -12)));

  const keyRates = RATES.flatMap<KeyRate>((r) => {
    const at = (row: YieldRow | null) => {
      const long = yieldOf(row, r.long);
      const short = r.short ? yieldOf(row, r.short) : 0;
      return long === null || short === null ? null : long - short;
    };
    const now = at(latest);
    if (now === null) return [];
    const change = (row: YieldRow | null) => {
      const then = at(row);
      return then === null ? null : (now - then) * 100;
    };
    const kind = r.short ? "spread" : "yield";
    return [{ label: r.label, about: r.about, kind, value: kind === "spread" ? now * 100 : now, day: change(day), month: change(month), year: change(year) }];
  });

  return { date: latest.date, curve: rowToCurve(latest), yearAgo: year ? { date: year.date, curve: rowToCurve(year) } : null, keyRates };
}
