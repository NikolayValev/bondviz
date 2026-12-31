import type { YieldRow } from "@/lib/types";
import { iso } from "@/lib/format";

// Daily curves for the client pages, shared for the length of a visit: the App Router keeps this
// module alive across pages, so moving between tools doesn't fetch the same curves again.

/** Two years of trading days, with a little extra so "two years ago" exists. */
export const TWO_YEARS = 745;

const cache = new Map<number, Promise<YieldRow[]>>();
const DAY_MS = 86_400_000;

/** Curves for the past `days` calendar days, oldest first. Rejects when the feed has none, and
 *  forgets a failed request so the next call tries again. */
export function loadTreasuryRows(days: number): Promise<YieldRow[]> {
  const longer = [...cache.keys()].find((d) => d >= days);
  const start = iso(new Date(Date.now() - days * DAY_MS));
  if (longer !== undefined && longer !== days) {
    return cache.get(longer)!.then((rows) => rows.filter((r) => r.date >= start));
  }
  let request = cache.get(days);
  if (!request) {
    request = fetch(`/api/treasury/range?start=${start}&end=${iso(new Date())}`)
      .then((r) => {
        if (!r.ok) throw new Error(`Treasury range returned ${r.status}`);
        return r.json();
      })
      .then((d: { rows?: YieldRow[] }) => {
        if (!d.rows?.length) throw new Error("Treasury range returned no rows");
        return d.rows;
      });
    cache.set(days, request);
    request.catch(() => cache.delete(days));
  }
  return request;
}

/** Test-only: forget everything between cases. */
export function __resetTreasuryRows(): void {
  cache.clear();
}
