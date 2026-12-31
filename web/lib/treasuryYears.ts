import { fetchTreasuryYear } from "@/lib/treasury";
import type { YieldRow } from "@/lib/types";

/** Every daily curve between two ISO dates, one feed request per calendar year, in parallel.
 *  Years that fail are reported rather than silently missing; if all of them fail, this throws. */
export async function fetchTreasuryRange(start: string, end: string): Promise<{ rows: YieldRow[]; missingYears: number[] }> {
  const y0 = Number(start.slice(0, 4));
  const y1 = Number(end.slice(0, 4));
  const years = Array.from({ length: Math.max(0, y1 - y0 + 1) }, (_, i) => y0 + i);
  const settled = await Promise.allSettled(years.map(fetchTreasuryYear));
  const missingYears = years.filter((_, i) => settled[i].status === "rejected");
  if (years.length > 0 && missingYears.length === years.length) throw new Error("Treasury feed unavailable");
  const rows = settled
    .flatMap((r) => (r.status === "fulfilled" ? r.value : []))
    .filter((r) => r.date >= start && r.date <= end);
  return { rows, missingYears };
}

/** The start and end of a request, or null when either is missing, malformed or before the feed
 *  begins (1990), so a stray query can't fan out into thousands of requests. */
export function parseRange(url: string): { start: string; end: string } | null {
  const q = new URL(url).searchParams;
  const [start, end] = [q.get("start") ?? "", q.get("end") ?? ""];
  const valid = (d: string) => /^\d{4}-\d{2}-\d{2}$/.test(d) && !Number.isNaN(Date.parse(d)) && d >= "1990-01-01";
  const lastYear = new Date().getUTCFullYear() + 1;
  return valid(start) && valid(end) && start <= end && Number(end.slice(0, 4)) <= lastYear ? { start, end } : null;
}
