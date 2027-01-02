import { XMLParser } from "fast-xml-parser";
import { YieldRow } from "@/lib/types";

const YIELD_COLS = [
  "BC_1MONTH", "BC_2MONTH", "BC_3MONTH", "BC_6MONTH", "BC_1YEAR", "BC_2YEAR",
  "BC_3YEAR", "BC_5YEAR", "BC_7YEAR", "BC_10YEAR", "BC_20YEAR", "BC_30YEAR",
];

const TREASURY_URL = (year: number) =>
  "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml" +
  `?data=daily_treasury_yield_curve&field_tdr_date_value=${year}`;

// The feed's dates are wall-clock strings like "2025-01-03T00:00:00" with no offset. Parsing
// them with `new Date()` reads them in the server's local zone, and `toISOString()` then shifts
// east-of-UTC servers back a day. Take the calendar date from the string itself instead.
export function toIsoDate(raw: string): string | null {
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(raw.trim());
  if (m) {
    const [, y, mo, d] = m;
    const t = new Date(Date.UTC(+y, +mo - 1, +d));
    return t.getUTCMonth() === +mo - 1 && t.getUTCDate() === +d ? `${y}-${mo}-${d}` : null;
  }
  // Any other format: parse and read back with local getters, which round-trips the wall date.
  const t = new Date(raw);
  if (Number.isNaN(t.getTime())) return null;
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${t.getFullYear()}-${pad(t.getMonth() + 1)}-${pad(t.getDate())}`;
}

export function parseTreasuryXml(xml: string): YieldRow[] {
  const parser = new XMLParser({ ignoreAttributes: true, removeNSPrefix: true });
  const doc = parser.parse(xml);
  const feed = doc?.feed;
  if (!feed?.entry) return [];
  const entries = Array.isArray(feed.entry) ? feed.entry : [feed.entry];

  const rows: YieldRow[] = [];
  for (const entry of entries) {
    const props = entry?.content?.properties;
    if (!props) continue;
    const rawDate = props.NEW_DATE ?? props.DATE ?? props.RecordDate;
    if (!rawDate) continue;
    const date = toIsoDate(String(rawDate));
    if (!date) continue;

    const row: YieldRow = { date };
    for (const col of YIELD_COLS) {
      const v = props[col];
      row[col] = v === undefined || v === null || v === "" ? null : Number(v);
    }
    rows.push(row);
  }
  rows.sort((a, b) => (a.date < b.date ? -1 : a.date > b.date ? 1 : 0));
  return rows;
}

/** True while a year may have no curve yet: any future year, and the first days of January. The
 *  first business day is at the latest January 4, and its curve is out that evening in New York. */
function notYetPublished(year: number, now = new Date()): boolean {
  const current = now.getUTCFullYear();
  return year > current || (year === current && now.getUTCMonth() === 0 && now.getUTCDate() <= 5);
}

/** Every daily curve of a calendar year. Until a year's first curve is out the feed answers with an
 *  error, which means "no rows yet" rather than an outage. */
export async function fetchTreasuryYear(year: number): Promise<YieldRow[]> {
  // Past years are settled history and effectively never change, so cache them
  // for a week; only the current year still moves, so keep it on the hourly TTL.
  const isPastYear = year < new Date().getUTCFullYear();
  const revalidate = isPastYear ? 60 * 60 * 24 * 7 : 3600;
  try {
    const res = await fetch(TREASURY_URL(year), { next: { revalidate } });
    if (!res.ok) throw new Error(`Treasury feed ${year} returned ${res.status}`);
    return parseTreasuryXml(await res.text());
  } catch (err) {
    if (notYetPublished(year)) return [];
    throw err;
  }
}

/** The most recent daily curve: this year's last, or last year's until this year has one. */
export async function fetchLatestTreasuryRow(): Promise<YieldRow> {
  const year = new Date().getUTCFullYear();
  let rows = await fetchTreasuryYear(year);
  if (rows.length === 0) rows = await fetchTreasuryYear(year - 1);
  if (rows.length === 0) throw new Error("Treasury feed has no recent curve");
  return rows[rows.length - 1];
}
