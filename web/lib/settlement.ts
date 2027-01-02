// When a bond settles between coupons: its payment dates, the interest already accrued, and the
// time to each payment measured in coupon periods, as the market's price/yield formula needs it.
// Dates are "YYYY-MM-DD" strings (lib/dates).
import { shiftMonths } from "@/lib/dates";

/** How days are counted. Actual/actual is the Treasury rule; 30/360 is usual for U.S. corporate,
 *  agency and municipal bonds. */
export type DayCount = "act/act" | "30/360";

const DAY = 86_400_000;
const utc = (iso: string) => Date.parse(`${iso}T00:00:00Z`);
const toIso = (ms: number) => new Date(ms).toISOString().slice(0, 10);

export const addDays = (iso: string, days: number): string => toIso(utc(iso) + days * DAY);

/** Calendar days from a to b. */
export const daysBetween = (a: string, b: string): number => Math.round((utc(b) - utc(a)) / DAY);

const isMonthEnd = (iso: string) => addDays(iso, 1).endsWith("-01");

/** Days from a to b when every month has 30 (the U.S. rule: month-ends count as the 30th). */
export function days30360(a: string, b: string): number {
  const [y1, m1, d1] = a.split("-").map(Number);
  const [y2, m2, d2] = b.split("-").map(Number);
  const febEnd = (iso: string, m: number) => m === 2 && isMonthEnd(iso);
  const from = febEnd(a, m1) ? 30 : Math.min(d1, 30);
  const to = (febEnd(a, m1) && febEnd(b, m2)) || (d2 === 31 && from === 30) ? 30 : d2;
  return (y2 - y1) * 360 + (m2 - m1) * 30 + (to - from);
}

/** The coupon date `periods` before maturity. A bond that matures on a month's last day pays on
 *  every month's last day. */
function couponDate(maturity: string, periods: number, freq: number): string {
  const d = shiftMonths(maturity, (-periods * 12) / freq);
  return isMonthEnd(maturity) ? addDays(shiftMonths(`${d.slice(0, 7)}-01`, 1), -1) : d;
}

export interface CouponSchedule {
  /** The remaining payment dates; the last is maturity. */
  dates: string[];
  /** Years to each payment: coupon periods from settlement, divided by the coupons a year. */
  times: number[];
  /** The last coupon date on or before settlement, where interest starts to accrue. */
  previous: string;
  accruedDays: number;
  /** Days in the current coupon period. */
  periodDays: number;
}

/** The payments left on a bond bought for `settle`. Requires settle < maturity. */
export function couponSchedule(settle: string, maturity: string, freq: number, dayCount: DayCount = "act/act"): CouponSchedule {
  const dates: string[] = [];
  let previous = maturity;
  for (let k = 1; previous > settle; k++) {
    dates.unshift(previous);
    previous = couponDate(maturity, k, freq);
  }
  const actual = dayCount === "act/act";
  const accruedDays = actual ? daysBetween(previous, settle) : days30360(previous, settle);
  const periodDays = actual ? daysBetween(previous, dates[0]) : 360 / freq;
  const toNext = 1 - accruedDays / periodDays;
  return { dates, times: dates.map((_, i) => (toNext + i) / freq), previous, accruedDays, periodDays };
}

/** Interest the buyer owes the seller for the days since the last coupon. */
export const accruedInterest = (face: number, coupon: number, freq: number, s: Pick<CouponSchedule, "accruedDays" | "periodDays">): number =>
  ((face * coupon) / freq) * (s.accruedDays / s.periodDays);

/** Federal Reserve holidays, when Treasuries can't settle. One on a Sunday moves to Monday; one on
 *  a Saturday isn't moved. */
function isFedHoliday(iso: string): boolean {
  const [, m, d] = iso.split("-").map(Number);
  const weekday = new Date(utc(iso)).getUTCDay();
  const fixed = (date: string) => date === "01-01" || date === "06-19" || date === "07-04" || date === "11-11" || date === "12-25";
  if (fixed(iso.slice(5)) || (weekday === 1 && fixed(addDays(iso, -1).slice(5)))) return true;
  const nth = Math.ceil(d / 7); // the nth such weekday of its month
  if (weekday === 1) return (nth === 3 && (m === 1 || m === 2)) || (m === 5 && d > 24) || (nth === 1 && m === 9) || (nth === 2 && m === 10);
  return weekday === 4 && m === 11 && nth === 4;
}

/** The next day a Treasury bought on `iso` can settle (T+1). */
export function nextBusinessDay(iso: string): string {
  let d = addDays(iso, 1);
  while ([0, 6].includes(new Date(utc(d)).getUTCDay()) || isFedHoliday(d)) d = addDays(d, 1);
  return d;
}

/** A realistic maturity to start from: `years` after the latest mid-quarter 15th (February, May,
 *  August or November), when the Treasury issues its 10- and 30-year bonds. */
export function typicalMaturity(settle: string, years: number): string {
  const [y, m, d] = settle.split("-").map(Number);
  const back = (m + 1) % 3 + (m % 3 === 2 && d < 15 ? 3 : 0);
  return shiftMonths(`${y}-${String(m).padStart(2, "0")}-15`, Math.round(years * 12) - back);
}
