/** Shared number/date formatters used across the client pages. */

/** ISO yyyy-mm-dd (UTC) for a Date — used to build API query windows. */
export function iso(d: Date): string {
  return d.toISOString().slice(0, 10);
}

/** Currency-style number with two decimals (e.g. 1,234.50). */
export const money = (v: number) =>
  v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });

/** Whole-number with thousands separators (e.g. volumes, face values). */
export const money0 = (v: number) => v.toLocaleString(undefined, { maximumFractionDigits: 0 });

/** Signed percentage from a ratio, two decimals (e.g. +1.25% / −0.40%). */
export const signedPct = (v: number) =>
  `${v >= 0 ? "+" : "−"}${(Math.abs(v) * 100).toFixed(2)}%`;

/** Signed basis points, whole (e.g. +60 bps / −13 bps). */
export const signedBps = (v: number) => {
  const r = Math.round(Math.abs(v));
  return `${v < 0 && r > 0 ? "−" : "+"}${r} bps`;
};

/** A price per 100 face in Treasury ticks: whole points, 32nds, "+" for half a 32nd (108-05+). */
export function ticks32(per100: number): string {
  const halves = Math.round(per100 * 64);
  const points = Math.floor(halves / 64);
  const rest = halves - points * 64;
  return `${points}-${String(Math.floor(rest / 2)).padStart(2, "0")}${rest % 2 ? "+" : ""}`;
}
