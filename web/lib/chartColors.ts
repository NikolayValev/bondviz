// Centralized chart palette. Every chart/series color comes from here so a theme change is a
// token edit, not a hunt across components. Values are CSS custom properties defined in
// app/globals.css, each with a light and a dark step.

/** Ordered series colors for multi-series charts. Color follows the entity: assign in this order
 *  and don't repaint the survivors when a series is hidden. */
export const SERIES = [
  "var(--series-1)", // blue
  "var(--series-2)", // orange
  "var(--series-3)", // teal
  "var(--series-4)", // gold
  "var(--series-5)", // rose
  "var(--series-6)", // indigo
] as const;

/** The main series of a chart: "today", "actual". */
export const PRIMARY = SERIES[0];

/** The changed version of the main series: "shocked", "after". */
export const CHANGED = SERIES[1];

/** The quiet line the main one is compared with: "a year ago", "before". */
export const REFERENCE = "var(--series-ref)";

/** One-hue ramp for magnitudes, t in 0–1 from low to high. A CSS color, so it follows the theme. */
export function heatColor(t: number): string {
  const tc = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0));
  const [from, to, f] = tc < 0.5 ? ["--heat-low", "--heat-mid", tc * 2] : ["--heat-mid", "--heat-high", tc * 2 - 1];
  return `color-mix(in oklab, var(${to}) ${+(f * 100).toFixed(1)}%, var(${from}))`;
}
