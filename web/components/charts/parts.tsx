import type { ReactNode } from "react";

// The pieces every chart shares: tick labels, axes, the legend above the plot and the row of
// source and downloads below it.

/** Tick and axis text. Sizes are SVG units, which equal CSS pixels here. */
export const TICK = { fontSize: 12, fill: "var(--muted)", className: "tabular-nums" } as const;

/** Horizontal gridlines with their values at the left. */
export function YAxis({ ticks, y, width, format }: { ticks: number[]; y: (v: number) => number; width: number; format: (v: number) => string }) {
  return ticks.map((t) => (
    <g key={t} transform={`translate(0,${y(t)})`}>
      <line x1={0} x2={width} stroke="var(--grid)" />
      <text x={-8} dy="0.32em" textAnchor="end" {...TICK}>
        {format(t)}
      </text>
    </g>
  ));
}

/** Short tick marks with their labels under the plot. */
export function XAxis({ ticks, x, top, format }: { ticks: number[]; x: (v: number) => number; top: number; format: (v: number) => string }) {
  return ticks.map((t) => (
    <g key={t} transform={`translate(${x(t)},${top})`}>
      <line y1={0} y2={5} stroke="var(--line-strong)" />
      <text y={20} textAnchor="middle" {...TICK}>
        {format(t)}
      </text>
    </g>
  ));
}

/** What the y axis measures, written above it so it never collides with the tick labels. */
export function YTitle({ children, left }: { children: ReactNode; left: number }) {
  return (
    <text x={-left} y={-16} {...TICK}>
      {children}
    </text>
  );
}

export interface LegendEntry {
  id?: string;
  label: string;
  color: string;
  /** How the series is drawn. */
  mark?: "line" | "dash" | "box" | "dot";
  opacity?: number;
}

export function Swatch({ color, mark = "line", opacity }: Omit<LegendEntry, "label">) {
  return (
    <svg width="18" height="12" viewBox="0 0 18 12" aria-hidden="true" className="shrink-0" style={{ opacity }}>
      {mark === "box" ? (
        <rect x="3" y="1" width="12" height="10" rx="2" fill={color} />
      ) : mark === "dot" ? (
        <circle cx="9" cy="6" r="4" fill={color} />
      ) : (
        <line x1="1" x2="17" y1="6" y2="6" stroke={color} strokeWidth="2.5" strokeDasharray={mark === "dash" ? "5 3" : undefined} />
      )}
    </svg>
  );
}

export function ChartLegend({ items }: { items: LegendEntry[] }) {
  if (items.length < 2) return null;
  return (
    <ul className="mb-2 flex flex-wrap gap-x-5 gap-y-1 text-sm text-muted">
      {items.map((i) => (
        <li key={i.id ?? i.label} className="inline-flex items-center gap-2">
          <Swatch color={i.color} mark={i.mark} opacity={i.opacity} />
          {i.label}
        </li>
      ))}
    </ul>
  );
}

/** Source on the left, downloads on the right. */
export function ChartFoot({ source, children }: { source?: ReactNode; children?: ReactNode }) {
  if (!source && !children) return null;
  return (
    <div className="mt-2 flex flex-wrap items-center justify-between gap-x-6 gap-y-1 text-sm text-faint">
      <span>{source}</span>
      {children && <div className="ml-auto">{children}</div>}
    </div>
  );
}
