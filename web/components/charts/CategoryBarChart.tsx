"use client";
import { memo, useId, useMemo, type ReactNode } from "react";
import { scaleBand, scaleLinear } from "d3-scale";
import { useResizeObserver } from "@/components/charts/useResizeObserver";
import { ExportButtons } from "@/components/ui/ExportButtons";
import { categoryTable } from "@/lib/exportCsv";
import { nearestIndex, readoutDecimals } from "@/lib/crosshair";
import { useCrosshair } from "@/components/charts/useCrosshair";
import { ChartReadout } from "@/components/charts/ChartReadout";
import { ChartFoot, ChartLegend, TICK, YAxis, YTitle, type LegendEntry } from "@/components/charts/parts";

export interface BarSeries {
  id: string;
  label: string;
  color: string;
  values: (number | null)[];
}

export interface CategoryBarChartProps {
  categories: string[];
  /** Stacked: positive values up from zero, negative ones down. */
  series: BarSeries[];
  ariaLabel: string;
  yLabel?: string;
  yUnit?: string;
  /** Tick label formatter; defaults to whole numbers plus yUnit. */
  formatY?: (v: number) => string;
  /** Marks each stack's net total with a dot under this name. */
  net?: string;
  /** Writes the value at the end of each bar (single series), when there's room. */
  valueLabels?: (v: number) => string;
  /** A dashed reference line at a position along the categories: 0 is the first bar, 1 the next. */
  reference?: { at: number; label: string };
  width?: number;
  height?: number;
  /** Shows CSV / PNG download buttons; the title heads the image and names the files. */
  exportTitle?: string;
  /** Header of the category column in the CSV. */
  categoryLabel?: string;
  source?: ReactNode;
}

const M = { top: 12, right: 16, bottom: 28, left: 52 };
const MAX_BAR = 24;
const GAP = 2; // surface showing between stacked segments
const RADIUS = 3;

/** A bar with its data end rounded and its baseline end square. */
function barPath(x: number, w: number, from: number, to: number, rounded: boolean): string {
  const r = rounded ? Math.min(RADIUS, w / 2, Math.abs(to - from)) : 0;
  const s = to < from ? 1 : -1; // up or down the screen
  return `M${x},${from}V${to + s * r}Q${x},${to} ${x + r},${to}H${x + w - r}Q${x + w},${to} ${x + w},${to + s * r}V${from}Z`;
}

export const CategoryBarChart = memo(function CategoryBarChart(props: CategoryBarChartProps) {
  const { ref, width: measured } = useResizeObserver<HTMLDivElement>();
  const width = props.width ?? measured;
  const height = props.height ?? 300;
  const hintId = useId();
  const top = props.yLabel || props.reference ? M.top + 16 : M.top;

  const c = useMemo(() => {
    if (width === 0 || props.categories.length === 0) return null;
    const iw = Math.max(1, width - M.left - M.right);
    const ih = Math.max(1, height - top - M.bottom);

    // Stack extents per category to size the y domain.
    const stacks = props.categories.map((_, j) => {
      let pos = 0;
      let neg = 0;
      for (const s of props.series) {
        const v = s.values[j] ?? 0;
        if (v >= 0) pos += v;
        else neg += v;
      }
      return { pos, neg, net: pos + neg };
    });
    const lo = Math.min(0, ...stacks.map((s) => s.neg));
    const hi = Math.max(0, ...stacks.map((s) => s.pos));

    const x = scaleBand<string>().domain(props.categories).range([0, iw]).padding(0.25);
    const y = scaleLinear().domain(lo === hi ? [0, 1] : [lo, hi]).range([ih, 0]).nice();
    const bw = Math.min(MAX_BAR, x.bandwidth());
    const centers = props.categories.map((cat) => (x(cat) ?? 0) + x.bandwidth() / 2);

    const bars: { key: string; d: string; fill: string }[] = [];
    props.categories.forEach((cat, j) => {
      const drawn = props.series.map((s) => ({ s, v: s.values[j] ?? 0 })).filter((b) => b.v !== 0);
      const lastUp = drawn.findLast((b) => b.v > 0);
      const lastDown = drawn.findLast((b) => b.v < 0);
      let up = 0;
      let down = 0;
      for (const b of drawn) {
        const base = b.v > 0 ? up : down;
        const end = base + b.v;
        if (b.v > 0) up = end;
        else down = end;
        const isEnd = b === lastUp || b === lastDown;
        // Every segment but the first starts a hairline past the one before it.
        const from = y(base) - (base === 0 ? 0 : Math.sign(b.v) * GAP);
        const to = Math.abs(y(end) - y(base)) < 1 + GAP ? from - Math.sign(b.v) : y(end);
        bars.push({ key: `${b.s.id}-${cat}`, d: barPath(centers[j] - bw / 2, bw, from, to, isEnd), fill: b.s.color });
      }
    });

    // Label every nth category when the bands are narrower than a label (about 7.4px a character
    // at 12px, plus a gap), so "10Y20Y30Y" doesn't run together on a phone.
    const longest = Math.max(...props.categories.map((cat) => cat.length));
    const labelEvery = Math.max(1, Math.ceil((longest * 7.4 + 8) / x.step()));
    return { iw, ih, step: x.step(), y, bars, bw, centers, stacks, yTicks: y.ticks(5), plain: y.tickFormat(5), span: hi - lo, labelEvery };
  }, [props.categories, props.series, width, height, top]);

  const fmtY = props.formatY ?? ((v: number) => `${c?.plain(v) ?? v}${props.yUnit ?? ""}`);

  const cross = useCrosshair(props.categories);
  const readout = useMemo(() => {
    if (!c || cross.index === null) return null;
    const j = cross.index;
    const unit = props.yUnit ?? "";
    const decimals = /^\s*bps?$/.test(unit) ? 0 : readoutDecimals(c.span);
    const fmt = props.formatY ?? ((v: number) => `${v.toFixed(decimals).replace(/^-/, "−")}${unit}`);
    const rows = props.series
      .map((s) => ({ id: s.id, label: s.label, color: s.color, value: s.values[j] }))
      .filter((r): r is typeof r & { value: number } => r.value !== null && r.value !== undefined)
      .map((r) => ({ ...r, text: fmt(r.value) }));
    const total = rows.length > 1 ? fmt(rows.reduce((a, r) => a + r.value, 0)) : null;
    const title = props.categories[j];
    const totalName = props.net ?? "Total";
    return {
      j,
      title,
      rows,
      total,
      totalName,
      text: `${title}: ${rows.map((r) => `${r.label} ${r.text}`).join(", ")}${total ? `, ${totalName.toLowerCase()} ${total}` : ""}`,
    };
  }, [c, cross.index, props.categories, props.series, props.formatY, props.yUnit, props.net]);

  const legend: LegendEntry[] = [
    ...props.series.map((s) => ({ id: s.id, label: s.label, color: s.color, mark: "box" as const })),
    ...(props.net ? [{ id: "net", label: props.net, color: "var(--text)", mark: "dot" as const }] : []),
  ];
  const only = props.series.length === 1 ? props.series[0] : null;
  const refX = c && props.reference ? c.centers[0] + props.reference.at * c.step : null;

  return (
    <div className="w-full">
      <ChartLegend items={legend} />
      <div ref={ref} className="chart-plot" style={{ minHeight: height }}>
        {c && (
          <svg
            width={width}
            height={height}
            role="img"
            aria-label={props.ariaLabel}
            aria-describedby={hintId}
            className="touch-pan-y overflow-visible"
            {...cross.svgProps(M.left, (px) => nearestIndex(c.centers, px))}
          >
            <g transform={`translate(${M.left},${top})`}>
              {props.yLabel && <YTitle left={M.left}>{props.yLabel}</YTitle>}
              {readout && (
                <rect className="hover-band" x={c.centers[readout.j] - c.step / 2} y={0} width={c.step} height={c.ih} fill="var(--text)" opacity={0.06} pointerEvents="none" />
              )}
              <YAxis ticks={c.yTicks} y={c.y} width={c.iw} format={fmtY} />
              {c.bars.map((b) => (
                <path key={b.key} className="bar" d={b.d} fill={b.fill} />
              ))}
              <line x1={0} x2={c.iw} y1={c.y(0)} y2={c.y(0)} stroke="var(--line-strong)" />
              {props.net &&
                c.stacks.map((s, j) => (
                  <circle key={props.categories[j]} className="net" cx={c.centers[j]} cy={c.y(s.net)} r={4.5} fill="var(--text)" stroke="var(--bg)" strokeWidth={2} />
                ))}
              {props.valueLabels &&
                only &&
                c.step >= 44 &&
                only.values.map(
                  (v, j) =>
                    v !== null && (
                      <text key={props.categories[j]} x={c.centers[j]} y={c.y(v) + (v < 0 ? 16 : -7)} textAnchor="middle" {...TICK} fill="var(--text)">
                        {props.valueLabels?.(v)}
                      </text>
                    ),
                )}
              {refX !== null && (
                <g className="reference">
                  <line x1={refX} x2={refX} y1={-4} y2={c.ih} stroke="var(--text)" strokeWidth={1.5} strokeDasharray="4 4" />
                  <text x={refX} y={-10} textAnchor={refX > c.iw * 0.7 ? "end" : refX < c.iw * 0.3 ? "start" : "middle"} {...TICK} fill="var(--text)">
                    {props.reference?.label}
                  </text>
                </g>
              )}
              {props.categories.map(
                (cat, j) =>
                  j % c.labelEvery === 0 && (
                    <text key={cat} x={c.centers[j]} y={c.ih + 20} textAnchor="middle" {...TICK}>
                      {cat}
                    </text>
                  ),
              )}
            </g>
          </svg>
        )}
        <ChartReadout
          hintId={hintId}
          hint="Focus the chart and use the left and right arrow keys to read each bar."
          box={
            c && readout
              ? {
                  x: M.left + c.centers[readout.j],
                  top: top + 4,
                  flip: c.centers[readout.j] > c.iw / 2,
                  offset: c.step / 2 + 4,
                  title: readout.title,
                  rows: readout.rows,
                  footer: readout.total ? (
                    <div className="mt-1 flex justify-between gap-5 border-t border-line pt-1 text-muted">
                      {readout.totalName} <span className="font-medium tabular-nums text-text">{readout.total}</span>
                    </div>
                  ) : null,
                }
              : null
          }
          announce={readout && cross.via === "key" ? readout.text : null}
        />
      </div>
      <ChartFoot source={props.source}>
        {props.exportTitle && (
          <ExportButtons
            title={props.exportTitle}
            csv={() => {
              const unit = props.yUnit?.trim();
              return categoryTable(
                props.categoryLabel ?? "Category",
                props.categories,
                props.series.map((s) => ({ label: unit ? `${s.label} (${unit})` : s.label, values: s.values })),
              );
            }}
            svg={() => ref.current?.querySelector("svg")}
            legend={legend.length > 1 ? legend : []}
          />
        )}
      </ChartFoot>
    </div>
  );
});
