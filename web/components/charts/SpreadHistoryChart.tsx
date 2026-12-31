"use client";
import { memo, useId, useMemo, type ReactNode } from "react";
import { scaleUtc, scaleLinear } from "d3-scale";
import { line, area } from "d3-shape";
import { extent, min, max } from "d3-array";
import { useResizeObserver } from "@/components/charts/useResizeObserver";
import { ExportButtons } from "@/components/ui/ExportButtons";
import { useCrosshair } from "@/components/charts/useCrosshair";
import { ChartReadout } from "@/components/charts/ChartReadout";
import { nearestIndex } from "@/lib/crosshair";
import { dayLabel } from "@/lib/dates";
import { CHANGED, PRIMARY } from "@/lib/chartColors";
import { ChartFoot, ChartLegend, XAxis, YAxis, YTitle, type LegendEntry } from "@/components/charts/parts";
import type { SpreadPoint, NberRecession } from "@/lib/signal";

export interface SpreadHistoryChartProps {
  points: SpreadPoint[];
  recessions: NberRecession[];
  ariaLabel: string;
  width?: number;
  height?: number;
  /** Shows CSV / PNG download buttons; the title heads the image and names the files. */
  exportTitle?: string;
  source?: ReactNode;
}

const M = { top: 28, right: 16, bottom: 28, left: 48 };

const LEGEND: LegendEntry[] = [
  { label: "3m10y", color: PRIMARY },
  { label: "2s10s", color: CHANGED },
  { label: "3m10y below zero (inverted)", color: "var(--neg)", mark: "box", opacity: 0.35 },
  { label: "Recession (NBER)", color: "var(--muted)", mark: "box", opacity: 0.3 },
];

const bps = (v: number | null) => (v === null ? null : v * 100);
const fmtBps = (v: number | null) => (v === null ? "—" : `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(0)} bps`);


interface XY { t: number; v: number; }

/** Insert a point at each linearly interpolated sign change, so a fill clipped at zero meets
 *  the baseline exactly where the line crosses it rather than at the neighbouring sample. */
export function withZeroCrossings(points: XY[]): XY[] {
  const out: XY[] = [];
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    const prev = points[i - 1];
    if (prev && ((prev.v < 0 && p.v > 0) || (prev.v > 0 && p.v < 0))) {
      const f = prev.v / (prev.v - p.v);
      out.push({ t: prev.t + f * (p.t - prev.t), v: 0 });
    }
    out.push(p);
  }
  return out;
}

export const SpreadHistoryChart = memo(function SpreadHistoryChart(props: SpreadHistoryChartProps) {
  const { ref, width: measured } = useResizeObserver<HTMLDivElement>();
  const width = props.width ?? measured;
  const height = props.height ?? 380;
  const hintId = useId();

  const c = useMemo(() => {
    if (width === 0 || props.points.length === 0) return null;
    const iw = Math.max(1, width - M.left - M.right);
    const ih = Math.max(1, height - M.top - M.bottom);

    const ms = (d: string) => new Date(d).getTime();
    const s10 = props.points.filter((p) => p.s10y3m !== null).map((p) => ({ t: ms(p.date), v: p.s10y3m as number * 100 }));
    const s2 = props.points.filter((p) => p.s2s10s !== null).map((p) => ({ t: ms(p.date), v: p.s2s10s as number * 100 }));

    const allT = props.points.map((p) => ms(p.date));
    const allV = [...s10.map((p) => p.v), ...s2.map((p) => p.v), 0];
    const [t0, t1] = extent(allT) as [number, number];
    // UTC, like the dates: a local-time scale ticks at local midnight on 1 January, which is still
    // 31 December in UTC east of Greenwich, so the year labels came out one year early there.
    const x = scaleUtc().domain([t0, t1]).range([0, iw]);
    const y = scaleLinear().domain([min(allV) ?? 0, max(allV) ?? 0]).range([ih, 0]).nice();

    const lineGen = line<XY>().x((p) => x(p.t)).y((p) => y(p.v));

    // Inversion fill: area between the 3m10y line and zero, clipped to negatives (drawn over
    // withZeroCrossings(s10) so the clip lands on the exact crossing).
    const zeroY = y(0);
    const invArea = area<XY>()
      .x((p) => x(p.t))
      .y0(() => zeroY)
      .y1((p) => (p.v < 0 ? y(p.v) : zeroY));

    const recBands = props.recessions
      .map((r) => {
        const rx0 = x(ms(r.start));
        const rx1 = x(ms(r.end));
        return { key: r.start, x: Math.min(rx0, rx1), w: Math.max(1, Math.abs(rx1 - rx0)) };
      })
      .filter((b) => b.x + b.w >= 0 && b.x <= iw);

    // Path strings are built once here, not in render: ~9,000 points per line, and the crosshair
    // re-renders on every pointer move.
    return {
      iw, ih, x, y, zeroY, recBands,
      invPath: invArea(withZeroCrossings(s10)) ?? "",
      s2Path: lineGen(s2) ?? "",
      s10Path: lineGen(s10) ?? "",
      xTicks: x.ticks(Math.max(3, Math.min(8, Math.floor(iw / 64)))).map(Number), yTicks: y.ticks(6), fmtY: y.tickFormat(6), ts: allT,
    };
  }, [props.points, props.recessions, width, height]);

  const cross = useCrosshair(c?.ts);
  const readout = useMemo(() => {
    if (!c || cross.index === null) return null;
    const p = props.points[cross.index];
    const s10 = bps(p.s10y3m);
    const s2 = bps(p.s2s10s);
    const inRecession = props.recessions.some((r) => r.start <= p.date && p.date <= r.end);
    return {
      t: c.ts[cross.index],
      title: dayLabel(p.date),
      s10,
      s2,
      inRecession,
      text: `${dayLabel(p.date)}: 3m10y ${fmtBps(s10)}, 2s10s ${fmtBps(s2)}${inRecession ? ", NBER recession" : ""}`,
    };
  }, [c, cross.index, props.points, props.recessions]);

  return (
    <div className="w-full">
      <ChartLegend items={LEGEND} />
      {/* The plot box reserves its height before the width is measured, so the legend below
          doesn't jump down when the SVG appears (layout shift). */}
      <div ref={ref} className="chart-plot" style={{ minHeight: height }}>
        {c && (
          <svg
            width={width}
            height={height}
            role="img"
            aria-label={props.ariaLabel}
            aria-describedby={hintId}
            className="touch-pan-y overflow-visible"
            {...cross.svgProps(M.left, (px) => nearestIndex(c.ts, c.x.invert(px).getTime()))}
          >
            <g transform={`translate(${M.left},${M.top})`}>
              {/* recession bands (behind everything) */}
              {c.recBands.map((b) => (
                <rect key={b.key} className="recession" x={b.x} y={0} width={b.w} height={c.ih} fill="var(--muted)" opacity={0.16} />
              ))}
              <YTitle left={M.left}>Basis points</YTitle>
              <YAxis ticks={c.yTicks} y={c.y} width={c.iw} format={c.fmtY} />
              <XAxis ticks={c.xTicks} x={c.x} top={c.ih} format={(t) => String(new Date(t).getUTCFullYear())} />
              {/* inversion fill (red, below zero) */}
              <path className="inversion-fill" d={c.invPath} fill="var(--neg)" opacity={0.35} />
              {/* zero baseline */}
              <line x1={0} x2={c.iw} y1={c.zeroY} y2={c.zeroY} stroke="var(--line-strong)" />
              {/* series */}
              <path className="series-2s10s" d={c.s2Path} fill="none" stroke={CHANGED} strokeWidth={1.25} />
              <path className="series-10y3m" d={c.s10Path} fill="none" stroke={PRIMARY} strokeWidth={1.75} />
              {readout && (
                <g className="crosshair" pointerEvents="none">
                  <line x1={c.x(readout.t)} x2={c.x(readout.t)} y1={0} y2={c.ih} stroke="var(--line-strong)" />
                  {readout.s2 !== null && (
                    <circle cx={c.x(readout.t)} cy={c.y(readout.s2)} r={4.5} fill={CHANGED} stroke="var(--bg)" strokeWidth={2} />
                  )}
                  {readout.s10 !== null && (
                    <circle cx={c.x(readout.t)} cy={c.y(readout.s10)} r={4.5} fill={PRIMARY} stroke="var(--bg)" strokeWidth={2} />
                  )}
                </g>
              )}
            </g>
          </svg>
        )}
        <ChartReadout
          hintId={hintId}
          hint="Focus the chart and use the left and right arrow keys to read values; Page Up and Page Down jump further."
          box={
            c && readout
              ? {
                  x: M.left + c.x(readout.t),
                  top: M.top + 4,
                  flip: c.x(readout.t) > c.iw / 2,
                  title: readout.title,
                  rows: [
                    { id: "s10", label: "3m10y", color: PRIMARY, text: fmtBps(readout.s10) },
                    { id: "s2", label: "2s10s", color: CHANGED, text: fmtBps(readout.s2) },
                  ],
                  footer: readout.inRecession ? <div className="mt-1 text-muted">In recession</div> : null,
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
            csv={() => ({
              columns: ["Date", "3m10y (bps)", "2s10s (bps)"],
              rows: props.points.map((p) => [p.date, bps(p.s10y3m), bps(p.s2s10s)]),
            })}
            svg={() => ref.current?.querySelector("svg")}
            legend={LEGEND}
          />
        )}
      </ChartFoot>
    </div>
  );
});
