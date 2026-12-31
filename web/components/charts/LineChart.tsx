"use client";
import { memo, useId, useMemo, type ReactNode } from "react";
import { scaleLinear, scaleSqrt, scaleUtc } from "d3-scale";
import { line } from "d3-shape";
import { extent } from "d3-array";
import { useResizeObserver } from "@/components/charts/useResizeObserver";
import { ExportButtons } from "@/components/ui/ExportButtons";
import { axisUnit, seriesTable } from "@/lib/exportCsv";
import { nearestIndex, readoutDecimals, valueAt } from "@/lib/crosshair";
import { useCrosshair } from "@/components/charts/useCrosshair";
import { ChartReadout } from "@/components/charts/ChartReadout";
import { ChartFoot, ChartLegend, TICK, XAxis, YAxis, YTitle } from "@/components/charts/parts";
import { dayLabel, MONTHS } from "@/lib/dates";

export interface Series {
  id: string;
  label: string;
  color: string;
  points: [number, number][];
  /** Dashed lines are for estimates and references, not measured data. */
  dash?: boolean;
  /** Mark each point (for a curve quoted at a dozen maturities, where the line is interpolation). */
  dots?: boolean;
}

export interface LineChartProps {
  series: Series[];
  ariaLabel: string;
  width?: number;
  height?: number;
  xLabel?: string;
  yLabel?: string;
  /** "tenor" is a maturity axis in years, spaced by √years so the 1M–2Y front end isn't crushed
   *  against the edge, and labelled 3M, 1Y, 2Y… */
  xType?: "linear" | "time" | "tenor";
  yUnit?: string;
  zeroBaseline?: boolean;
  /** One highlighted point, e.g. today's yield on a price curve. */
  marker?: { x: number; y: number; label: string };
  /** Shows CSV / PNG download buttons; the title heads the image and names the files. */
  exportTitle?: string;
  /** Formats values in the hover / keyboard readout; defaults to a precision that suits the data. */
  formatValue?: (v: number) => string;
  /** Formats x values on a linear axis, in ticks and the readout. */
  formatX?: (v: number) => string;
  /** Formats y tick labels. */
  formatY?: (v: number) => string;
  source?: ReactNode;
}

const M = { top: 12, right: 16, bottom: 28, left: 48 };

/** Maturities labelled on a tenor axis, and the subset that fits a phone. */
const TENOR_TICKS = [0.25, 1, 2, 3, 5, 7, 10, 20, 30];
const TENOR_TICKS_NARROW = [0.25, 2, 5, 10, 20, 30];

/**
 * Labels for UTC time-axis ticks. Day ticks read "Oct 14". Month ticks read "May ’26", "Jun",
 * "Jul"…, with the year on the first tick and again at each January, so "Aug 26" can't be
 * mistaken for a date. Ticks that all fall on New Year read as plain years.
 */
export function timeTickLabels(ticks: number[]): string[] {
  const ds = ticks.map((t) => new Date(t));
  if (ds.some((d) => d.getUTCDate() !== 1)) return ds.map((d) => `${MONTHS[d.getUTCMonth()]} ${d.getUTCDate()}`);
  if (ds.length > 1 && ds.every((d) => d.getUTCMonth() === 0)) return ds.map((d) => String(d.getUTCFullYear()));
  return ds.map((d, i) =>
    i === 0 || d.getUTCMonth() === 0
      ? `${MONTHS[d.getUTCMonth()]} ’${String(d.getUTCFullYear()).slice(2)}`
      : MONTHS[d.getUTCMonth()],
  );
}

/** A maturity in years as a tenor: 0.0833 → "1M", 0.5 → "6M", 7.5 → "7.5Y". */
export function maturityLabel(years: number): string {
  return years < 1 ? `${Math.round(years * 12)}M` : `${+years.toFixed(2)}Y`;
}

/** Every nth tick, for when the scale returns more dates than fit: weekly ticks across a quarter
 *  come back as thirteen labels where eight fit. */
export function fitTicks(ticks: number[], max: number): number[] {
  const every = Math.ceil(ticks.length / Math.max(1, max));
  return every > 1 ? ticks.filter((_, i) => i % every === 0) : ticks;
}

export const LineChart = memo(function LineChart(props: LineChartProps) {
  const { ref, width: measured } = useResizeObserver<HTMLDivElement>();
  const width = props.width ?? measured;
  const height = props.height ?? 300;
  const hintId = useId();
  const { formatX, formatY, formatValue } = props;
  const top = props.yLabel ? M.top + 16 : M.top;
  const bottom = props.xLabel && props.xType !== "time" && props.xType !== "tenor" ? M.bottom + 20 : M.bottom;

  const content = useMemo(() => {
    if (width === 0) return null;
    const iw = Math.max(1, width - M.left - M.right);
    const ih = Math.max(1, height - top - bottom);

    const allX = props.series.flatMap((s) => s.points.map((p) => p[0]));
    const allY = props.series.flatMap((s) => s.points.map((p) => p[1]));
    if (props.zeroBaseline) allY.push(0);
    const [x0, x1] = extent(allX) as [number, number];
    const [y0, y1] = extent(allY) as [number, number];

    // Time x values are epoch-ms at UTC midnight (from "YYYY-MM-DD"), so a UTC time scale puts
    // ticks on real calendar boundaries; a linear scale would tick at arbitrary milliseconds.
    const isTime = props.xType === "time";
    const isTenor = props.xType === "tenor";
    const xDomain = [x0 ?? 0, x1 ?? 1];
    const xTime = scaleUtc().domain(xDomain).range([0, iw]);
    const xNum = isTenor
      ? scaleSqrt().domain([0, Math.max(xDomain[1], 1e-9)]).range([0, iw])
      : scaleLinear().domain(xDomain).range([0, iw]);
    const x = (v: number) => (isTime ? xTime(v) : xNum(v));
    const y = scaleLinear().domain([y0 ?? 0, y1 ?? 1]).range([ih, 0]).nice();

    const gen = line<[number, number]>()
      .x((p) => x(p[0]))
      .y((p) => y(p[1]));

    // Date labels need ~55px each ("May ’26" is the widest), so a phone-width chart gets fewer time ticks.
    const xTicks = isTime
      ? fitTicks(
          xTime.ticks(Math.max(2, Math.min(8, Math.floor(iw / 72)))).map((d) => d.getTime()),
          Math.max(2, Math.floor(iw / 58)),
        )
      : isTenor
        ? (iw < 420 ? TENOR_TICKS_NARROW : TENOR_TICKS).filter((t) => t <= xDomain[1] + 1e-9)
        : xNum.ticks(Math.max(3, Math.min(8, Math.floor(iw / 64))));
    const yTicks = y.ticks(5);
    const timeLabels = isTime ? new Map(timeTickLabels(xTicks).map((l, i) => [xTicks[i], l])) : null;
    const plainY = y.tickFormat(5);

    // Crosshair: every distinct x across the series, and each series sorted for lookup.
    const xs = [...new Set(allX)].sort((a, b) => a - b);
    const sorted = props.series.map((s) => [...s.points].sort((a, b) => a[0] - b[0]));
    const invertX = (px: number) => (isTime ? xTime.invert(px).getTime() : xNum.invert(px));

    // Path strings live here, not in render: the crosshair re-renders on every pointer move.
    const paths = props.series.map((s) => gen(s.points) ?? "");

    return {
      iw, ih, x, y, paths, xTicks, yTicks, xs, sorted, invertX, isTenor, isTime,
      fmtX: (v: number) => timeLabels?.get(v) ?? (isTenor ? maturityLabel(v) : formatX ? formatX(v) : String(v)),
      fmtY: formatY ?? ((v: number) => `${plainY(v)}${props.yUnit ?? ""}`),
      ySpan: (y1 ?? 0) - (y0 ?? 0),
    };
  }, [props.series, props.zeroBaseline, props.xType, props.yUnit, formatX, formatY, width, height, top, bottom]);

  const cross = useCrosshair(content?.xs);
  const readout = useMemo(() => {
    if (!content || cross.index === null) return null;
    const xv = content.xs[cross.index];
    const yUnit = axisUnit(props.yLabel);
    const suffix = props.yUnit || (yUnit && /^(bps?|%)$/.test(yUnit) ? (yUnit === "%" ? "%" : ` ${yUnit}`) : "");
    const decimals = /^bps?$/.test(suffix.trim()) ? 0 : readoutDecimals(content.ySpan);
    const fmt = formatValue ?? ((v: number) => `${v.toFixed(decimals)}${suffix}`);
    return {
      xv,
      title: content.isTime
        ? dayLabel(xv)
        : content.isTenor || axisUnit(props.xLabel) === "years"
          ? maturityLabel(xv)
          : formatX
            ? formatX(xv)
            : `${props.xLabel ?? "x"} ${+xv.toFixed(4)}`,
      rows: props.series
        .map((s, i) => ({ id: s.id, label: s.label, color: s.color, value: valueAt(content.sorted[i], xv) }))
        .filter((r): r is typeof r & { value: number } => r.value !== null)
        .map((r) => ({ ...r, text: fmt(r.value) })),
    };
  }, [content, cross.index, props.series, props.xLabel, props.yLabel, props.yUnit, formatValue, formatX]);

  const legend = props.series.map((s) => ({ id: s.id, label: s.label, color: s.color, mark: s.dash ? ("dash" as const) : ("line" as const) }));
  const marker = props.marker;

  return (
    <div className="w-full">
      <ChartLegend items={legend} />
      {/* The plot box reserves its height before the width is measured, so nothing below it jumps
          when the SVG appears (layout shift). */}
      <div ref={ref} className="chart-plot" style={{ minHeight: height }}>
        {content && (
          <svg
            width={width}
            height={height}
            role="img"
            aria-label={props.ariaLabel}
            aria-describedby={hintId}
            className="touch-pan-y overflow-visible"
            {...cross.svgProps(M.left, (px) => nearestIndex(content.xs, content.invertX(px)))}
          >
            <g transform={`translate(${M.left},${top})`}>
              {props.yLabel && <YTitle left={M.left}>{props.yLabel}</YTitle>}
              <YAxis ticks={content.yTicks} y={content.y} width={content.iw} format={content.fmtY} />
              <XAxis ticks={content.xTicks} x={content.x} top={content.ih} format={content.fmtX} />
              {bottom > M.bottom && (
                <text x={content.iw / 2} y={content.ih + 41} textAnchor="middle" {...TICK}>
                  {props.xLabel}
                </text>
              )}
              {props.zeroBaseline && <line x1={0} x2={content.iw} y1={content.y(0)} y2={content.y(0)} stroke="var(--line-strong)" />}
              {/* Later series are comparisons, so the main one is drawn last, on top. */}
              {props.series
                .map((s, i) => (
                  <g key={s.id}>
                    <path className="series-line" d={content.paths[i]} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" strokeDasharray={s.dash ? "6 4" : undefined} />
                    {s.dots && s.points.map(([px, py]) => <circle key={px} cx={content.x(px)} cy={content.y(py)} r={3} fill={s.color} />)}
                  </g>
                ))
                .reverse()}
              {marker && (
                <g className="marker">
                  <circle cx={content.x(marker.x)} cy={content.y(marker.y)} r={5} fill="var(--text)" stroke="var(--bg)" strokeWidth={2} />
                  <text x={content.x(marker.x) + 10} y={content.y(marker.y) - 10} fontSize={13} fontWeight={600} fill="var(--text)" className="tabular-nums">
                    {marker.label}
                  </text>
                </g>
              )}
              {readout && (
                <g className="crosshair" pointerEvents="none">
                  <line x1={content.x(readout.xv)} x2={content.x(readout.xv)} y1={0} y2={content.ih} stroke="var(--line-strong)" />
                  {readout.rows.map((r) => (
                    <circle key={r.id} cx={content.x(readout.xv)} cy={content.y(r.value)} r={4.5} fill={r.color} stroke="var(--bg)" strokeWidth={2} />
                  ))}
                </g>
              )}
            </g>
          </svg>
        )}
        <ChartReadout
          hintId={hintId}
          box={
            content && readout
              ? {
                  x: M.left + content.x(readout.xv),
                  top: top + 4,
                  flip: content.x(readout.xv) > content.iw / 2,
                  title: readout.title,
                  rows: readout.rows,
                }
              : null
          }
          announce={
            readout && cross.via === "key"
              ? `${readout.title}: ${readout.rows.map((r) => `${r.label} ${r.text}`).join(", ")}`
              : null
          }
        />
      </div>
      <ChartFoot source={props.source}>
        {props.exportTitle && (
          <ExportButtons
            title={props.exportTitle}
            csv={() =>
              seriesTable(props.series, {
                xLabel: props.xLabel ?? (content?.isTime ? "Date" : content?.isTenor ? "Maturity (years)" : "x"),
                xType: content?.isTime ? "time" : "linear",
                unit: axisUnit(props.yLabel) ?? props.yUnit?.trim(),
              })
            }
            svg={() => ref.current?.querySelector("svg")}
            legend={legend.length > 1 ? legend : []}
          />
        )}
      </ChartFoot>
    </div>
  );
});
