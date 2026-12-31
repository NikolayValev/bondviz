"use client";
import { memo, useId, useMemo, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from "react";
import { useResizeObserver } from "@/components/charts/useResizeObserver";
import { heatColor } from "@/lib/chartColors";
import { ExportButtons } from "@/components/ui/ExportButtons";
import { categoryTable } from "@/lib/exportCsv";
import { ChartReadout } from "@/components/charts/ChartReadout";
import { ChartFoot, TICK } from "@/components/charts/parts";
import { dayLabel, monthYear } from "@/lib/dates";

export interface HeatmapProps {
  dates: string[]; // columns, old → new
  tenors: string[]; // rows, short → long (drawn bottom to top)
  values: (number | null)[][]; // [dateIndex][tenorIndex]
  ariaLabel: string;
  width?: number;
  height?: number;
  unit?: string; // appended to values
  /** Shows CSV / PNG download buttons; the title heads the image and names the files. */
  exportTitle?: string;
  source?: ReactNode;
}

const M = { top: 30, right: 8, bottom: 28, left: 40 };
const LEGEND_W = 140;
const MIN_LABEL_GAP = 84; // px between date labels

/** Column indices to label: first, last, and evenly spaced columns between that fit the width. */
export function dateTickIndices(columns: number, innerWidth: number): number[] {
  if (columns <= 0) return [];
  if (columns === 1) return [0];
  const slots = Math.max(2, Math.min(8, Math.floor(innerWidth / MIN_LABEL_GAP)));
  const out = new Set<number>();
  for (let k = 0; k < slots; k++) out.add(Math.round((k * (columns - 1)) / (slots - 1)));
  return [...out].sort((a, b) => a - b);
}

/** Values as color over time (left to right) and maturity (short at the bottom, long at the top). */
export const Heatmap = memo(function Heatmap(props: HeatmapProps) {
  const { ref, width: measured } = useResizeObserver<HTMLDivElement>();
  const width = props.width ?? measured;
  const height = props.height ?? 340;
  const gradientId = useId();
  const hintId = useId();
  const cols = props.dates.length;
  const rows = props.tenors.length;

  const c = useMemo(() => {
    if (width === 0 || cols === 0 || rows === 0) return null;
    const iw = Math.max(1, width - M.left - M.right);
    const ih = Math.max(1, height - M.top - M.bottom);
    const finite = props.values.flat().filter((v): v is number => v !== null && Number.isFinite(v));
    const min = Math.min(...finite);
    const max = Math.max(...finite);
    return { iw, ih, cellW: iw / cols, cellH: ih / rows, min, max, span: max > min ? max - min : 1, dateTicks: dateTickIndices(cols, iw), hasValues: finite.length > 0 };
  }, [cols, rows, props.values, width, height]);

  // The cells are built once per layout: the readout re-renders on every pointer move, and two
  // years of weekly curves is over a thousand rects.
  const cells = useMemo(
    () =>
      c &&
      props.values.map((col, di) =>
        col.map((v, ti) => (
          <rect
            key={`${di}-${ti}`}
            className="heatmap-cell"
            x={di * c.cellW}
            y={(rows - 1 - ti) * c.cellH}
            width={c.cellW + 0.5}
            height={c.cellH + 0.5}
            fill={v === null || !Number.isFinite(v) ? "var(--grid)" : heatColor((v - c.min) / c.span)}
          />
        )),
      ),
    [c, rows, props.values],
  );

  // Two-dimensional readout: ←/→ change the date, ↑/↓ the maturity (PageUp/PageDown jump a tenth
  // of the dates, Home/End go to the first/last date), Escape hides; the pointer reads the cell
  // under it. It clears when the data changes.
  const [cell, setCell] = useState<{ d: number; t: number; via: "pointer" | "key"; data: unknown } | null>(null);
  const active = cell && cell.data === props.values && cell.d < cols && cell.t < rows ? cell : null;
  const show = (d: number, t: number, via: "pointer" | "key") => setCell({ d, t, via, data: props.values });

  const onKeyDown = (e: KeyboardEvent) => {
    if (rows === 0 || cols === 0) return;
    const d = active?.d ?? cols - 1;
    const t = active?.t ?? 0;
    const step = Math.max(1, Math.round(cols / 10));
    const clampD = (v: number) => Math.min(cols - 1, Math.max(0, v));
    const moves: Record<string, [number, number]> = {
      ArrowLeft: [clampD(d - 1), t],
      ArrowRight: [clampD(d + 1), t],
      ArrowUp: [d, Math.min(rows - 1, t + 1)],
      ArrowDown: [d, Math.max(0, t - 1)],
      PageUp: [clampD(d - step), t],
      PageDown: [clampD(d + step), t],
      Home: [0, t],
      End: [cols - 1, t],
    };
    if (e.key === "Escape" && active) {
      e.preventDefault();
      setCell(null);
    } else if (moves[e.key]) {
      e.preventDefault();
      // The first key press lands on the latest date's shortest maturity.
      const [nd, nt] = active ? moves[e.key] : [d, t];
      show(nd, nt, "key");
    }
  };

  const onPointerMove = (e: PointerEvent<SVGSVGElement>) => {
    if (!c) return;
    const box = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - box.left - M.left;
    const py = e.clientY - box.top - M.top;
    if (px < 0 || py < 0 || px >= c.iw || py >= c.ih) {
      if (active?.via === "pointer") setCell(null);
      return;
    }
    show(Math.floor(px / c.cellW), rows - 1 - Math.floor(py / c.cellH), "pointer");
  };

  const unit = props.unit ?? "";
  const readout = useMemo(() => {
    if (!c || !active) return null;
    const v = props.values[active.d]?.[active.t] ?? null;
    const text = v === null || !Number.isFinite(v) ? "no data" : `${v.toFixed(2)}${unit}`;
    const title = dayLabel(props.dates[active.d]);
    return { title, tenor: props.tenors[active.t], text, announce: `${title}, ${props.tenors[active.t]}: ${text}` };
  }, [c, active, props.values, props.dates, props.tenors, unit]);

  return (
    <div className="w-full">
      <div ref={ref} className="chart-plot" style={{ minHeight: height }}>
        {c && (
          <svg
            width={width}
            height={height}
            role="img"
            aria-label={props.ariaLabel}
            aria-describedby={hintId}
            tabIndex={0}
            className="touch-pan-y overflow-visible"
            onPointerMove={onPointerMove}
            onPointerLeave={() => active?.via === "pointer" && setCell(null)}
            onKeyDown={onKeyDown}
            onBlur={() => active?.via === "key" && setCell(null)}
          >
            {c.hasValues && (
              <g className="heatmap-legend" transform={`translate(${M.left},0)`}>
                <defs>
                  <linearGradient id={gradientId} x1="0" x2="1" y1="0" y2="0">
                    {[0, 0.25, 0.5, 0.75, 1].map((t) => (
                      <stop key={t} offset={t} stopColor={heatColor(t)} />
                    ))}
                  </linearGradient>
                </defs>
                <text y={11} {...TICK}>{`${c.min.toFixed(2)}${unit}`}</text>
                <rect x={46} y={2} width={LEGEND_W} height={10} rx={2} fill={`url(#${gradientId})`} />
                <text x={46 + LEGEND_W + 8} y={11} {...TICK}>{`${c.max.toFixed(2)}${unit}`}</text>
              </g>
            )}
            <g transform={`translate(${M.left},${M.top})`}>
              {cells}
              {active && (
                <rect
                  className="heatmap-focus"
                  x={active.d * c.cellW - 1}
                  y={(rows - 1 - active.t) * c.cellH}
                  width={Math.max(4, c.cellW + 2)}
                  height={c.cellH}
                  fill="none"
                  stroke="var(--text)"
                  strokeWidth={2}
                  pointerEvents="none"
                />
              )}
              {props.tenors.map((label, ti) => (
                <text key={label} x={-8} y={(rows - 1 - ti + 0.5) * c.cellH} dy="0.32em" textAnchor="end" {...TICK}>
                  {label}
                </text>
              ))}
              {c.dateTicks.map((di) => (
                <text
                  key={di}
                  x={(di + 0.5) * c.cellW}
                  y={c.ih + 20}
                  textAnchor={di === 0 ? "start" : di === cols - 1 ? "end" : "middle"}
                  {...TICK}
                  className="tabular-nums heatmap-date"
                >
                  {monthYear(props.dates[di])}
                </text>
              ))}
            </g>
          </svg>
        )}
        <ChartReadout
          hintId={hintId}
          hint="Focus the chart: left and right arrow keys change the date, up and down the maturity."
          box={
            c && active && readout
              ? {
                  x: M.left + (active.d + 0.5) * c.cellW,
                  top: M.top + Math.min((rows - 1 - active.t) * c.cellH, Math.max(0, c.ih - 60)),
                  flip: (active.d + 0.5) * c.cellW > c.iw / 2,
                  title: readout.title,
                  rows: [{ id: "v", label: readout.tenor, text: readout.text }],
                }
              : null
          }
          announce={readout && active?.via === "key" ? readout.announce : null}
        />
      </div>
      <ChartFoot source={props.source}>
        {props.exportTitle && (
          <ExportButtons
            title={props.exportTitle}
            csv={() =>
              categoryTable(
                "Date",
                props.dates,
                props.tenors.map((t, ti) => ({ label: unit ? `${t} (${unit})` : t, values: props.values.map((col) => col[ti] ?? null) })),
              )
            }
            svg={() => ref.current?.querySelector("svg")}
          />
        )}
      </ChartFoot>
    </div>
  );
});
