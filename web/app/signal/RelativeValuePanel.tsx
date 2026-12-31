"use client";
import { useMemo } from "react";
import { Figure } from "@/components/ui/Figure";
import { Segmented } from "@/components/ui/Segmented";
import { signedBps } from "@/lib/format";
import { spreadRelativeValue, type RelativeValue } from "@/lib/relativeValue";
import type { SpreadPoint } from "@/lib/signal";

export const RV_WINDOWS = [
  { label: "5 years", value: "5Y", years: 5, over: "over the last 5 years" },
  { label: "10 years", value: "10Y", years: 10, over: "over the last 10 years" },
  { label: "Since 1990", value: "all", years: null, over: "since 1990" },
] as const;
export type RvWindow = (typeof RV_WINDOWS)[number]["value"];

const bp = (pp: number) => signedBps(pp * 100);
const sigma = (z: number) => `${z >= 0 ? "+" : "−"}${Math.abs(z).toFixed(1)}`;

function verdict(rv: RelativeValue): string {
  if (rv.z >= 1) return "steeper than usual";
  if (rv.z <= -1) return "flatter than usual";
  return "within its usual range";
}

/** Where a value falls between the lowest and the highest, as a CSS percentage. */
const share = (rv: RelativeValue, v: number) => `${((v - rv.min) / (rv.max - rv.min || 1)) * 100}%`;

/** Min–max track with the window average (tick) and today (dot). Values are also given as text. */
function RangeBar({ rv }: { rv: RelativeValue }) {
  const pos = (v: number) => share(rv, v);
  return (
    <div aria-hidden="true" className="relative mt-4 h-2 rounded-sm bg-panel">
      {rv.min < 0 && rv.max > 0 && <div className="absolute inset-y-0 left-0 rounded-l-sm bg-neg opacity-35" style={{ width: pos(0) }} />}
      <div className="absolute -top-1 h-4 w-0.5 -translate-x-1/2 bg-muted" style={{ left: pos(rv.mean) }} />
      <div className="absolute top-1/2 size-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-bg bg-accent" style={{ left: pos(rv.current) }} />
    </div>
  );
}

function Row({ name, about, rv, over }: { name: string; about: string; rv: RelativeValue | null; over: string }) {
  if (!rv) return <p className="text-sm text-muted">{name}: not enough data.</p>;
  return (
    <div>
      <h3 className="text-base">
        {name} <span className="font-normal text-muted">{about}</span>
      </h3>
      <p className="mt-1">
        {bp(rv.current)} today, {verdict(rv)}.
      </p>
      <RangeBar rv={rv} />
      {/* The average is written under its own mark, held clear of the two ends. */}
      <div className="relative mt-2 flex justify-between text-sm tabular-nums text-muted">
        <span>{bp(rv.min)}</span>
        <span className="absolute -translate-x-1/2" style={{ left: `clamp(9.5rem, ${share(rv, rv.mean)}, calc(100% - 9.5rem))` }}>
          average {bp(rv.mean)}
        </span>
        <span>{bp(rv.max)}</span>
      </div>
      <p className="mt-2 text-sm text-muted">
        Higher than on {Math.round(rv.percentile)}% of days {over}; {sigma(rv.z)} standard deviations from the average.
      </p>
    </div>
  );
}

/** Today's 3m10y and 2s10s against their own history: z-score, percentile and range. */
export function RelativeValuePanel({ points, span, onSpan }: { points: SpreadPoint[]; span: RvWindow; onSpan: (w: RvWindow) => void }) {
  const window = RV_WINDOWS.find((w) => w.value === span) ?? RV_WINDOWS[1];
  const rv = useMemo(
    () => ({ s10y3m: spreadRelativeValue(points, "s10y3m", window.years), s2s10s: spreadRelativeValue(points, "s2s10s", window.years) }),
    [points, window.years],
  );

  return (
    <Figure
      title={rv.s10y3m ? `Today’s slope is ${verdict(rv.s10y3m)}` : "Today against history"}
      subtitle="Where today sits between the lowest and highest values of the period. The upright mark is the average; red is below zero, when the curve is inverted."
      controls={<Segmented label="Compared with the past" options={RV_WINDOWS.map((w) => ({ label: w.label, value: w.value }))} value={span} onChange={onSpan} />}
    >
      <div className="grid grid-cols-1 gap-x-12 gap-y-8 md:grid-cols-2">
        <Row name="3m10y" about="10-year minus 3-month" rv={rv.s10y3m} over={window.over} />
        <Row name="2s10s" about="10-year minus 2-year" rv={rv.s2s10s} over={window.over} />
      </div>
    </Figure>
  );
}
