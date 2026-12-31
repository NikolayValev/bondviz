"use client";
import { useMemo } from "react";
import { Figure } from "@/components/ui/Figure";
import { LoadError } from "@/components/ui/LoadError";
import { PageHeader } from "@/components/ui/PageHeader";
import { CopyLinkButton } from "@/components/ui/CopyLinkButton";
import { Segmented } from "@/components/ui/Segmented";
import { RangeField } from "@/components/ui/fields";
import { Skeleton } from "@/components/ui/Skeleton";
import { LazyMount } from "@/components/LazyMount";
import { CategoryBarChart } from "@/components/charts/CategoryBarChart";
import { Heatmap } from "@/components/charts/Heatmap";
import { LineChart, Series } from "@/components/charts/LineChart";
import { useTreasuryRows } from "@/components/useTreasuryRows";
import { useUrlState } from "@/components/useUrlState";
import { CHANGED, PRIMARY, REFERENCE, SERIES } from "@/lib/chartColors";
import { bootstrapZeros, type ParInterpolation } from "@/lib/curve";
import { curveMove, largestChange } from "@/lib/curveMoves";
import { SHOCK_SIZES, SHOCKS, type ShockKind } from "@/lib/curveShocks";
import { dayLabel, shiftMonths } from "@/lib/dates";
import { rowToCurve, spreadSeries, toBps } from "@/lib/finance";
import { signedBps } from "@/lib/format";
import { nearestRow } from "@/lib/snapshot";
import { TREASURY_SOURCE } from "@/lib/sources";
import { TWO_YEARS } from "@/lib/treasuryRows";
import type { CurvePoint, YieldRow } from "@/lib/types";
import { oneOf, type Codec, type Schema } from "@/lib/urlState";
import { ShockScenario } from "./ShockScenario";

const PRESETS = [
  { label: "1 month", value: "1M", months: 1 },
  { label: "3 months", value: "3M", months: 3 },
  { label: "6 months", value: "6M", months: 6 },
  { label: "1 year", value: "1Y", months: 12 },
  { label: "2 years", value: "2Y", months: 24 },
];

/** The comparison: a preset like "1Y", or a date picked on the slider. */
const versus: Codec<string> = {
  encode: (v) => v,
  decode: (raw) => (PRESETS.some((p) => p.value === raw) || (/^\d{4}-\d{2}-\d{2}$/.test(raw) && !Number.isNaN(Date.parse(raw))) ? raw : undefined),
};

// Everything a visitor can change lives in the URL: /yield-curve?vs=2026-03-16&shock=twist&bp=100
const URL_DEFAULTS = { vs: "1Y", shock: "bear-steepener" as ShockKind, bp: 50 as number, interp: "pchip" as ParInterpolation };
const URL_SCHEMA: Schema<typeof URL_DEFAULTS> = {
  vs: versus,
  shock: oneOf(SHOCKS.map((s) => s.kind)),
  bp: oneOf<number>(SHOCK_SIZES),
  interp: oneOf<ParInterpolation>(["pchip", "linear"]),
};

const INTERPOLATIONS = [
  { label: "Smooth", value: "pchip" as const },
  { label: "Straight lines", value: "linear" as const },
];

const points = (curve: CurvePoint[]) => curve.map((p) => [p.years, p.yield] as [number, number]);

/** One curve a week, ending with the latest, so two years fit across a screen. */
const weekly = (rows: YieldRow[]) => rows.filter((_, i) => (rows.length - 1 - i) % 5 === 0);

export function YieldCurveClient() {
  const { rows, error, retry } = useTreasuryRows(TWO_YEARS);
  const [url, setUrl, shareUrl] = useUrlState(URL_SCHEMA, URL_DEFAULTS);

  return (
    <div className="space-y-14">
      {/* The header renders in every state, so it's in the prerendered HTML and stays on error. */}
      <PageHeader title="Yield curve" method="curve" actions={<CopyLinkButton getUrl={shareUrl} />}>
        What the U.S. government pays to borrow, from one month to 30 years. Compare today’s curve with an earlier one, then test what a move would do to
        Treasury prices.
      </PageHeader>
      {error ? (
        <LoadError what="Treasury yields" onRetry={retry} />
      ) : rows ? (
        <Loaded rows={rows} url={url} setUrl={setUrl} />
      ) : (
        <div role="status" aria-label="Loading Treasury yields" className="space-y-14">
          <Skeleton className="h-[34rem]" />
          <Skeleton className="h-[30rem]" />
        </div>
      )}
    </div>
  );
}

function Loaded({ rows, url, setUrl }: { rows: YieldRow[]; url: typeof URL_DEFAULTS; setUrl: (patch: Partial<typeof URL_DEFAULTS>) => void }) {
  const latest = rows[rows.length - 1];
  const curve = useMemo(() => rowToCurve(latest), [latest]);

  const preset = PRESETS.find((p) => p.value === url.vs);
  const then = nearestRow(rows, preset ? shiftMonths(latest.date, -preset.months) : url.vs) ?? rows[0];
  const thenIndex = rows.indexOf(then);

  const compare = useMemo(() => {
    const before = rowToCurve(then);
    const move = curveMove(curve, before);
    const series: Series[] = [
      { id: "now", label: dayLabel(latest.date), color: PRIMARY, points: points(curve), dots: true },
      { id: "then", label: dayLabel(then.date), color: REFERENCE, points: points(before), dots: true },
    ];
    return { move, most: largestChange(move.changes), series };
  }, [curve, latest, then]);

  const history = useMemo(() => {
    const { twos10s, threeM10Y } = spreadSeries(rows);
    const toPoints = (s: [number, number][]) => s.map(([t, v]) => [t, toBps(v)] as [number, number]);
    const spreads: Series[] = [
      { id: "3m10y", label: "3m10y", color: PRIMARY, points: toPoints(threeM10Y) },
      { id: "2s10s", label: "2s10s", color: CHANGED, points: toPoints(twos10s) },
    ];
    const weeks = weekly(rows);
    const tenors = curve.map((p) => p.label);
    const values = weeks.map((r) => {
      const at = new Map(rowToCurve(r).map((p) => [p.label, p.yield]));
      return tenors.map((t) => at.get(t) ?? null);
    });
    return { spreads, heat: { dates: weeks.map((r) => r.date), tenors, values }, slope: threeM10Y.at(-1)?.[1] ?? null };
  }, [rows, curve]);

  const implied = useMemo(() => {
    const boot = bootstrapZeros(curve.map((p) => ({ years: p.years, yieldPct: p.yield })), { interpolation: url.interp });
    const series: Series[] = [
      { id: "par", label: "Par yield (quoted)", color: PRIMARY, points: points(curve) },
      { id: "zero", label: "Zero rate", color: SERIES[2], points: boot.grid.map((t, i) => [t, boot.zero[i] * 100]) },
      { id: "fwd", label: "Six-month forward rate", color: CHANGED, points: boot.grid.map((t, i) => [t, boot.forward[i] * 100]) },
    ];
    const peak = boot.forward.reduce((a, v, i) => (v > a.v ? { v, t: boot.grid[i] } : a), { v: -Infinity, t: 0 });
    return { series, peak };
  }, [curve, url.interp]);

  const { move, most } = compare;

  return (
    <>
      <Figure
        title={`${move.headline ?? "The curve today"} ${move.headline ? `since ${dayLabel(then.date)}` : ""}`.trim()}
        subtitle={
          <>
            Treasury par yields by maturity.
            {most && ` The ${most.label} moved most, by ${signedBps(most.bps)}.`}
            {move.name && ` Traders call this a ${move.name}.`}
          </>
        }
        controls={
          <>
            <Segmented label="Compare with" options={PRESETS} value={preset?.value ?? ""} onChange={(v) => setUrl({ vs: v })} />
            <RangeField
              label="Or pick a date"
              className="w-full sm:w-72"
              min={0}
              max={Math.max(1, rows.length - 2)}
              step={1}
              value={Math.min(thenIndex, rows.length - 2)}
              format={(i) => dayLabel(rows[i]?.date ?? then.date)}
              onChange={(i) => setUrl({ vs: rows[i].date })}
            />
          </>
        }
      >
        <div className="grid grid-cols-1 gap-x-12 gap-y-8 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
          <LineChart
            ariaLabel={`Treasury par yields by maturity on ${dayLabel(latest.date)} and ${dayLabel(then.date)}`}
            exportTitle={`Treasury curve, ${dayLabel(latest.date)} and ${dayLabel(then.date)}`}
            series={compare.series}
            xType="tenor"
            yLabel="Yield (%)"
            yUnit="%"
            height={340}
            source={TREASURY_SOURCE}
          />
          <div>
            <h3 className="mb-2 text-sm font-medium tracking-normal text-muted">Change at each maturity</h3>
            <CategoryBarChart
              ariaLabel={`Change in yield at each maturity since ${dayLabel(then.date)}, in basis points`}
              exportTitle={`Change in Treasury yields since ${then.date}`}
              categoryLabel="Maturity"
              yLabel="Basis points"
              yUnit=" bps"
              formatY={(v) => String(Math.round(v)).replace("-", "−")}
              categories={move.changes.map((c) => c.label)}
              series={[{ id: "change", label: "Change", color: PRIMARY, values: move.changes.map((c) => c.bps) }]}
              height={340}
            />
          </div>
        </div>
      </Figure>

      <ShockScenario curve={curve} kind={url.shock} sizeBps={url.bp} onChange={({ kind, sizeBps }) => setUrl({ shock: kind, bp: sizeBps })} />

      <Figure
        title={
          history.slope === null
            ? "The slope over two years"
            : history.slope > 0
              ? `Ten-year yields are ${Math.round(toBps(history.slope))} bps above three-month bills`
              : `Ten-year yields are ${Math.abs(Math.round(toBps(history.slope)))} bps below three-month bills`
        }
        subtitle="The slope of the curve over two years: the 10-year yield minus the 3-month (3m10y) and minus the 2-year (2s10s). Below zero, the curve is inverted."
      >
        <LazyMount minHeight={380}>
          <LineChart
            ariaLabel="3m10y and 2s10s spreads over two years, in basis points"
            exportTitle="Treasury curve spreads"
            series={history.spreads}
            xType="time"
            yLabel="Basis points (bps)"
            zeroBaseline
            height={300}
            source={TREASURY_SOURCE}
          />
        </LazyMount>
      </Figure>

      <Figure title="Two years of curves, week by week" subtitle="Each column is one week’s curve, with short maturities at the bottom. Stronger color means a higher yield.">
        <LazyMount minHeight={380}>
          <Heatmap
            ariaLabel="Treasury yields by maturity, weekly over two years"
            exportTitle="Treasury yields by week"
            dates={history.heat.dates}
            tenors={history.heat.tenors}
            values={history.heat.values}
            unit="%"
            source={TREASURY_SOURCE}
          />
        </LazyMount>
      </Figure>

      <Figure
        title={`Forward rates peak at ${(implied.peak.v * 100).toFixed(2)}%, ${implied.peak.t} years out`}
        subtitle="Zero rates discount a single payment; forward rates are the future six-month rates that would make every maturity pay the same. Both are derived from the par curve."
        controls={<Segmented label="Fill the gaps between maturities with" options={INTERPOLATIONS} value={url.interp} onChange={(v) => setUrl({ interp: v })} />}
      >
        <LazyMount minHeight={400}>
          <LineChart
            ariaLabel="Par, zero and six-month forward rates by maturity"
            series={implied.series}
            exportTitle={`Zero and forward curve (${url.interp === "pchip" ? "smooth" : "linear"})`}
            xType="tenor"
            yLabel="Rate (%)"
            yUnit="%"
            height={320}
            source="Bootstrapped from the Treasury par curve; annual compounding"
          />
        </LazyMount>
        <p className="mt-3 max-w-[68ch] text-sm text-muted">
          Forwards exaggerate any kink in the curve. Joining the quoted maturities with straight lines puts a kink at each one, which shows up as jumps in the
          forward rate, most of all at 20 years. The smooth fit passes through the same quotes without them.
        </p>
      </Figure>
    </>
  );
}
