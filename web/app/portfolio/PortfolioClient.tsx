"use client";
import { useMemo } from "react";
import { Figure } from "@/components/ui/Figure";
import { PageHeader } from "@/components/ui/PageHeader";
import { CopyLinkButton } from "@/components/ui/CopyLinkButton";
import { button, iconButton } from "@/components/ui/button";
import { ExportButtons } from "@/components/ui/ExportButtons";
import { COUPONS_A_YEAR, INPUT, NumberField, SelectField } from "@/components/ui/fields";
import { MultiSelect } from "@/components/ui/Segmented";
import { Skeleton } from "@/components/ui/Skeleton";
import { Stat, Stats } from "@/components/ui/Stat";
import { KeyRateRisk } from "@/components/KeyRateRisk";
import { ScenarioTable } from "@/components/ScenarioTable";
import { LineChart, type Series } from "@/components/charts/LineChart";
import { useTreasuryRows } from "@/components/useTreasuryRows";
import { useUrlState } from "@/components/useUrlState";
import { PRIMARY } from "@/lib/chartColors";
import { dayLabel } from "@/lib/dates";
import { curveYieldAt, rowToCurve, symmetricShifts } from "@/lib/finance";
import { money, money0 } from "@/lib/format";
import { portfolioKeyRates, portfolioMetrics, portfolioScenario } from "@/lib/portfolio";
import { couponFor, round2, starterPortfolio, toBonds, type Position } from "@/lib/starterPortfolio";
import type { CurvePoint } from "@/lib/types";
import { num, numSet, oneOf, records, text, type Codec, type Schema } from "@/lib/urlState";

const SHIFTS = [25, 50, 100, 200];
const MAX_HOLDINGS = 25;
const LIMITS = {
  face: { min: 0, max: 1e10 },
  couponPct: { min: 0, max: 50 },
  yieldPct: { min: 0, max: 50 },
  years: { min: 0.5, max: 100 },
};

const positions = records<Position>(
  {
    label: text(40),
    face: num(LIMITS.face),
    couponPct: num(LIMITS.couponPct),
    yieldPct: num(LIMITS.yieldPct),
    years: num(LIMITS.years),
    freq: oneOf([1, 2, 4] as const),
  },
  MAX_HOLDINGS,
);
/** The visitor's portfolio, or null for the starter one, which is built from today's curve. */
const book: Codec<Position[] | null> = {
  encode: (v) => (v === null ? "starter" : positions.encode(v)),
  decode: (raw) => (raw === "starter" ? null : positions.decode(raw)),
};

// The holdings and the moves live in the URL, so a portfolio can be shared as a link:
// /portfolio?book=2-year%20note,50000,4.5,4.6,2,2~…
const URL_DEFAULTS = { book: null as Position[] | null, shifts: [25, 50, 100] };
const URL_SCHEMA: Schema<typeof URL_DEFAULTS> = { book, shifts: numSet(SHIFTS) };

/** Yields for the starter portfolio when the Treasury feed can't be reached. */
const FALLBACK: CurvePoint[] = [
  { label: "2Y", years: 2, yield: 4.5 },
  { label: "30Y", years: 30, yield: 5 },
];
export function PortfolioClient() {
  const { rows, error } = useTreasuryRows(30);
  const [s, set, shareUrl] = useUrlState(URL_SCHEMA, URL_DEFAULTS);
  const latest = rows?.[rows.length - 1] ?? null;
  const curve = useMemo(() => (latest ? rowToCurve(latest) : error ? FALLBACK : null), [latest, error]);
  const holdings = useMemo(() => s.book ?? (curve ? starterPortfolio(curve) : null), [s.book, curve]);

  return (
    <div className="space-y-14">
      <PageHeader title="Portfolio risk" method="portfolio" actions={<CopyLinkButton getUrl={shareUrl} />}>
        Add up the interest-rate risk of several bonds: how much the whole portfolio moves when yields do, and which part of the curve it depends on.
      </PageHeader>
      {holdings ? (
        <Loaded
          holdings={holdings}
          setHoldings={(next) => set({ book: next })}
          onReset={s.book === null ? null : () => set({ book: null })}
          shifts={s.shifts}
          setShifts={(shifts) => set({ shifts })}
          market={latest && curve ? { date: latest.date, curve } : null}
          failed={error && s.book === null}
        />
      ) : (
        <div role="status" aria-label="Loading today’s Treasury yields" className="space-y-14">
          <Skeleton className="h-48" />
          <Skeleton className="h-[26rem]" />
        </div>
      )}
    </div>
  );
}

function Loaded({
  holdings,
  setHoldings,
  onReset,
  shifts,
  setShifts,
  market,
  failed,
}: {
  holdings: Position[];
  setHoldings: (next: Position[]) => void;
  onReset: (() => void) | null;
  shifts: number[];
  setShifts: (v: number[]) => void;
  market: { date: string; curve: CurvePoint[] } | null;
  failed: boolean;
}) {
  const m = useMemo(() => {
    const bonds = toBonds(holdings);
    const line = portfolioScenario(bonds, Array.from({ length: 41 }, (_, i) => -200 + i * 10));
    const series: Series[] = [{ id: "value", label: "Portfolio value", color: PRIMARY, points: line.map((r) => [r.shiftBps, r.newPrice]) }];
    return { metrics: portfolioMetrics(bonds), rows: portfolioScenario(bonds, symmetricShifts(shifts)), krds: portfolioKeyRates(bonds), series, up: line[line.length - 11] };
  }, [holdings, shifts]);
  const { metrics } = m;
  const hasValue = metrics.totalValue > 0;

  const update = (i: number, patch: Partial<Position>) => setHoldings(holdings.map((h, j) => (j === i ? { ...h, ...patch } : h)));
  const remove = (i: number) => setHoldings(holdings.filter((_, j) => j !== i));
  const add = () => {
    const y = market ? round2(curveYieldAt(market.curve, 7)) : 4.5;
    setHoldings([...holdings, { label: `Bond ${holdings.length + 1}`, face: 50_000, couponPct: couponFor(y), yieldPct: y, years: 7, freq: 2 }]);
  };
  const repriceable = market !== null && holdings.some((h) => h.yieldPct !== round2(curveYieldAt(market.curve, h.years)));

  return (
    <>
      {hasValue && (
        <Figure
          title={`This portfolio loses $${money0(metrics.dv01)} for every basis point yields rise`}
          subtitle={`That is ${(metrics.weightedDuration).toFixed(1)}% of its value for a full percentage point, before convexity.`}
        >
          <Stats>
            <Stat label="Market value" value={`$${money0(metrics.totalValue)}`} />
            <Stat label="DV01" value={`$${money(metrics.dv01)}`} sub="per basis point" />
            <Stat label="Duration" value={metrics.weightedDuration.toFixed(2)} sub="modified, in years" />
            <Stat label="Convexity" value={metrics.weightedConvexity.toFixed(1)} sub="years squared" />
            <Stat label="Average yield" value={`${(metrics.weightedYield * 100).toFixed(2)}%`} sub="weighted by value" />
            <Stat label="Average maturity" value={metrics.weightedMaturity.toFixed(1)} sub="years" />
          </Stats>
        </Figure>
      )}

      <Figure
        title="Holdings"
        subtitle={
          failed
            ? "Today’s Treasury yields couldn’t be loaded, so these example yields are placeholders. Edit anything."
            : onReset === null && market
              ? `An example built from Treasury yields on ${dayLabel(market.date)}. Edit anything.`
              : "Yields are bond-equivalent, the way the market quotes them."
        }
      >
        {holdings.length === 0 ? (
          <p className="rounded-lg bg-panel px-5 py-8 text-center text-muted">No holdings yet. Add a bond to see its risk.</p>
        ) : (
          <>
            <div aria-hidden="true" className={`${ROW} hidden border-b border-line-strong pb-2 text-sm text-muted lg:grid`}>
              <span>Name</span>
              <span>Face value</span>
              <span>Coupon</span>
              <span>Yield</span>
              <span>Maturity</span>
              <span>Coupons a year</span>
              <span className="text-right">Value</span>
              <span className="text-right">Share</span>
              <span className="text-right">DV01</span>
              <span />
            </div>
            <ul className="divide-y divide-line">
              {holdings.map((h, i) => {
                const hm = metrics.holdings[i];
                const name = h.label || `Bond ${i + 1}`;
                return (
                  <li key={i} aria-label={name} className={`${ROW} py-4 lg:py-2`}>
                    <div className="col-span-2 flex items-center gap-2 sm:col-span-3 lg:col-span-1">
                      <input aria-label={`Name of bond ${i + 1}`} value={h.label} maxLength={40} onChange={(e) => update(i, { label: e.target.value })} className={INPUT} />
                      <span className="lg:hidden">
                        <RemoveButton name={name} onClick={() => remove(i)} />
                      </span>
                    </div>
                    <NumberField label="Face value" labelClass="lg:sr-only" unit="$" step={1000} {...LIMITS.face} value={h.face} onChange={(face) => update(i, { face })} />
                    <NumberField label="Coupon" labelClass="lg:sr-only" unit="%" step={0.125} {...LIMITS.couponPct} value={h.couponPct} onChange={(couponPct) => update(i, { couponPct })} />
                    <NumberField label="Yield" labelClass="lg:sr-only" unit="%" step={0.05} {...LIMITS.yieldPct} value={h.yieldPct} onChange={(yieldPct) => update(i, { yieldPct })} />
                    <NumberField label="Maturity" labelClass="lg:sr-only" unit="yr" step={0.5} {...LIMITS.years} value={h.years} onChange={(years) => update(i, { years })} />
                    <SelectField label="Coupons a year" labelClass="lg:sr-only" options={COUPONS_A_YEAR} value={h.freq} onChange={(freq) => update(i, { freq })} />
                    <Result label="Value">${money0(hm.value)}</Result>
                    <Result label="Share">{(hm.weight * 100).toFixed(0)}%</Result>
                    <Result label="DV01">${money(hm.dv01)}</Result>
                    <span className="hidden lg:block">
                      <RemoveButton name={name} onClick={() => remove(i)} />
                    </span>
                  </li>
                );
              })}
            </ul>
          </>
        )}
        <div className="mt-4 flex flex-wrap gap-2">
          <button type="button" onClick={add} disabled={holdings.length >= MAX_HOLDINGS} className={button("primary")}>
            Add a bond
          </button>
          {market && (
            <button
              type="button"
              disabled={!repriceable}
              onClick={() => setHoldings(holdings.map((h) => ({ ...h, yieldPct: round2(curveYieldAt(market.curve, h.years)) })))}
              className={button("secondary")}
            >
              Use today’s yields
            </button>
          )}
          {onReset && (
            <button type="button" onClick={onReset} className={button("quiet")}>
              Reset to the example
            </button>
          )}
        </div>
      </Figure>

      {hasValue && (
        <>
          <Figure
            title={`If every yield rose one point, it would lose $${money0(Math.abs(m.up.dollarChange))}, or ${Math.abs(m.up.pctChange * 100).toFixed(1)}%`}
            subtitle="Value of the whole portfolio when all yields move by the same amount."
          >
            <div className="grid grid-cols-1 items-start gap-x-12 gap-y-8 lg:grid-cols-2">
              <LineChart
                ariaLabel="Portfolio value against a parallel move in yields"
                exportTitle="Portfolio value against yields"
                series={m.series}
                xLabel="Move in yields (bps)"
                yLabel="Portfolio value ($ thousands)"
                formatX={(v) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v)}`}
                formatY={(v) => money0(v / 1000)}
                formatValue={(v) => `$${money0(v)}`}
                marker={{ x: 0, y: metrics.totalValue, label: "Today" }}
                height={320}
              />
              <div>
                <MultiSelect label="Compare moves of" options={SHIFTS.map((v) => ({ label: `±${v} bps`, value: v }))} value={shifts} onChange={setShifts} />
                <div className="mt-5">
                  <ScenarioTable label="Portfolio value after a parallel move in yields" rows={m.rows} valueLabel="Value" />
                </div>
                <div className="mt-2 flex flex-wrap items-start justify-between gap-x-6 gap-y-2">
                  <p className="max-w-[44ch] text-sm text-muted">Estimate uses duration and convexity; the other columns reprice every bond.</p>
                  <ExportButtons
                    title="Portfolio scenarios"
                    csv={() => ({
                      columns: ["Shift (bps)", "Portfolio value ($)", "Change ($)", "Change (%)", "Duration + convexity estimate (%)"],
                      rows: m.rows.map((r) => [r.shiftBps, r.newPrice, r.dollarChange, r.pctChange * 100, r.approxPctChange * 100]),
                    })}
                  />
                </div>
              </div>
            </div>
          </Figure>
          <KeyRateRisk krds={m.krds} subject="the portfolio" />
        </>
      )}
    </>
  );
}

/** One holding: stacked fields on small screens, one line of a table from lg up. */
const ROW =
  "grid grid-cols-2 gap-3 sm:grid-cols-3 lg:items-center lg:grid-cols-[minmax(8rem,1.4fr)_minmax(7rem,1fr)_5.5rem_5.5rem_5.5rem_7rem_6rem_3.5rem_4.5rem_2.25rem]";

function Result({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-2 self-end text-sm lg:block lg:self-center lg:text-right">
      <span className="text-muted lg:sr-only">{label}</span>
      <span className="tabular-nums">{children}</span>
    </div>
  );
}

function RemoveButton({ name, onClick }: { name: string; onClick: () => void }) {
  return (
    <button type="button" onClick={onClick} aria-label={`Remove ${name}`} className={iconButton()}>
      <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
        <path d="M2 2l10 10M12 2L2 12" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" />
      </svg>
    </button>
  );
}
