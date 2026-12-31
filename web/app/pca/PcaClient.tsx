"use client";
import { useMemo } from "react";
import { Figure } from "@/components/ui/Figure";
import { LoadError } from "@/components/ui/LoadError";
import { PageHeader } from "@/components/ui/PageHeader";
import { CopyLinkButton } from "@/components/ui/CopyLinkButton";
import { Segmented } from "@/components/ui/Segmented";
import { Skeleton } from "@/components/ui/Skeleton";
import { LineChart, Series } from "@/components/charts/LineChart";
import { useTreasuryRows } from "@/components/useTreasuryRows";
import { useUrlState } from "@/components/useUrlState";
import { SERIES } from "@/lib/chartColors";
import { dayLabel, shiftMonths } from "@/lib/dates";
import { TENOR_YEARS } from "@/lib/finance";
import { pca, type PcaBasis } from "@/lib/pca";
import { TREASURY_SOURCE } from "@/lib/sources";
import type { YieldRow } from "@/lib/types";
import { oneOf, type Schema } from "@/lib/urlState";

const LOOKBACKS = [
  { label: "1 year", value: "1Y", months: 12, days: 380 },
  { label: "2 years", value: "2Y", months: 24, days: 745 },
  { label: "5 years", value: "5Y", months: 60, days: 1840 },
];
const BASES: { label: string; value: PcaBasis }[] = [
  { label: "Daily changes", value: "changes" },
  { label: "Yield levels", value: "levels" },
];
/** What the first three factors usually look like on a Treasury curve. */
const FACTORS = [
  { name: "Level", text: "Every yield moves the same way. The biggest risk in almost any bond portfolio." },
  { name: "Slope", text: "Short and long yields move apart or together: the curve steepens or flattens." },
  { name: "Curvature", text: "The middle of the curve moves against both ends." },
];

const URL_DEFAULTS = { lookback: "1Y", basis: "changes" as PcaBasis };
const URL_SCHEMA: Schema<typeof URL_DEFAULTS> = {
  lookback: oneOf(LOOKBACKS.map((l) => l.value)),
  basis: oneOf<PcaBasis>(["changes", "levels"]),
};

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

export function PcaClient() {
  const [url, setUrl, shareUrl] = useUrlState(URL_SCHEMA, URL_DEFAULTS);
  const lookback = LOOKBACKS.find((l) => l.value === url.lookback) ?? LOOKBACKS[0];
  const { rows: loaded, error, retry } = useTreasuryRows(lookback.days);
  // The feed is asked for a few days more than the period, counted back from today; the period
  // itself runs back from the latest curve.
  const rows = useMemo(() => {
    const last = loaded?.at(-1);
    return loaded && last ? loaded.filter((r) => r.date >= shiftMonths(last.date, -lookback.months)) : loaded;
  }, [loaded, lookback.months]);

  return (
    <div className="space-y-14">
      <PageHeader title="Curve factors" method="pca" actions={<CopyLinkButton getUrl={shareUrl} />}>
        A dozen Treasury yields move every day, but not independently. Principal component analysis (PCA) finds the few patterns that explain most of the
        movement.
      </PageHeader>

      <div className="flex flex-wrap items-end gap-x-6 gap-y-4">
        <Segmented label="Period" options={LOOKBACKS} value={url.lookback} onChange={(v) => setUrl({ lookback: v })} />
        <Segmented label="Analyze" options={BASES} value={url.basis} onChange={(v) => setUrl({ basis: v })} />
      </div>

      {error ? (
        <LoadError what="Treasury yields" onRetry={retry} />
      ) : rows ? (
        <Loaded rows={rows} basis={url.basis} />
      ) : (
        <div role="status" aria-label="Loading Treasury yields" className="space-y-14">
          <Skeleton className="h-56" />
          <Skeleton className="h-[28rem]" />
          <Skeleton className="h-[28rem]" />
        </div>
      )}
    </div>
  );
}

function Loaded({ rows, basis }: { rows: YieldRow[]; basis: PcaBasis }) {
  const result = useMemo(() => pca(rows, 3, basis), [rows, basis]);
  const charts = useMemo(() => {
    if (!result) return null;
    const names = result.loadings.map((_, c) => FACTORS[c]?.name ?? `Factor ${c + 1}`);
    const loadings: Series[] = result.loadings.map((vec, c) => ({
      id: `f${c}`,
      label: names[c],
      color: SERIES[c],
      points: result.tenors.map((t, j) => [TENOR_YEARS[t], vec[j]]),
      dots: true,
    }));
    const scores: Series[] = result.loadings.map((_, c) => ({
      id: `s${c}`,
      label: names[c],
      color: SERIES[c],
      points: result.scores.map((s) => [Date.parse(s.date), s.values[c]]),
    }));
    return { loadings, scores };
  }, [result]);

  if (!result || !charts) return <p className="text-muted">There isn’t enough complete data in this period to run the analysis. Try a longer one.</p>;

  const changes = basis === "changes";
  const top3 = result.explained.reduce((a, b) => a + b, 0);
  const span = `${dayLabel(rows[0].date)} to ${dayLabel(rows[rows.length - 1].date)}`;
  const levelAt = (tenor: string) => result.loadings[0][result.tenors.findIndex((t) => t === tenor)];

  return (
    <>
      <Figure
        title={changes ? `One factor explains ${pct(result.explained[0])} of daily moves, three explain ${pct(top3)}` : `Three factors explain ${pct(top3)} of the variation in yields`}
        subtitle={`Share of the ${changes ? "variance in daily yield changes" : "variance in standardized yield levels"} explained by each factor, ${span}.`}
      >
        <ol className="grid grid-cols-1 gap-x-10 gap-y-6 sm:grid-cols-3">
          {result.explained.map((e, c) => (
            <li key={c}>
              <div className="flex items-baseline justify-between gap-3">
                <h3 className="text-base">{FACTORS[c].name}</h3>
                <span className="text-2xl font-semibold tracking-tight">{pct(e)}</span>
              </div>
              <div aria-hidden="true" className="mt-2 h-2 rounded-sm bg-panel">
                <div className="h-full rounded-r-sm" style={{ width: pct(e), background: SERIES[c] }} />
              </div>
              <p className="mt-3 text-sm text-muted">{FACTORS[c].text}</p>
            </li>
          ))}
        </ol>
      </Figure>

      <Figure
        title={changes && Number.isFinite(levelAt("10Y")) ? `A typical level move shifts the 2Y by ${levelAt("2Y").toFixed(1)} bps and the 10Y by ${levelAt("10Y").toFixed(1)} bps` : "The shape of each factor"}
        subtitle={
          changes
            ? "How far each maturity moves on a one-standard-deviation day of each factor, in basis points."
            : "Weight of each maturity in each factor. Signs are arbitrary for levels: a factor and its mirror image mean the same thing."
        }
      >
        <LineChart
          ariaLabel={`Factor shapes by maturity${changes ? ", in basis points on a one-standard-deviation day" : ""}`}
          exportTitle={`Curve factor shapes (${changes ? "daily changes" : "levels"})`}
          series={charts.loadings}
          xType="tenor"
          yLabel={changes ? "Basis points" : "Weight"}
          formatValue={changes ? (v) => `${v.toFixed(1).replace("-", "−")} bps` : undefined}
          zeroBaseline
          height={340}
          source={TREASURY_SOURCE}
        />
      </Figure>

      <Figure
        title={changes ? "How each factor has built up over the period" : "Each factor over time"}
        subtitle={
          changes
            ? "Running total of each factor’s daily moves, measured from their average. A rising level line means yields climbed faster than usual for this period; a rising slope line means the curve steepened."
            : "Factor scores by day, in standardized units."
        }
      >
        <LineChart
          ariaLabel="Factor scores over time"
          exportTitle={`Curve factor scores (${changes ? "daily changes" : "levels"})`}
          series={charts.scores}
          xType="time"
          yLabel={changes ? "Cumulative score" : "Score"}
          zeroBaseline
          height={320}
          source={TREASURY_SOURCE}
        />
      </Figure>
    </>
  );
}
