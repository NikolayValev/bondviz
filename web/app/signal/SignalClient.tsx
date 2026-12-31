"use client";
import { useCallback, useEffect, useMemo, useState } from "react";
import { Figure } from "@/components/ui/Figure";
import { LoadError } from "@/components/ui/LoadError";
import { PageHeader } from "@/components/ui/PageHeader";
import { CopyLinkButton } from "@/components/ui/CopyLinkButton";
import { ExportButtons } from "@/components/ui/ExportButtons";
import { ScrollRegion } from "@/components/ui/ScrollRegion";
import { Skeleton } from "@/components/ui/Skeleton";
import { SpreadHistoryChart } from "@/components/charts/SpreadHistoryChart";
import { useUrlState } from "@/components/useUrlState";
import { dayLabel, monthYear } from "@/lib/dates";
import { signedBps } from "@/lib/format";
import {
  currentStatus,
  describeRecord,
  inversionEpisodes,
  inversionPeriods,
  NBER_RECESSIONS,
  signalRecord,
  SIGNAL_WINDOW_MONTHS,
  type PeriodOutcome,
} from "@/lib/signal";
import { TREASURY_SOURCE } from "@/lib/sources";
import { loadSpreads, type SpreadHistory } from "@/lib/spreadsCache";
import { oneOf, type Schema } from "@/lib/urlState";
import { RelativeValuePanel, RV_WINDOWS, type RvWindow } from "./RelativeValuePanel";

const URL_DEFAULTS = { window: "10Y" as RvWindow };
const URL_SCHEMA: Schema<typeof URL_DEFAULTS> = { window: oneOf(RV_WINDOWS.map((w) => w.value)) };

// The 2020 recession was the pandemic shock: the 2019 inversion counts as a hit by the rule, but
// few read it as having forecast that.
const PANDEMIC_RECESSION = "2020-02-01";

function outcomeText(o: PeriodOutcome): string {
  if (o.kind === "recession")
    return `Recession from ${monthYear(o.recessionStart)}, ${o.leadMonths} months after it began${o.recessionStart === PANDEMIC_RECESSION ? " *" : ""}`;
  if (o.kind === "pending") return `Too early to tell until ${monthYear(o.windowEnds)}`;
  return `No recession within ${SIGNAL_WINDOW_MONTHS} months of ending`;
}

export function SignalClient() {
  const [history, setHistory] = useState<SpreadHistory | null>(null);
  const [error, setError] = useState(false);
  const [url, setUrl, shareUrl] = useUrlState(URL_SCHEMA, URL_DEFAULTS);

  const load = useCallback(() => {
    loadSpreads().then(setHistory, () => setError(true));
  }, []);
  useEffect(load, [load]);

  return (
    <div className="space-y-14">
      <PageHeader title="Recession signal" method="signal" actions={<CopyLinkButton getUrl={shareUrl} />}>
        Long-term yields usually sit above short-term ones. When they fall below, the curve is “inverted”, which has often come before a U.S. recession. Here is
        every inversion since 1990 and what followed it.
      </PageHeader>
      {error ? (
        <LoadError
          what="the spread history"
          onRetry={() => {
            setError(false);
            load();
          }}
        />
      ) : history ? (
        <Loaded history={history} span={url.window} onSpan={(window) => setUrl({ window })} />
      ) : (
        <div role="status" className="space-y-14">
          <div>
            <p className="mb-4 text-muted">Loading every trading day since 1990. The first load can take a few seconds.</p>
            <Skeleton className="h-[32rem]" />
          </div>
          <Skeleton className="h-80" />
        </div>
      )}
    </div>
  );
}

function Loaded({ history, span, onSpan }: { history: SpreadHistory; span: RvWindow; onSpan: (w: RvWindow) => void }) {
  const { points, missingYears } = history;
  const view = useMemo(() => {
    const status = currentStatus(points);
    const first = points[0].date;
    const forward = inversionPeriods(inversionEpisodes(points), status.date ?? first); // chronological
    return { status, periods: forward.slice().reverse(), record: forward.length ? describeRecord(signalRecord(forward, first), first) : "" };
  }, [points]);
  const { status, periods } = view;

  const gap = status.s10y3m === null ? null : Math.round(Math.abs(status.s10y3m * 100));
  const title =
    gap === null
      ? "The spread between ten-year and three-month yields"
      : status.inverted
        ? `The curve is inverted: ten-year yields are ${gap} bps below three-month bills`
        : `The curve is not inverted: ten-year yields are ${gap} bps above three-month bills`;

  return (
    <>
      <Figure
        title={title}
        subtitle={
          <>
            The 10-year yield minus the 3-month (3m10y) and minus the 2-year (2s10s), daily since 1990{status.date ? `, to ${dayLabel(status.date)}` : ""}.
            {status.inverted && ` Inverted for ${status.streakDays} trading days in a row.`}
          </>
        }
      >
        <SpreadHistoryChart
          ariaLabel="3m10y and 2s10s spreads since 1990 with inversions and recessions shaded"
          exportTitle="Treasury spreads since 1990"
          points={points}
          recessions={NBER_RECESSIONS}
          source={`${TREASURY_SOURCE}; recession dates from NBER`}
        />
        <p className="mt-4 max-w-[68ch] text-muted">{view.record}</p>
        {missingYears.length > 0 && (
          <p className="mt-2 text-sm text-warn">The Treasury feed didn’t return {missingYears.join(", ")}, so inversions in {missingYears.length === 1 ? "that year" : "those years"} are missing here.</p>
        )}
      </Figure>

      <RelativeValuePanel points={points} span={span} onSpan={onSpan} />

      <Figure title="What followed each inversion" subtitle={`Periods when 3m10y was at or below zero, and whether a recession began during them or within ${SIGNAL_WINDOW_MONTHS} months after.`}>
        <ScrollRegion label="Inversion periods">
          <table className="data-table">
            <thead>
              <tr>
                <th scope="col">Began</th>
                <th scope="col">Ended</th>
                <th scope="col">Days inverted</th>
                <th scope="col">Deepest</th>
                <th scope="col" className="pl-8! text-left!">
                  What followed
                </th>
              </tr>
            </thead>
            <tbody>
              {periods.map((p) => (
                <tr key={p.start}>
                  <th scope="row">{dayLabel(p.start)}</th>
                  <td>{dayLabel(p.end)}</td>
                  <td>{p.invertedDays}</td>
                  <td>{signedBps(p.maxDepthBps)}</td>
                  <td className="pl-8! text-left!">{outcomeText(p.outcome)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </ScrollRegion>
        <div className="mt-3 flex flex-wrap items-start justify-between gap-x-6 gap-y-2">
          <div className="max-w-[68ch] space-y-1 text-sm text-muted">
            <p>Stretches less than six months apart count as one period. The 1990 recession is left out because the data starts only six months before it.</p>
            {periods.some((p) => p.outcome.kind === "recession" && p.outcome.recessionStart === PANDEMIC_RECESSION) && (
              <p>* The 2020 recession was the pandemic. It counts by this rule, but few would say the 2019 inversion saw it coming.</p>
            )}
          </div>
          <ExportButtons
            title="Inversion periods 3m10y"
            csv={() => ({
              columns: ["Start", "End", "Days inverted", "Separate runs", "Deepest (bps)", "Outcome", "Recession start", "Lead (months)"],
              rows: periods.map((p) => [
                p.start,
                p.end,
                p.invertedDays,
                p.runs,
                p.maxDepthBps,
                p.outcome.kind,
                p.outcome.kind === "recession" ? p.outcome.recessionStart : null,
                p.outcome.kind === "recession" ? p.outcome.leadMonths : null,
              ]),
            })}
          />
        </div>
      </Figure>
    </>
  );
}
