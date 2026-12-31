"use client";
import { useMemo } from "react";
import { Figure } from "@/components/ui/Figure";
import { LoadError } from "@/components/ui/LoadError";
import { PageHeader } from "@/components/ui/PageHeader";
import { CopyLinkButton } from "@/components/ui/CopyLinkButton";
import { button } from "@/components/ui/button";
import { ExportButtons } from "@/components/ui/ExportButtons";
import { NumberField } from "@/components/ui/fields";
import { ScrollRegion } from "@/components/ui/ScrollRegion";
import { Segmented } from "@/components/ui/Segmented";
import { Skeleton } from "@/components/ui/Skeleton";
import { CategoryBarChart } from "@/components/charts/CategoryBarChart";
import { useTreasuryRows } from "@/components/useTreasuryRows";
import { useUrlState } from "@/components/useUrlState";
import { carryRollDown } from "@/lib/carry";
import { REFERENCE, SERIES } from "@/lib/chartColors";
import { dayLabel } from "@/lib/dates";
import { rowToCurve } from "@/lib/finance";
import { signedBps } from "@/lib/format";
import { TREASURY_SOURCE } from "@/lib/sources";
import type { YieldRow } from "@/lib/types";
import { num, oneOf, type Codec, type Schema } from "@/lib/urlState";

const HORIZONS = [
  { label: "1 month", value: "1M", years: 1 / 12 },
  { label: "3 months", value: "3M", years: 0.25 },
  { label: "6 months", value: "6M", years: 0.5 },
  { label: "1 year", value: "1Y", years: 1 },
];

const percent = num({ min: 0, max: 25 });
/** A repo rate in percent, or null for "use the one-month bill". */
const optionalRate: Codec<number | null> = {
  encode: (v) => (v === null ? "" : percent.encode(v)),
  decode: (raw) => percent.decode(raw),
};

const URL_DEFAULTS = { horizon: "3M", funding: "repo" as "repo" | "cash", repo: null as number | null };
const URL_SCHEMA: Schema<typeof URL_DEFAULTS> = {
  horizon: oneOf(HORIZONS.map((h) => h.value)),
  funding: oneOf(["repo", "cash"] as const),
  repo: optionalRate,
};

export function CarryClient() {
  const { rows, error, retry } = useTreasuryRows(30);
  const [url, setUrl, shareUrl] = useUrlState(URL_SCHEMA, URL_DEFAULTS);
  return (
    <div className="space-y-14">
      <PageHeader title="Carry and roll-down" method="carry" actions={<CopyLinkButton getUrl={shareUrl} />}>
        What a Treasury earns if the curve stays exactly where it is: its yield, plus the price gain as it ages into a lower-yielding part of the curve, minus
        the cost of borrowing the money to hold it.
      </PageHeader>
      {error ? (
        <LoadError what="Treasury yields" onRetry={retry} />
      ) : rows ? (
        <Loaded latest={rows[rows.length - 1]} url={url} setUrl={setUrl} />
      ) : (
        <div role="status" aria-label="Loading Treasury yields" className="space-y-14">
          <Skeleton className="h-[34rem]" />
          <Skeleton className="h-96" />
        </div>
      )}
    </div>
  );
}

function Loaded({ latest, url, setUrl }: { latest: YieldRow; url: typeof URL_DEFAULTS; setUrl: (patch: Partial<typeof URL_DEFAULTS>) => void }) {
  const horizon = HORIZONS.find((h) => h.value === url.horizon) ?? HORIZONS[1];
  const curve = useMemo(() => rowToCurve(latest).map((p) => ({ years: p.years, yieldPct: p.yield, label: p.label })), [latest]);
  const bill = curve[0];
  const funded = url.funding === "repo";
  const repo = funded ? (url.repo ?? bill.yieldPct) : 0;
  const points = useMemo(() => carryRollDown(curve, horizon.years, repo), [curve, horizon.years, repo]);
  const best = points.reduce((a, b) => (b.totalBps > a.totalBps ? b : a), points[0]);
  const over = `over ${horizon.label}`;

  const title = !best
    ? "Nothing on the curve is longer than this period"
    : best.totalBps <= 0
      ? `At a ${repo.toFixed(2)}% repo rate, no Treasury covers its funding ${over}`
      : funded
        ? `After ${repo.toFixed(2)}% repo, the ${best.label} earns the most ${over}: ${signedBps(best.totalBps)}`
        : `Bought with cash, the ${best.label} earns the most ${over}: ${signedBps(best.totalBps)}`;

  return (
    <>
      <Figure
        title={title}
        subtitle={`Return in basis points of price if the curve of ${dayLabel(latest.date)} doesn’t change.`}
        controls={
          <>
            <Segmented label="Holding period" options={HORIZONS} value={url.horizon} onChange={(v) => setUrl({ horizon: v })} />
            <Segmented
              label="Paid for with"
              options={[
                { label: "Repo borrowing", value: "repo" as const },
                { label: "Cash", value: "cash" as const },
              ]}
              value={url.funding}
              onChange={(v) => setUrl({ funding: v })}
            />
            {funded && (
              <div className="flex items-end gap-2">
                <NumberField label="Repo rate" unit="%" className="w-28" min={0} max={25} step={0.05} value={+repo.toFixed(3)} onChange={(v) => setUrl({ repo: v })} />
                {url.repo !== null && (
                  <button type="button" onClick={() => setUrl({ repo: null })} className={button("quiet")}>
                    Use the {bill.label} bill
                  </button>
                )}
              </div>
            )}
          </>
        }
      >
        {points.length > 0 && (
          <>
            <CategoryBarChart
              ariaLabel={`Carry, roll-down${funded ? ", repo cost" : ""} and net return by maturity ${over}, in basis points`}
              exportTitle={`Carry and roll-down ${horizon.value}`}
              categoryLabel="Maturity"
              yLabel="Basis points"
              yUnit=" bps"
              formatY={(v) => String(Math.round(v)).replace("-", "−")}
              categories={points.map((p) => p.label)}
              series={[
                { id: "carry", label: "Yield income", color: SERIES[0], values: points.map((p) => p.carryBps) },
                { id: "roll", label: "Roll-down", color: SERIES[1], values: points.map((p) => p.rollBps) },
                ...(funded ? [{ id: "repo", label: "Repo cost", color: REFERENCE, values: points.map((p) => -p.financingBps) }] : []),
              ]}
              net="Net"
              height={360}
              source={TREASURY_SOURCE}
            />
            {funded && url.repo === null && (
              <p className="mt-3 max-w-[68ch] text-sm text-muted">
                The repo rate starts at today’s {bill.label} Treasury bill yield, a stand-in because repo rates aren’t in the Treasury feed. Enter your own
                funding rate to replace it.
              </p>
            )}
          </>
        )}
      </Figure>

      {best && (
        <Figure title="How much can go wrong before the return is gone" subtitle="Breakeven rise: how far yields can climb over the period before the position loses money. Breakeven repo: the borrowing rate that would use up the return.">
          <ScrollRegion label="Carry, roll-down and breakevens by maturity">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Maturity</th>
                  <th scope="col">Yield</th>
                  <th scope="col">Income</th>
                  <th scope="col">Roll-down</th>
                  {funded && <th scope="col">Repo cost</th>}
                  <th scope="col">Net</th>
                  <th scope="col">Breakeven rise</th>
                  <th scope="col">Breakeven repo</th>
                </tr>
              </thead>
              <tbody>
                {points.map((p) => (
                  <tr key={p.label}>
                    <th scope="row">{p.label}</th>
                    <td>{p.yieldPct.toFixed(2)}%</td>
                    <td>{signedBps(p.carryBps)}</td>
                    <td>{signedBps(p.rollBps)}</td>
                    {funded && <td>{signedBps(-p.financingBps)}</td>}
                    <td className={`font-semibold ${p.totalBps >= 0 ? "text-pos" : "text-neg"}`}>{signedBps(p.totalBps)}</td>
                    <td>{signedBps(p.breakevenBps)}</td>
                    <td>{p.breakevenRepoPct.toFixed(2)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </ScrollRegion>
          <div className="mt-2 flex flex-wrap items-start justify-between gap-x-6 gap-y-2">
            <p className="max-w-[68ch] text-sm text-muted">
              Short maturities look safest here only because they barely react to yields. Compare the breakeven rise with how much that maturity’s yield usually
              moves in the same time.
            </p>
            <ExportButtons
              title={`Carry and roll-down table ${horizon.value}`}
              csv={() => ({
                columns: ["Maturity", "Yield (%)", "Income (bps)", "Roll-down (bps)", "Repo cost (bps)", "Net (bps)", "Breakeven rise (bps)", "Breakeven repo (%)"],
                rows: points.map((p) => [p.label, p.yieldPct, p.carryBps, p.rollBps, p.financingBps, p.totalBps, p.breakevenBps, p.breakevenRepoPct]),
              })}
            />
          </div>
        </Figure>
      )}
    </>
  );
}
