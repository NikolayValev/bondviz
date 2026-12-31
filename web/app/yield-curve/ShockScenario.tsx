"use client";
import { useMemo } from "react";
import { Figure } from "@/components/ui/Figure";
import { Segmented } from "@/components/ui/Segmented";
import { SelectField } from "@/components/ui/fields";
import { LineChart, Series } from "@/components/charts/LineChart";
import { CHANGED, PRIMARY } from "@/lib/chartColors";
import { applyShock, benchmarkImpacts, SHOCK_SIZES, SHOCKS, type ShockKind } from "@/lib/curveShocks";
import { signedBps, signedPct } from "@/lib/format";
import { CurvePoint } from "@/lib/types";
import { ScrollRegion } from "@/components/ui/ScrollRegion";
import { ExportButtons } from "@/components/ui/ExportButtons";

const BENCHMARKS = ["2Y", "5Y", "10Y", "30Y"];

/** Apply a named shock to today's curve and reprice benchmark Treasuries. */
export function ShockScenario({
  curve,
  kind,
  sizeBps,
  onChange,
}: {
  curve: CurvePoint[];
  kind: ShockKind;
  sizeBps: number;
  onChange: (next: { kind: ShockKind; sizeBps: number }) => void;
}) {
  const view = useMemo(() => {
    const spec = { kind, sizeBps };
    const series: Series[] = [
      { id: "shocked", label: "After the shock", color: CHANGED, points: applyShock(curve, spec).map((p) => [p.years, p.yield]), dots: true },
      { id: "today", label: "Today", color: PRIMARY, points: curve.map((p) => [p.years, p.yield]), dots: true },
    ];
    return { series, impacts: benchmarkImpacts(curve, spec, BENCHMARKS) };
  }, [curve, kind, sizeBps]);

  const shock = SHOCKS.find((s) => s.kind === kind) ?? SHOCKS[0];
  const name = `${sizeBps} bp ${shock.label.toLowerCase()}`;
  const worst = view.impacts.reduce((a, b) => (Math.abs(b.pctChange) > Math.abs(a.pctChange) ? b : a), view.impacts[0]);

  return (
    <Figure
      title={
        worst
          ? `A ${name} would ${worst.pctChange < 0 ? "cost" : "earn"} the ${worst.label} Treasury ${Math.abs(worst.pctChange * 100).toFixed(1)}%`
          : "What if the curve moved?"
      }
      subtitle={`${shock.description} Each Treasury starts at par, with a coupon equal to its yield today.`}
      controls={
        <>
          <SelectField label="Move" value={kind} options={SHOCKS.map((s) => ({ label: s.label, value: s.kind }))} onChange={(v) => onChange({ kind: v, sizeBps })} className="w-48" />
          <Segmented label="Size" options={SHOCK_SIZES.map((s) => ({ label: `${s} bp`, value: s as number }))} value={sizeBps} onChange={(v) => onChange({ kind, sizeBps: v })} />
        </>
      }
    >
      <div className="grid grid-cols-1 items-start gap-x-12 gap-y-8 lg:grid-cols-2">
        <LineChart
          ariaLabel={`Treasury yields by maturity today and after a ${name}`}
          exportTitle={`Treasury curve after a ${name}`}
          series={view.series}
          xType="tenor"
          yLabel="Yield (%)"
          yUnit="%"
          height={280}
        />
        <div>
          <ScrollRegion label="Benchmark Treasuries after the shock">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Treasury</th>
                  <th scope="col">Yield today</th>
                  <th scope="col">Shift</th>
                  <th scope="col">Yield after</th>
                  <th scope="col">Price change</th>
                </tr>
              </thead>
              <tbody>
                {view.impacts.map((b) => (
                  <tr key={b.label}>
                    <th scope="row">{b.label}</th>
                    <td>{b.yieldBefore.toFixed(2)}%</td>
                    <td>{signedBps(b.shiftBps)}</td>
                    <td>{b.yieldAfter.toFixed(2)}%</td>
                    <td className={b.pctChange >= 0 ? "text-pos" : "text-neg"}>{signedPct(b.pctChange)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </ScrollRegion>
          <div className="mt-2 flex flex-wrap items-start justify-between gap-x-6">
            <p className="max-w-[44ch] text-sm text-muted">The same move costs a long bond far more than a short one, because more of its cash arrives later.</p>
            <ExportButtons
              title={`Benchmark Treasuries after a ${name}`}
              csv={() => ({
                columns: ["Treasury", "Yield today (%)", "Shift (bps)", "Yield after (%)", "Price change (%)", "Duration + convexity estimate (%)"],
                rows: view.impacts.map((b) => [b.label, b.yieldBefore, b.shiftBps, b.yieldAfter, b.pctChange * 100, b.approxPctChange * 100]),
              })}
            />
          </div>
        </div>
      </div>
    </Figure>
  );
}
