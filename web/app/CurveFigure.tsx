"use client";
import { useMemo, useState } from "react";
import { Figure } from "@/components/ui/Figure";
import { RangeField } from "@/components/ui/fields";
import { LineChart, type Series } from "@/components/charts/LineChart";
import { CHANGED, PRIMARY, REFERENCE } from "@/lib/chartColors";
import { curveMove } from "@/lib/curveMoves";
import { benchmarkImpacts } from "@/lib/curveShocks";
import { dayLabel } from "@/lib/dates";
import { signedPct } from "@/lib/format";
import type { MarketSnapshot } from "@/lib/snapshot";
import { TREASURY_SOURCE } from "@/lib/sources";
import type { CurvePoint } from "@/lib/types";

const BONDS = [
  { label: "2Y", name: "2-year note" },
  { label: "10Y", name: "10-year note" },
  { label: "30Y", name: "30-year bond" },
];
const points = (curve: CurvePoint[], shift = 0) => curve.map((p) => [p.years, p.yield + shift / 100] as [number, number]);

/** Home's opening figure: today's curve against a year ago, and a slider that shifts it and
 *  reprices three Treasuries on the spot. */
export function CurveFigure({ snap }: { snap: Pick<MarketSnapshot, "date" | "curve" | "yearAgo"> }) {
  const [shift, setShift] = useState(50);
  const series = useMemo(() => {
    const out: Series[] = [{ id: "today", label: dayLabel(snap.date), color: PRIMARY, points: points(snap.curve), dots: true }];
    if (shift !== 0) out.push({ id: "shifted", label: "With your change", color: CHANGED, dash: true, points: points(snap.curve, shift) });
    if (snap.yearAgo) out.push({ id: "year-ago", label: dayLabel(snap.yearAgo.date), color: REFERENCE, points: points(snap.yearAgo.curve) });
    return out;
  }, [snap, shift]);
  const impacts = useMemo(() => {
    const byLabel = new Map(benchmarkImpacts(snap.curve, { kind: "parallel-up", sizeBps: shift }, BONDS.map((b) => b.label)).map((i) => [i.label, i]));
    return BONDS.flatMap((b) => {
      const i = byLabel.get(b.label);
      return i ? [{ ...b, yield: i.yieldBefore, change: i.pctChange }] : [];
    });
  }, [snap, shift]);

  const move = snap.yearAgo ? curveMove(snap.curve, snap.yearAgo.curve).headline : null;
  const title = !move ? "The Treasury yield curve" : /(steeper|flatter)$/.test(move) ? `${move} than a year ago` : `${move} since a year ago`;

  return (
    <Figure title={title} subtitle="What the U.S. government pays to borrow, by how long it borrows for.">
      <div className="grid grid-cols-1 gap-x-12 gap-y-8 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <LineChart
          ariaLabel={`Treasury yields by maturity on ${dayLabel(snap.date)}${snap.yearAgo ? ` and ${dayLabel(snap.yearAgo.date)}` : ""}`}
          exportTitle={`Treasury yield curve ${snap.date}`}
          series={series}
          xType="tenor"
          yLabel="Yield (%)"
          yUnit="%"
          height={340}
          source={TREASURY_SOURCE}
        />
        <div className="self-start rounded-lg bg-panel p-4 sm:p-5">
          <h3 className="text-lg">What would a change in rates do?</h3>
          <RangeField
            className="mt-4"
            label="Move every yield by"
            min={-200}
            max={200}
            step={10}
            value={shift}
            format={(v) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${(Math.abs(v) / 100).toFixed(1)} points`}
            onChange={setShift}
          />
          <table className="data-table mt-3">
            <caption className="sr-only">Price change of three Treasuries after the move</caption>
            <thead>
              <tr>
                <th scope="col">Treasury</th>
                <th scope="col" className="max-[23rem]:hidden">Yield</th>
                <th scope="col">Price change</th>
              </tr>
            </thead>
            <tbody aria-live="polite">
              {impacts.map((b) => (
                <tr key={b.label}>
                  <th scope="row">{b.name}</th>
                  <td className="max-[23rem]:hidden">{b.yield.toFixed(2)}%</td>
                  <td className={`text-base font-semibold ${shift === 0 ? "text-muted" : b.change >= 0 ? "text-pos" : "text-neg"}`}>{shift === 0 ? "0.00%" : signedPct(b.change)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-4 text-sm text-muted">When yields rise, existing bonds pay less than new ones, so their prices fall. The longer the bond, the bigger the fall.</p>
        </div>
      </div>
    </Figure>
  );
}
