import { ScrollRegion } from "@/components/ui/ScrollRegion";
import type { ScenarioRow } from "@/lib/finance";
import { money, money0, signedPct } from "@/lib/format";

const signedDollars = (v: number) => `${v >= 0 ? "+" : "−"}$${money0(Math.abs(v))}`;

/** What a parallel shift in yields does: exact reprice next to the duration + convexity estimate. */
export function ScenarioTable({ rows, valueLabel, label, per100 }: { rows: ScenarioRow[]; valueLabel: string; label: string; per100?: number }) {
  return (
    <ScrollRegion label={label}>
      <table className="data-table">
        <thead>
          <tr>
            <th scope="col">Yields move</th>
            <th scope="col">{valueLabel}</th>
            <th scope="col">Change</th>
            <th scope="col">Percent</th>
            <th scope="col">Estimate</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const base = r.shiftBps === 0;
            const tone = base ? "text-muted" : r.dollarChange >= 0 ? "text-pos" : "text-neg";
            return (
              <tr key={r.shiftBps} className={base ? "bg-panel" : undefined}>
                <th scope="row">{base ? "No change" : `${r.shiftBps > 0 ? "+" : "−"}${Math.abs(r.shiftBps)} bps`}</th>
                <td>{per100 ? money(r.newPrice * per100) : `$${money0(r.newPrice)}`}</td>
                <td className={tone}>{base ? "–" : per100 ? `${r.dollarChange >= 0 ? "+" : "−"}${money(Math.abs(r.dollarChange * per100))}` : signedDollars(r.dollarChange)}</td>
                <td className={tone}>{base ? "–" : signedPct(r.pctChange)}</td>
                <td>{base ? "–" : signedPct(r.approxPctChange)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </ScrollRegion>
  );
}
