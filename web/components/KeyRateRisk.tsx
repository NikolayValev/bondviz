"use client";
import { useMemo, useState } from "react";
import { Figure } from "@/components/ui/Figure";
import { Segmented } from "@/components/ui/Segmented";
import { CategoryBarChart } from "@/components/charts/CategoryBarChart";
import { PRIMARY } from "@/lib/chartColors";
import type { KeyRateDuration } from "@/lib/finance";
import { money } from "@/lib/format";

type Unit = "krd" | "dv01";
const UNITS: { label: string; value: Unit }[] = [
  { label: "Years", value: "krd" },
  { label: "Dollars", value: "dv01" },
];

/** Rate risk split by maturity: key-rate durations (or dollar DV01s) as bars, with the sum check. */
export function KeyRateRisk({ krds, subject }: { krds: KeyRateDuration[]; subject: string }) {
  const [unit, setUnit] = useState<Unit>("krd");

  const view = useMemo(() => {
    // Drop empty buckets past the last one carrying risk (a 5Y bond has none at 7Y–30Y).
    let last = krds.length - 1;
    while (last > 0 && Math.abs(krds[last].krd) < 1e-12) last--;
    const total = krds.reduce((a, k) => a + k.krd, 0);
    const totalDv01 = krds.reduce((a, k) => a + k.dv01, 0);
    const top = krds.reduce((a, k) => (k.krd > a.krd ? k : a), krds[0]);
    return { shown: krds.slice(0, last + 1), total, totalDv01, top };
  }, [krds]);

  const inYears = unit === "krd";
  const fmt = (v: number) => (inYears ? v.toFixed(2) : `$${money(v)}`);

  return (
    <Figure
      title={`${Math.round((view.top.krd / view.total) * 100)}% of the rate risk sits at the ${view.top.label} point`}
      subtitle={`Key-rate durations: how much ${subject} would react if only that part of the curve moved.`}
      controls={<Segmented label="Show in" options={UNITS} value={unit} onChange={setUnit} />}
    >
      <CategoryBarChart
        ariaLabel={`Key-rate ${inYears ? "durations in years" : "DV01 in dollars"} of ${subject} by maturity`}
        categories={view.shown.map((k) => k.label)}
        series={[{ id: unit, label: inYears ? "Key-rate duration (years)" : "Key-rate DV01 ($)", color: PRIMARY, values: view.shown.map((k) => k[unit]) }]}
        yLabel={inYears ? "Years" : "Dollars per basis point"}
        formatY={fmt}
        valueLabels={fmt}
        exportTitle={inYears ? "Key-rate durations" : "Key-rate DV01"}
        categoryLabel="Maturity"
        height={260}
        source={`The bars add up to ${view.total.toFixed(2)} years, or $${money(view.totalDv01)} per basis point: the total duration and DV01.`}
      />
    </Figure>
  );
}
