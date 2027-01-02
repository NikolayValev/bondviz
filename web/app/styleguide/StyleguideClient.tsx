"use client";
// Every token, primitive and chart in one place, drawn by the live components, so an edit to
// app/globals.css or components/ shows up here at once. Sample data only.
import { useState } from "react";
import { Figure } from "@/components/ui/Figure";
import { LoadError } from "@/components/ui/LoadError";
import { MultiSelect, Segmented } from "@/components/ui/Segmented";
import { COUPONS_A_YEAR, DateField, NumberField, RangeField, SelectField } from "@/components/ui/fields";
import { Skeleton } from "@/components/ui/Skeleton";
import { Stat, Stats } from "@/components/ui/Stat";
import { button } from "@/components/ui/button";
import { CategoryBarChart } from "@/components/charts/CategoryBarChart";
import { Heatmap } from "@/components/charts/Heatmap";
import { LineChart, type Series } from "@/components/charts/LineChart";
import { SpreadHistoryChart } from "@/components/charts/SpreadHistoryChart";
import { CHANGED, PRIMARY, REFERENCE, SERIES } from "@/lib/chartColors";
import { NBER_RECESSIONS, type SpreadPoint } from "@/lib/signal";

const TOKENS: { title: string; note: string; tokens: [string, string][] }[] = [
  { title: "Surfaces", note: "Three steps, all leaning toward the same blue-gray.", tokens: [["Page", "--bg"], ["Panel", "--panel"], ["Raised", "--raised"], ["Accent tint", "--accent-tint"]] },
  { title: "Lines and text", note: "Text is at least 4.5:1 on every surface; control edges at least 3:1.", tokens: [["Line", "--line"], ["Strong line", "--line-strong"], ["Control edge", "--control"], ["Text", "--text"], ["Muted", "--muted"], ["Faint", "--faint"]] },
  { title: "Meaning", note: "Blue is for links and controls. Green and red only ever mean gain and loss.", tokens: [["Accent", "--accent"], ["Gain", "--pos"], ["Loss", "--neg"], ["Warning", "--warn"]] },
  { title: "Chart series", note: "Used in this order, and checked for color-blind readers in both themes. Gray is the “before” line.", tokens: [["1", "--series-1"], ["2", "--series-2"], ["3", "--series-3"], ["4", "--series-4"], ["5", "--series-5"], ["6", "--series-6"], ["Before", "--series-ref"]] },
];

const T = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30];
const line = (ys: number[]) => T.map((t, i) => [t, ys[i]] as [number, number]);
const CURVES: Series[] = [
  { id: "a", label: "Now", color: PRIMARY, points: line([4.4, 4.4, 4.5, 4.6, 4.6, 4.7, 4.8, 5.0, 5.4, 5.4]), dots: true },
  { id: "b", label: "After a shock", color: CHANGED, dash: true, points: line([4.5, 4.5, 4.6, 4.8, 4.9, 5.0, 5.2, 5.4, 5.8, 5.9]) },
  { id: "c", label: "Before", color: REFERENCE, points: line([3.7, 3.6, 3.6, 3.5, 3.6, 3.7, 3.9, 4.1, 4.8, 4.8]) },
];
const HEAT = Array.from({ length: 40 }, (_, i) => T.map((_, j) => 3.4 + j * 0.12 + Math.sin(i / 8) * 0.5 + i * 0.012));
const HEAT_DATES = Array.from({ length: 40 }, (_, i) => new Date(Date.UTC(2026, 0, 2 + i * 7)).toISOString().slice(0, 10));
const SPREADS: SpreadPoint[] = Array.from({ length: 240 }, (_, i) => ({
  date: new Date(Date.UTC(2000, i, 1)).toISOString().slice(0, 10),
  s10y3m: 1.4 + 1.7 * Math.sin(i / 14),
  s2s10s: 1 + 1.1 * Math.sin(i / 14 + 0.3),
}));

export function StyleguideClient() {
  const [period, setPeriod] = useState("1Y");
  const [shifts, setShifts] = useState([25, 100]);
  const [date, setDate] = useState("2026-11-15");
  const [rate, setRate] = useState(4.5);
  const [move, setMove] = useState(50);
  const [freq, setFreq] = useState<1 | 2 | 4>(2);

  return (
    <div className="space-y-14">
      <header className="max-w-[44rem]">
        <h1 className="text-3xl sm:text-4xl">Design system</h1>
        <p className="mt-3 text-base text-muted sm:text-lg">
          The colors, controls and charts the site is made of, drawn by the same components the pages use. The numbers here are samples. Use the button at the top right to switch between
          light and dark.
        </p>
      </header>

      <Figure title="Color">
        <div className="grid grid-cols-1 gap-x-12 gap-y-8 md:grid-cols-2">
          {TOKENS.map((g) => (
            <div key={g.title}>
              <h3 className="text-lg">{g.title}</h3>
              <p className="mt-1 text-sm text-muted">{g.note}</p>
              <ul className="mt-3 grid grid-cols-[repeat(auto-fill,minmax(7rem,1fr))] gap-3">
                {g.tokens.map(([name, token]) => (
                  <li key={token} className="text-sm">
                    <div className="h-12 rounded-md border border-line" style={{ background: `var(${token})` }} />
                    <div className="mt-1.5">{name}</div>
                    <code className="text-faint">{token}</code>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </Figure>

      <Figure title="Type" subtitle="One family, Public Sans, for everything. Tables use its tabular figures so digits line up.">
        <div className="space-y-4">
          <p className="text-4xl font-[650] tracking-tight">Page title</p>
          <p className="text-2xl font-[650] tracking-tight">Figure title: it says what the data shows</p>
          <p className="max-w-[68ch]">Body text is 16 pixels, with lines no longer than 68 characters.</p>
          <p className="text-sm text-muted">Captions, labels and tables are 14 pixels.</p>
          <p className="tabular-nums">1,234.56 / 7,890.12 / 108-05+</p>
        </div>
      </Figure>

      <Figure title="Controls" subtitle="Native inputs underneath, so the keyboard and screen readers work as people expect.">
        <div className="space-y-8">
          <div className="flex flex-wrap gap-2">
            <button type="button" className={button("primary")}>
              Primary
            </button>
            <button type="button" className={button("secondary")}>
              Secondary
            </button>
            <button type="button" className={button("quiet")}>
              Quiet
            </button>
            <button type="button" disabled className={button("secondary")}>
              Disabled
            </button>
          </div>
          <div className="flex flex-wrap items-end gap-x-8 gap-y-6">
            <Segmented label="Pick one" options={["3M", "6M", "1Y"].map((v) => ({ label: v, value: v }))} value={period} onChange={setPeriod} />
            <MultiSelect label="Pick any" options={[25, 50, 100].map((v) => ({ label: `±${v} bps`, value: v }))} value={shifts} onChange={setShifts} />
          </div>
          <div className="grid grid-cols-1 max-w-3xl gap-6 sm:grid-cols-2">
            <NumberField label="Number" unit="%" min={0} max={20} step={0.25} value={rate} onChange={setRate} hint="Try 50 to see the error." />
            <DateField label="Date" min="2026-01-01" max="2026-12-31" value={date} onChange={setDate} error="Enter a date in 2026." />
            <SelectField label="Coupons a year" options={COUPONS_A_YEAR} value={freq} onChange={setFreq} />
            <RangeField label="Slider" min={-100} max={100} step={5} value={move} format={(v) => `${v} bps`} onChange={setMove} />
          </div>
        </div>
      </Figure>

      <Figure title="Numbers and states">
        <div className="space-y-8">
          <Stats>
            <Stat label="Price" value="108.18" sub="108-05+ in 32nds" />
            <Stat label="Gain" value="+1.25%" tone="pos" />
            <Stat label="Loss" value="−0.80%" tone="neg" />
          </Stats>
          <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
            <Skeleton className="h-24" />
            <LoadError what="the sample" onRetry={() => {}} />
          </div>
        </div>
      </Figure>

      <Figure title="Line chart" subtitle="Maturities are spaced by square root, so the short end isn’t crushed. Dashes mark estimates; gray marks “before”.">
        <LineChart ariaLabel="Sample yield curves" series={CURVES} xType="tenor" yLabel="Yield (%)" yUnit="%" exportTitle="Sample curves" source="Sample data" />
      </Figure>

      <div className="grid grid-cols-1 gap-x-12 gap-y-14 lg:grid-cols-2">
        <Figure title="Stacked bars" subtitle="With a dot for the net.">
          <CategoryBarChart
            ariaLabel="Sample stacked bars with a net"
            categories={["2Y", "5Y", "10Y", "30Y"]}
            series={[
              { id: "a", label: "Income", color: SERIES[0], values: [118, 119, 125, 136] },
              { id: "b", label: "Roll-down", color: SERIES[1], values: [6, 4, 20, -10] },
              { id: "c", label: "Cost", color: REFERENCE, values: [-104, -104, -104, -104] },
            ]}
            net="Net"
            yLabel="Basis points"
          />
        </Figure>
        <Figure title="Single bars" subtitle="Values are written on the bars when there’s room.">
          <CategoryBarChart
            ariaLabel="Sample bars with values"
            categories={["2Y", "5Y", "7Y", "10Y", "20Y"]}
            series={[{ id: "a", label: "Years", color: PRIMARY, values: [0.3, 1.1, 1.9, 3.2, 0.8] }]}
            valueLabels={(v) => v.toFixed(1)}
            yLabel="Years"
          />
        </Figure>
      </div>

      <Figure title="Heatmap" subtitle="One hue from low to high.">
        <Heatmap ariaLabel="Sample heatmap" dates={HEAT_DATES} tenors={["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]} values={HEAT} unit="%" />
      </Figure>

      <Figure title="Spread history" subtitle="Shading marks the days below zero and NBER recessions.">
        <SpreadHistoryChart ariaLabel="Sample spread history" points={SPREADS} recessions={NBER_RECESSIONS} />
      </Figure>
    </div>
  );
}
