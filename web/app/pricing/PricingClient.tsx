"use client";
import { useMemo } from "react";
import { Figure } from "@/components/ui/Figure";
import { PageHeader } from "@/components/ui/PageHeader";
import { CopyLinkButton } from "@/components/ui/CopyLinkButton";
import { button } from "@/components/ui/button";
import { ExportButtons } from "@/components/ui/ExportButtons";
import { COUPONS_A_YEAR, DateField, NumberField, RangeField, SelectField } from "@/components/ui/fields";
import { MultiSelect, Segmented } from "@/components/ui/Segmented";
import { Stat, Stats } from "@/components/ui/Stat";
import { KeyRateRisk } from "@/components/KeyRateRisk";
import { ScenarioTable } from "@/components/ScenarioTable";
import { CategoryBarChart } from "@/components/charts/CategoryBarChart";
import { LineChart, type Series } from "@/components/charts/LineChart";
import { useTreasuryRows } from "@/components/useTreasuryRows";
import { useUrlState } from "@/components/useUrlState";
import { PRIMARY, REFERENCE, SERIES } from "@/lib/chartColors";
import { dayLabel, localIsoDate, monthYear } from "@/lib/dates";
import {
  bondAnalytics,
  bondKeyRates,
  currentYield,
  curveYieldAt,
  discountedCashflows,
  fromContinuous,
  horizonReturn,
  priceYieldCurve,
  rowToCurve,
  scenarioShift,
  solveYield,
  symmetricShifts,
  type BondParams,
  type BondTerms,
  type DiscountedCashflow,
  type YieldConvention,
} from "@/lib/finance";
import { money, money0, signedPct, ticks32 } from "@/lib/format";
import { accruedInterest, addDays, couponSchedule, daysBetween, nextBusinessDay, typicalMaturity, type DayCount } from "@/lib/settlement";
import { isoDate, num, numSet, oneOf, type Schema } from "@/lib/urlState";

type Term = "years" | "dates";
const TERMS: { label: string; value: Term }[] = [
  { label: "Years", value: "years" },
  { label: "Exact dates", value: "dates" },
];
const DAY_COUNTS: { label: string; value: DayCount }[] = [
  { label: "Actual/actual", value: "act/act" },
  { label: "30/360", value: "30/360" },
];
const MODE = [
  { label: "Yield", value: "price" as const },
  { label: "Price", value: "yield" as const },
];
const CONVENTIONS: { label: string; value: YieldConvention }[] = [
  { label: "Bond-equivalent (market)", value: "street" },
  { label: "Continuous", value: "continuous" },
];
const SHIFTS = [25, 50, 100, 200];

// Every input lives in the URL (only values that differ from these defaults are written), so a
// configured bond can be shared: /pricing?coupon=3&years=30&yield=4.5. An empty date means "fill in
// a sensible one" (see bondDates).
const URL_DEFAULTS = {
  face: 1000, coupon: 5, yield: 4, years: 10, freq: 2 as 1 | 2 | 4, solve: "price" as "price" | "yield",
  term: "years" as Term, settle: "", mat: "", days: "act/act" as DayCount,
  px: 100, conv: "street" as YieldConvention, shifts: [25, 50, 100], horizon: 3, hshift: 0,
};
const LIMITS = {
  face: { min: 1, max: 1e9 },
  coupon: { min: 0, max: 50 },
  yield: { min: 0, max: 50 },
  years: { min: 0.5, max: 100 },
  px: { min: 1, max: 1000 },
};
const FIRST_DATE = "1990-01-01";
const LAST_DATE = "2199-12-31";
const URL_SCHEMA: Schema<typeof URL_DEFAULTS> = {
  face: num(LIMITS.face),
  coupon: num(LIMITS.coupon),
  yield: num(LIMITS.yield),
  years: num(LIMITS.years),
  freq: oneOf([1, 2, 4] as const),
  term: oneOf<Term>(["years", "dates"]),
  settle: isoDate(FIRST_DATE, LAST_DATE),
  mat: isoDate(FIRST_DATE, LAST_DATE),
  days: oneOf<DayCount>(["act/act", "30/360"]),
  solve: oneOf(["price", "yield"] as const),
  px: num(LIMITS.px),
  conv: oneOf<YieldConvention>(["street", "continuous"]),
  shifts: numSet(SHIFTS),
  horizon: num({ min: 0.5, max: 100 }),
  hshift: num({ min: -300, max: 300 }),
};

const pct = (v: number, digits = 2) => `${(v * 100).toFixed(digits)}%`;

/** Settlement and maturity, filled in where the link has none or has them the wrong way round. */
function bondDates({ settle, mat, years }: Pick<typeof URL_DEFAULTS, "settle" | "mat" | "years">) {
  const from = settle || nextBusinessDay(localIsoDate());
  return { settle: from, mat: mat > from ? mat : typicalMaturity(from, years) };
}

/** The time between two dates to the nearest half year, to carry a bond from dates back to years. */
const halfYears = (from: string, to: string) => Math.max(0.5, Math.round((daysBetween(from, to) / 365.25) * 2) / 2);

/** Payments as bars: each one, or summed by year when there are too many to draw. */
function paymentBars(flows: DiscountedCashflow[], coupon: number, freq: number) {
  const byYear = flows.length > 40;
  const groups = new Map<number, { coupons: number; principal: number }>();
  flows.forEach((f, i) => {
    const key = byYear ? Math.ceil(f.t - 1e-9) : f.t;
    const g = groups.get(key) ?? { coupons: 0, principal: 0 };
    const isLast = i === flows.length - 1;
    const discount = f.cf > 0 ? f.pv / f.cf : 0;
    g.coupons += coupon * discount;
    if (isLast) g.principal += (f.cf - coupon) * discount;
    groups.set(key, g);
  });
  return { byYear, step: byYear ? 1 : 1 / freq, first: byYear ? 1 : flows[0].t, times: [...groups.keys()], values: [...groups.values()] };
}

export function PricingClient() {
  const [s, set, shareUrl] = useUrlState(URL_SCHEMA, URL_DEFAULTS);
  const { rows: market } = useTreasuryRows(30);
  const curve = useMemo(() => (market ? rowToCurve(market[market.length - 1]) : null), [market]);

  const m = useMemo(() => {
    const coupon = s.coupon / 100;
    const dates = s.term === "dates" ? bondDates(s) : null;
    const schedule = dates && couponSchedule(dates.settle, dates.mat, s.freq, s.days);
    // Per 100 of face value. Bonds are quoted "clean", without this; the buyer pays it on top.
    const accrued = schedule ? accruedInterest(100, coupon, s.freq, schedule) : 0;
    const terms: BondTerms = { face: 100, coupon, years: s.years, times: schedule?.times, freq: s.freq, convention: s.conv };
    const y = s.solve === "price" ? s.yield / 100 : solveYield(terms, s.px + accrued);
    const bond: BondParams = { ...terms, face: s.face, yield_: y };
    const a = bondAnalytics(bond);
    const per100 = 100 / s.face;
    const fullPrice = a.price * per100;
    const price = fullPrice - accrued;
    const maturity = a.times[a.times.length - 1];

    // Price against yield, 3 points either side, with the straight line duration draws.
    const yields = Array.from({ length: 61 }, (_, i) => y - 0.03 + i * 0.001).filter((v) => v > -0.01);
    const actual = priceYieldCurve(terms, yields);
    const lines: Series[] = [
      { id: "price", label: "Price", color: PRIMARY, points: actual.map((p) => [p.yield * 100, p.price - accrued]) },
      { id: "duration", label: "Estimate from duration alone", color: REFERENCE, dash: true, points: yields.map((v) => [v * 100, fullPrice * (1 - a.duration * (v - y)) - accrued]) },
    ];

    const payments = paymentBars(discountedCashflows(a.cashflows, a.times, a.continuousYield).map((f) => ({ ...f, cf: f.cf * per100, pv: f.pv * per100 })), (coupon * 100) / s.freq, s.freq);
    // The slider moves in half years, so a bond with an odd maturity is held up to the last of them.
    const longest = schedule ? Math.floor(maturity * 2) / 2 : maturity;
    const horizon = Math.min(s.horizon, longest);
    const [down, up] = scenarioShift(bond, [-100, 100]);
    return {
      up, down, y, a, dates, schedule, accrued, price, fullPrice, per100, maturity, lines, horizon, longest,
      payments, byMonth: schedule && !payments.byYear ? schedule.dates.map(monthYear) : null,
      krds: bondKeyRates(bond),
      rows: scenarioShift(bond, symmetricShifts(s.shifts)).map((r) => ({ ...r, newPrice: r.newPrice - accrued / per100 })),
      hold: horizonReturn(bond, horizon, s.hshift, { reinvest: true }),
      currentYield: currentYield(100, coupon, price),
    };
  }, [s]);

  const marketYield = curve?.length ? Math.round(curveYieldAt(curve, m.maturity) * 100) / 100 : null;
  const setTerm = (term: Term) => {
    if (term === "years") return set({ term, ...(m.dates && { years: halfYears(m.dates.settle, m.dates.mat) }) });
    // Dates entered before come back, unless the years have since been changed.
    const { settle, mat } = bondDates(s);
    set({ term, settle, mat: halfYears(settle, mat) === s.years ? mat : typicalMaturity(settle, s.years) });
  };

  const gap = m.price - 100;
  // The yield to hold the coupon against: both compounded once per coupon period.
  const parYield = s.conv === "street" ? m.y : fromContinuous(m.y, s.freq);
  const atPar = Math.abs(gap) < 0.005 || Math.abs(s.coupon / 100 - parYield) < 5e-5;
  const why = atPar
    ? // Between coupons, such a bond is quoted a touch under 100.
      `It trades at ${m.accrued > 0 ? "about " : ""}par, because its coupon equals the yield.`
    : `It trades ${gap > 0 ? "above" : "below"} par, because its ${s.coupon}% coupon is ${gap > 0 ? "higher" : "lower"} than the ${pct(parYield)} ${s.conv === "street" ? "" : "bond-equivalent "}yield.`;
  const couponShare = m.payments.values.reduce((a, v) => a + v.coupons, 0) / m.fullPrice;
  const annual = m.hold.annualizedReturn;

  return (
    <div className="space-y-14">
      <PageHeader title="Bond pricing" method="pricing" actions={<CopyLinkButton getUrl={shareUrl} />}>
        Price a fixed-coupon bond and see how much it would gain or lose if yields moved. Change any input and every figure below updates.
      </PageHeader>

      <div className="grid grid-cols-1 items-start gap-x-12 gap-y-10 lg:grid-cols-[22rem_1fr]">
        <section aria-label="Bond terms" className="space-y-5 rounded-lg bg-panel p-5">
          <Segmented label="Set the maturity in" options={TERMS} value={s.term} onChange={setTerm} />
          <div className="grid grid-cols-2 gap-4">
            <NumberField label="Coupon" unit="%" step={0.125} {...LIMITS.coupon} value={s.coupon} onChange={(coupon) => set({ coupon })} />
            {m.dates ? (
              <>
                <SelectField label="Coupons a year" options={COUPONS_A_YEAR} value={s.freq} onChange={(freq) => set({ freq })} />
                {/* A full date needs a whole row on a phone. */}
                <DateField className="max-sm:col-span-2" label="Settlement" min={FIRST_DATE} max={addDays(m.dates.mat, -1)} value={m.dates.settle} onChange={(settle) => set({ settle })} error="Enter a date before maturity." />
                <DateField className="max-sm:col-span-2" label="Maturity" min={addDays(m.dates.settle, 1)} max={LAST_DATE} value={m.dates.mat} onChange={(mat) => set({ mat })} error="Enter a date after settlement." />
                <NumberField className="max-[360px]:col-span-2" label="Face value" unit="$" step={1000} {...LIMITS.face} value={s.face} onChange={(face) => set({ face })} />
                <SelectField className="max-[360px]:col-span-2" label="Day count" options={DAY_COUNTS} value={s.days} onChange={(days) => set({ days })} />
              </>
            ) : (
              <>
                <NumberField label="Maturity" unit="years" step={0.5} {...LIMITS.years} value={s.years} onChange={(years) => set({ years })} />
                <NumberField label="Face value" unit="$" step={1000} {...LIMITS.face} value={s.face} onChange={(face) => set({ face })} />
                <SelectField label="Coupons a year" options={COUPONS_A_YEAR} value={s.freq} onChange={(freq) => set({ freq })} />
              </>
            )}
          </div>
          {!m.dates && Math.abs(m.maturity - s.years) > 1e-9 && <p className="text-sm text-muted">Priced as {m.maturity} years: maturities are rounded to a whole number of coupon periods.</p>}
          <Segmented label="Start from a known" options={MODE} value={s.solve} onChange={(solve) => set({ solve })} />
          {s.solve === "price" ? (
            <div>
              <NumberField label="Yield to maturity" unit="%" step={0.05} {...LIMITS.yield} value={s.yield} onChange={(v) => set({ yield: v })} />
              {/* Reserves its line while the curve loads. */}
              <div className="mt-2 min-h-9 pointer-coarse:min-h-11">
                {marketYield !== null && marketYield !== s.yield && (
                  <button type="button" className={button("inline")} onClick={() => set({ yield: marketYield })}>
                    Use today’s Treasury yield, {marketYield.toFixed(2)}%
                  </button>
                )}
              </div>
            </div>
          ) : (
            <NumberField label={m.dates ? "Clean price per 100 of face value" : "Price per 100 of face value"} step={0.25} {...LIMITS.px} value={s.px} onChange={(px) => set({ px })} hint={<>The yield that matches this price is {pct(m.y, 3)}.</>} />
          )}
          <SelectField label="Yield quoted as" options={CONVENTIONS} value={s.conv} onChange={(conv) => set({ conv })} />
        </section>

        <Figure
          title={
            s.solve === "yield"
              ? `At a price of ${money(s.px)}, this bond yields ${pct(m.y)}`
              : m.accrued > 0
                ? `This bond is quoted at ${money(m.price)} and costs ${money(m.fullPrice)} with accrued interest`
                : `This bond is worth ${money(m.price)} per 100 of face value`
          }
          subtitle={why}
        >
          <Stats className="sm:grid-cols-3!">
            <Stat label={m.schedule ? "Clean price" : "Price"} value={money(m.price)} sub={`${ticks32(m.price)} in 32nds`} />
            {m.schedule && <Stat label="Accrued interest" value={money(m.accrued)} sub={`${m.schedule.accruedDays} of ${m.schedule.periodDays} days`} />}
            {m.schedule && <Stat label="Full price" value={money(m.fullPrice)} sub="clean price + accrued" />}
            <Stat label="Value" value={`$${money0(m.a.price)}`} sub={`for $${money0(s.face)} face`} />
            <Stat label="Duration" value={m.a.duration.toFixed(2)} sub="modified, in years" />
            <Stat label="DV01" value={`$${money(m.a.dv01)}`} sub="per basis point" />
            <Stat label="Convexity" value={m.a.convexity.toFixed(1)} sub="years squared" />
            <Stat label="Current yield" value={pct(m.currentYield)} sub={m.schedule ? "coupon ÷ clean price" : "coupon ÷ price"} />
            {m.schedule && <Stat label="Payments left" value={String(m.schedule.dates.length)} sub={`next on ${dayLabel(m.schedule.dates[0])}`} />}
          </Stats>
          <p className="mt-6 max-w-[68ch] text-sm text-muted">
            Duration is the percentage lost when yields rise by one point, before convexity softens it. DV01 is the same risk in dollars: what one basis point,
            0.01%, costs on ${money0(s.face)} of this bond.{" "}
            {m.schedule
              ? "Bonds are quoted without the interest earned since the last coupon. The buyer pays that to the seller on top, and gets it back with the next coupon."
              : "This assumes you buy on a coupon date; switch to exact dates to include accrued interest."}
          </p>
        </Figure>
      </div>

      <Figure
        title={`A one-point rise in yields costs ${pct(-m.up.pctChange, 1)}, a one-point fall gains ${pct(m.down.pctChange, 1)}`}
        subtitle={`${m.schedule ? "Clean price" : "Price"} per 100 of face value. The gap between the curve and the dashed line is convexity: gains are larger, and losses smaller, than duration alone suggests.`}
      >
        <div className="grid grid-cols-1 items-start gap-x-12 gap-y-8 lg:grid-cols-2">
          <LineChart
            ariaLabel="Bond price against yield, with the straight-line duration estimate"
            exportTitle="Bond price against yield"
            series={m.lines}
            xLabel="Yield (%)"
            yLabel={m.schedule ? "Clean price per 100" : "Price per 100"}
            formatX={(v) => `${+v.toFixed(2)}%`}
            formatValue={(v) => v.toFixed(2)}
            marker={{ x: m.y * 100, y: m.price, label: money(m.price) }}
            height={340}
          />
          <div>
            <MultiSelect label="Compare moves of" options={SHIFTS.map((v) => ({ label: `±${v} bps`, value: v }))} value={s.shifts} onChange={(shifts) => set({ shifts })} />
            <div className="mt-5">
              <ScenarioTable label="Price after a parallel move in yields" rows={m.rows} valueLabel={m.schedule ? "Clean price" : "Price"} per100={m.per100} />
            </div>
            <div className="mt-2 flex flex-wrap items-start justify-between gap-x-6 gap-y-2">
              <p className="max-w-[44ch] text-sm text-muted">Estimate uses duration and convexity; the other columns reprice every payment.{m.accrued > 0 && " Percentages are of the full price."}</p>
              <ExportButtons
                title="Bond scenarios"
                csv={() => ({
                  columns: ["Shift (bps)", "New yield (%)", m.schedule ? "Clean price per 100" : "Price per 100", "Change per 100", "Change (%)", "Duration + convexity estimate (%)"],
                  rows: m.rows.map((r) => [r.shiftBps, r.newYield * 100, r.newPrice * m.per100, r.dollarChange * m.per100, r.pctChange * 100, r.approxPctChange * 100]),
                })}
              />
            </div>
          </div>
        </div>
      </Figure>

      <div className="grid grid-cols-1 gap-x-12 gap-y-14 lg:grid-cols-2">
        <Figure
          title={`${Math.round((1 - couponShare) * 100)}% of the value is the final repayment`}
          subtitle={`Present value of each ${m.payments.byYear ? "year’s payments" : "payment"}, per 100 of face value. The dashed line is Macaulay duration, the average wait for the money.`}
        >
          <CategoryBarChart
            ariaLabel="Present value of the bond’s coupons and principal by payment date"
            exportTitle="Present value of payments"
            categoryLabel={m.byMonth ? "Paid in" : "Years from now"}
            yLabel="Present value"
            categories={m.byMonth ?? m.payments.times.map((t) => String(+t.toFixed(2)))}
            series={[
              { id: "coupons", label: "Coupons", color: SERIES[0], values: m.payments.values.map((v) => v.coupons) },
              { id: "principal", label: "Principal", color: SERIES[1], values: m.payments.values.map((v) => v.principal || null) },
            ]}
            formatY={(v) => (Number.isInteger(v) ? String(v) : v.toFixed(2))}
            reference={{ at: (m.a.macaulay - m.payments.first) / m.payments.step, label: `${m.a.macaulay.toFixed(1)} years` }}
            height={302}
            source={m.byMonth ? "Payment date" : "Years from now"}
          />
        </Figure>
        <KeyRateRisk krds={m.krds} subject="this bond" />
      </div>

      {/* A bond with under half a year left has nothing to compare: it's simply held to the end. */}
      {m.longest >= 0.5 && (
        <Figure
          title={`Held for ${yearsText(m.horizon)}${s.hshift === 0 ? " with yields unchanged" : ` with yields ${Math.abs(s.hshift)} bps ${s.hshift > 0 ? "higher" : "lower"} at the end`}, it returns ${pct(annual)} a year`}
          subtitle={
            s.hshift === 0
              ? "With no change in yields, the return is the yield you bought at. Move the slider to see what a different ending does."
              : "Coupons are reinvested at the starting yield; the bond is then sold at the new one."
          }
        >
          <div className="grid grid-cols-1 items-start gap-x-12 gap-y-8 lg:grid-cols-2">
            <div className="space-y-6">
              <RangeField label="Hold for" min={0.5} max={m.longest} step={0.5} value={m.horizon} format={yearsText} onChange={(horizon) => set({ horizon })} />
              <RangeField
                label="Yields at the end"
                min={-300}
                max={300}
                step={25}
                value={s.hshift}
                format={(v) => (v === 0 ? "Unchanged" : `${v > 0 ? "+" : "−"}${Math.abs(v)} bps`)}
                onChange={(hshift) => set({ hshift })}
              />
            </div>
            <table className="data-table">
              <caption className="sr-only">Holding-period return, per 100 of face value</caption>
              <tbody>
                {[
                  [m.accrued > 0 ? "Paid, with accrued interest" : "Paid", money(m.fullPrice)],
                  [m.horizon >= m.maturity - 1e-9 ? "Coupons and principal received" : "Coupons received", money(m.hold.couponIncome * m.per100)],
                  ["Interest on coupons", money(m.hold.reinvestmentIncome * m.per100)],
                  ["Bond value at the end", money(m.hold.bondValue * m.per100)],
                ].map(([k, v]) => (
                  <tr key={k}>
                    <th scope="row" className="font-normal!">
                      {k}
                    </th>
                    <td>{v}</td>
                  </tr>
                ))}
                <tr>
                  <th scope="row">Total return</th>
                  <td className={`font-semibold ${m.hold.totalReturn >= 0 ? "text-pos" : "text-neg"}`}>{signedPct(m.hold.totalReturn)}</td>
                </tr>
                <tr>
                  <th scope="row">Return per year</th>
                  <td className={`font-semibold ${annual >= 0 ? "text-pos" : "text-neg"}`}>{signedPct(annual)}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </Figure>
      )}
    </div>
  );
}

const yearsText = (v: number) => `${v} ${v === 1 ? "year" : "years"}`;
