import Link from "next/link";
import { Figure } from "@/components/ui/Figure";
import { ScrollRegion } from "@/components/ui/ScrollRegion";
import { button } from "@/components/ui/button";
import { dayLabel, shiftMonths } from "@/lib/dates";
import { signedBps } from "@/lib/format";
import { homeAnswers } from "@/lib/homeAnswers";
import { AUTHOR, SOURCE_URL, TREASURY_URL } from "@/lib/site";
import { marketSnapshot, type KeyRate } from "@/lib/snapshot";
import { TOOLS } from "@/lib/tools";
import { fetchTreasuryYear } from "@/lib/treasury";
import { CurveFigure } from "./CurveFigure";
import { PrefetchSignal } from "./PrefetchSignal";

// ISR: serve the page statically and refresh it hourly (the Treasury feed itself is cached hourly
// in fetchTreasuryYear). force-dynamic blocked TTFB on an upstream XML fetch for every visitor.
export const revalidate = 3600;

/** This year's and last year's curves (each cached hourly): enough for "a year ago" in January
 *  too. Either year failing still leaves a page from the other. */
async function getData() {
  const year = new Date().getUTCFullYear();
  const [prev, cur] = await Promise.allSettled([fetchTreasuryYear(year - 1), fetchTreasuryYear(year)]);
  const rows = [prev, cur].flatMap((r) => (r.status === "fulfilled" ? r.value : []));
  const snap = marketSnapshot(rows);
  if (!snap) return null;
  const since = shiftMonths(snap.date, -12);
  return { snap, answers: homeAnswers(snap, rows.filter((r) => r.date >= since)) };
}

const FACTS = [
  {
    title: "The bond math is written from scratch and tested",
    text: "Pricing, duration, key-rate risk, the zero-curve bootstrap, carry and PCA are plain TypeScript functions with unit tests, ported from an earlier Python version and checked against the textbook formulas.",
    link: { label: "Read the formulas", href: "/about" },
  },
  {
    title: "The charts are too",
    text: "React draws every chart as SVG, with D3 for scales and line paths. You can read values with the arrow keys and download any chart as CSV or PNG.",
    link: { label: "See the components", href: "/styleguide" },
  },
  {
    title: "Every view is a link",
    text: "Inputs live in the URL, so a bond, a portfolio or a rate scenario can be shared or bookmarked as it stands.",
    link: { label: "Open a 30-year bond at a 3% coupon", href: "/pricing?coupon=3&yield=5&years=30" },
  },
  {
    title: "Each change is checked before it ships",
    text: "Unit tests, browser tests and an accessibility scan run on every push.",
    link: { label: "Browse the source", href: SOURCE_URL },
  },
];

export default async function Home() {
  const data = await getData().catch(() => null);
  return (
    <div className="space-y-14 sm:space-y-16">
      <PrefetchSignal />
      <header className="max-w-[46rem]">
        <h1 className="text-4xl sm:text-5xl">See what the Treasury curve is doing, and what it does to a bond</h1>
        <p className="mt-5 text-lg text-muted">
          BondViz takes the yields the{" "}
          <a href={TREASURY_URL} target="_blank" rel="noreferrer" className="link">
            U.S. Treasury
          </a>{" "}
          publishes each day and works out what they mean for prices, returns and risk. Designed and built by{" "}
          <a href={AUTHOR.url} className="link">
            {AUTHOR.name}
          </a>
          .
        </p>
      </header>

      {data ? (
        <>
          <CurveFigure snap={data.snap} />
          <KeyRates rates={data.snap.keyRates} date={data.snap.date} />
        </>
      ) : (
        <p className="rounded-lg bg-panel px-5 py-4 text-muted">Today’s Treasury yields couldn’t be loaded. The tools below will try again when you open them.</p>
      )}

      <section aria-labelledby="questions" className="border-t border-line-strong pt-4">
        <h2 id="questions" className="text-xl sm:text-2xl">
          Questions you can answer here
        </h2>
        <ul className="mt-6 grid grid-cols-1 gap-x-12 gap-y-8 md:grid-cols-2">
          {TOOLS.map((t) => (
            <li key={t.href}>
              <h3 className="text-lg">
                <Link href={t.href} className="link">
                  {t.question}
                </Link>
              </h3>
              <p className="mt-1.5 max-w-[58ch] text-muted">{data?.answers[t.href] ?? t.description}</p>
            </li>
          ))}
        </ul>
      </section>

      <section aria-labelledby="built" className="border-t border-line-strong pt-4">
        <h2 id="built" className="text-xl sm:text-2xl">
          How it’s built
        </h2>
        <ul className="mt-6 grid grid-cols-1 gap-x-12 gap-y-8 md:grid-cols-2">
          {FACTS.map((f) => (
            <li key={f.title}>
              <h3 className="text-lg">{f.title}</h3>
              <p className="mt-1.5 max-w-[58ch] text-muted">{f.text}</p>
              <FactLink {...f.link} />
            </li>
          ))}
        </ul>
        <div className="mt-10 flex flex-wrap gap-2">
          <Link href="/about" className={button("primary")}>
            How the numbers are worked out
          </Link>
          <a href={SOURCE_URL} target="_blank" rel="noreferrer" className={button("secondary")}>
            Source on GitHub
          </a>
        </div>
      </section>
    </div>
  );
}

function FactLink({ label, href }: { label: string; href: string }) {
  const className = "link mt-2 inline-block";
  return href.startsWith("http") ? (
    <a href={href} target="_blank" rel="noreferrer" className={className}>
      {label}
    </a>
  ) : (
    <Link href={href} className={className}>
      {label}
    </Link>
  );
}

const change = (bps: number | null) => (bps === null ? "–" : signedBps(bps).replace(/^\+0 bps$/, "0 bps"));

function KeyRates({ rates, date }: { rates: KeyRate[]; date: string }) {
  const ten = rates.find((r) => r.label === "10-year");
  const year = ten?.year == null ? null : Math.round(ten.year);
  const title = !ten
    ? "Key rates"
    : year === null || year === 0
      ? `The 10-year Treasury yields ${ten.value.toFixed(2)}%`
      : `The 10-year Treasury yields ${ten.value.toFixed(2)}%, ${year > 0 ? "up" : "down"} ${Math.abs(year)} bps in a year`;
  return (
    <Figure title={title} subtitle={`Closing yields on ${dayLabel(date)} and how they’ve changed. One basis point (bp) is 0.01%.`}>
      <ScrollRegion label="Key Treasury rates">
        <table className="data-table">
          <thead>
            <tr>
              <th scope="col">Rate</th>
              <th scope="col">Latest</th>
              <th scope="col">1 day</th>
              <th scope="col">1 month</th>
              <th scope="col">1 year</th>
            </tr>
          </thead>
          <tbody>
            {rates.map((r) => (
              <tr key={r.label}>
                <th scope="row">
                  {r.label}
                  {r.about && <span className="ml-2 hidden font-normal text-muted sm:inline">{r.about}</span>}
                </th>
                <td className="font-semibold">{r.kind === "yield" ? `${r.value.toFixed(2)}%` : change(r.value)}</td>
                <td>{change(r.day)}</td>
                <td>{change(r.month)}</td>
                <td>{change(r.year)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </ScrollRegion>
    </Figure>
  );
}
