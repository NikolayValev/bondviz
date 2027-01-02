import Link from "next/link";
import type { ReactNode } from "react";
import { AUTHOR, SOURCE_URL, TREASURY_URL, pageMetadata } from "@/lib/site";

export const metadata = pageMetadata({
  title: "Methods",
  description:
    "How BondViz works out its numbers: data sources, yield conventions, and the formulas behind pricing, the zero curve, carry, the recession signal and curve factors.",
  path: "/about",
});

const SECTIONS = [
  { id: "data", title: "Data" },
  { id: "conventions", title: "Conventions" },
  { id: "pricing", title: "Bond pricing and risk" },
  { id: "krd", title: "Key-rate durations" },
  { id: "portfolio", title: "Portfolio risk" },
  { id: "curve", title: "Zero and forward rates" },
  { id: "shocks", title: "Curve shocks" },
  { id: "carry", title: "Carry and roll-down" },
  { id: "signal", title: "Recession signal" },
  { id: "pca", title: "Curve factors" },
  { id: "stocks", title: "Stock comparison" },
  { id: "assistant", title: "Chart assistant" },
  { id: "limits", title: "What’s left out" },
  { id: "engineering", title: "How it’s built" },
];

function Formula({ children }: { children: ReactNode }) {
  return (
    <div tabIndex={0} role="group" aria-label="Formula" className="overflow-x-auto rounded-md bg-panel px-4 py-3 whitespace-nowrap text-text [&_sub]:text-[0.75em] [&_sup]:text-[0.75em]">
      {children}
    </div>
  );
}

function Section({ id, title, tool, children }: { id: string; title: string; tool?: { href: string; label: string }; children: ReactNode }) {
  return (
    <section id={id} aria-labelledby={`${id}-title`} className="scroll-mt-20 border-t border-line-strong pt-4">
      <h2 id={`${id}-title`} className="text-xl sm:text-2xl">
        {title}
      </h2>
      <div className="mt-3 max-w-[68ch] space-y-4 text-muted [&_strong]:font-semibold [&_strong]:text-text">{children}</div>
      {tool && (
        <p className="mt-4">
          <Link href={tool.href} className="link">
            {tool.label}
          </Link>
        </p>
      )}
    </section>
  );
}

const Out = ({ href, children }: { href: string; children: ReactNode }) => (
  <a href={href} target="_blank" rel="noreferrer" className="link">
    {children}
  </a>
);

export default function AboutPage() {
  return (
    <div className="space-y-14">
      <header className="max-w-[44rem]">
        <h1 className="text-3xl sm:text-4xl">Methods</h1>
        <p className="mt-3 text-base text-muted sm:text-lg">
          Where the data comes from, which market conventions the site follows, and the formula behind each number. It’s all in the{" "}
          <Out href={`${SOURCE_URL}/tree/main/web/lib`}>source code</Out> too, with tests.
        </p>
      </header>

      <div className="grid grid-cols-1 gap-x-16 gap-y-12 lg:grid-cols-[13rem_minmax(0,1fr)]">
        <nav aria-label="On this page" className="lg:sticky lg:top-20 lg:self-start">
          <ul className="grid grid-cols-2 gap-x-6 sm:grid-cols-3 lg:block">
            {SECTIONS.map((s) => (
              <li key={s.id}>
                <a href={`#${s.id}`} className="block py-1.5 text-sm text-muted hover:text-text hover:underline pointer-coarse:py-3">
                  {s.title}
                </a>
              </li>
            ))}
          </ul>
        </nav>

        <div className="min-w-0 space-y-14">
          <Section id="data" title="Data">
            <p>
              <strong>Treasury yields</strong> are the <Out href={TREASURY_URL}>daily par yield curve</Out> the U.S. Treasury publishes each business day, from one month to 30 years.
              The server reads one XML feed per year, checks the current year every hour and past years every week. If a year can’t be loaded, the page says so.
            </p>
            <p>
              <strong>Stock prices</strong> are daily bars from Polygon.io, adjusted for splits. The key stays on the server.
            </p>
            <p>
              <strong>Recession dates</strong> are the peaks and troughs set by the National Bureau of Economic Research (NBER), kept by hand in the code.
            </p>
          </Section>

          <Section id="conventions" title="Conventions">
            <p>
              <strong>Yields are bond-equivalent</strong>, the way the Treasury and the market quote them: compounded once per coupon period. A bond whose coupon equals its yield is worth
              exactly 100. The pricing page can switch to continuous compounding, which is what the original Python model used.
            </p>
            <p>
              <strong>Zero and forward rates are annually compounded.</strong> They come out of the zero-curve calculation below and are never mixed with quoted yields in one formula.
            </p>
            <p>
              Spreads and moves are in basis points (bps): 100 bps is one percentage point. Spreads are named the way traders name them: 2s10s is the 10-year yield minus the 2-year, 3m10y
              the 10-year minus the 3-month.
            </p>
          </Section>

          <Section id="pricing" title="Bond pricing and risk" tool={{ href: "/pricing", label: "Open bond pricing" }}>
            <p>
              A bond pays its coupon m times a year and its face value at the end. Its price is the sum of those payments CF<sub>i</sub>, each due in t<sub>i</sub> years, discounted at the
              yield y:
            </p>
            <Formula>
              P = Σ CF<sub>i</sub> · (1 + y/m)<sup>−m·t<sub>i</sub></sup>
            </Formula>
            <p>
              <strong>Macaulay duration</strong> is the average wait for the money, weighted by present value. Dividing by one period’s growth gives <strong>modified duration</strong>, the
              percentage the price falls per percentage point of yield. <strong>Convexity</strong> measures how that sensitivity itself changes, and <strong>DV01</strong> is the dollar loss
              per basis point.
            </p>
            <Formula>
              D<sub>mac</sub> = Σ t<sub>i</sub> · PV<sub>i</sub> / P &nbsp;&nbsp;&nbsp; D = D<sub>mac</sub> / (1 + y/m) &nbsp;&nbsp;&nbsp; DV01 = D · P · 0.0001
            </Formula>
            <Formula>
              C = Σ t<sub>i</sub> · (t<sub>i</sub> + 1/m) · PV<sub>i</sub> / (P · (1 + y/m)<sup>2</sup>)
            </Formula>
            <p>
              <strong>Between coupon dates</strong>, the first payment is only part of a period away. With A days of interest accrued in a coupon period of E days, every exponent
              shortens by A/E, and the seller is owed the interest earned so far:
            </p>
            <Formula>
              P<sub>full</sub> = Σ CF<sub>i</sub> · (1 + y/m)<sup>−(i − A/E)</sup> &nbsp;&nbsp;&nbsp; accrued = coupon/m · A/E &nbsp;&nbsp;&nbsp; P<sub>clean</sub> = P<sub>full</sub> −
              accrued
            </Formula>
            <p>
              Here i counts the remaining coupons. Days are counted actual/actual, as for Treasuries, or 30/360, as for most U.S. corporate bonds. In the last coupon period the yield is
              simple interest. Settlement is set to the next business day until you change it. Prices, accrued interest, duration and convexity are tested against QuantLib, an open-source pricing library.
            </p>
            <p>
              <strong>Scenarios</strong> discount every payment again at the new yield. The estimate beside them uses only the two risk numbers, so you can see how good the shortcut is:
            </p>
            <Formula>
              ΔP / P ≈ −D · Δy + ½ · C · Δy<sup>2</sup>
            </Formula>
            <p>
              <strong>Holding-period return</strong> collects the coupons, reinvests them at the starting yield, and values what remains of the bond at the new yield. If the yield never
              changes, the return per year is exactly the yield you bought at.
            </p>
          </Section>

          <Section id="krd" title="Key-rate durations">
            <p>
              Duration assumes every yield moves together. Key-rate durations split that risk by maturity: how much the price reacts if only one point of the curve moves. Each point k has a
              weight w<sub>k</sub> that is 1 at its own maturity and falls in a straight line to 0 at its neighbors.
            </p>
            <Formula>
              KRD<sub>k</sub> = Σ t<sub>i</sub> · w<sub>k</sub>(t<sub>i</sub>) · PV<sub>i</sub> / (P · (1 + y/m)) &nbsp;&nbsp;&nbsp; Σ<sub>k</sub> KRD<sub>k</sub> = D
            </Formula>
            <p>The weights always add up to one, so the pieces add back up to the bond’s duration. The chart states that total as a check.</p>
          </Section>

          <Section id="portfolio" title="Portfolio risk" tool={{ href: "/portfolio", label: "Open portfolio risk" }}>
            <p>
              Each bond is priced on its own. Duration, convexity, yield and maturity are averages weighted by market value. DV01 is in dollars, so it simply adds up, as do key-rate DV01s.
              Scenarios move every yield by the same amount and reprice every bond.
            </p>
          </Section>

          <Section id="curve" title="Zero and forward rates" tool={{ href: "/yield-curve", label: "Open the yield curve" }}>
            <p>
              A par yield averages over all of a bond’s payments. A <strong>zero rate</strong> applies to a single payment, and a <strong>forward rate</strong> to a single future half-year.
              Both follow from pricing par bonds one half-year at a time: with r the par yield and c = r/2 the coupon, each discount factor DF<sub>n</sub> depends only on the earlier ones.
            </p>
            <Formula>
              DF<sub>n</sub> = (1 − c · Σ<sub>k&lt;n</sub> DF<sub>k</sub>) / (1 + c)
            </Formula>
            <Formula>
              zero(T) = DF(T)<sup>−1/T</sup> − 1 &nbsp;&nbsp;&nbsp; forward<sub>n</sub> = (DF<sub>n−1</sub> / DF<sub>n</sub>)<sup>2</sup> − 1
            </Formula>
            <p>
              The Treasury quotes only a dozen maturities, so the half-years between them have to be filled in. Straight lines put a kink at every quote, and forward rates turn each kink
              into a jump. The default is a smooth curve (monotone cubic, also called PCHIP) that passes through every quote without overshooting. You can switch to straight lines to
              compare.
            </p>
          </Section>

          <Section id="shocks" title="Curve shocks">
            <p>
              Each named shock is a shape of size s along one coordinate, u: maturity on a log scale, running from −1 at one month through 0 at five years to +1 at 30 years. A twist, for
              example, moves each yield by s·u, and a bear steepener by s·(1 + u)/2.
            </p>
            <p>The Treasuries in the table start at par and are repriced exactly at their own shifted yield. The shapes are stylized; they aren’t fitted to past moves.</p>
          </Section>

          <Section id="carry" title="Carry and roll-down" tool={{ href: "/carry", label: "Open carry and roll-down" }}>
            <p>
              Suppose the curve doesn’t change for a period h. A bond of maturity T earns its yield. It also becomes a bond of maturity T − h, which usually yields less, so its price rises:
              that is the roll-down. Buying it with borrowed money costs the repo rate, counted on actual days over a 360-day year.
            </p>
            <Formula>
              income = y(T) · h &nbsp;&nbsp;&nbsp; roll-down = D(T−h) · (y(T) − y(T−h)) &nbsp;&nbsp;&nbsp; repo cost = repo · h · 365/360
            </Formula>
            <p>
              D(T−h) is the modified duration of a par bond of the shorter maturity. Dividing the net return by it gives the <strong>breakeven rise</strong>: how far that yield can climb
              before the return is gone. Maturities too short to be held for the whole period are left out.
            </p>
            <p>Repo rates aren’t in the Treasury feed, so the page starts from the shortest Treasury bill yield and lets you enter your own.</p>
          </Section>

          <Section id="signal" title="Recession signal" tool={{ href: "/signal", label: "Open the recession signal" }}>
            <p>
              The curve counts as <strong>inverted</strong> when the 10-year yield is at or below the 3-month. Around zero the spread flips back and forth from day to day, so stretches less
              than six months apart are treated as one period; otherwise five inversions since 1990 would look like dozens.
            </p>
            <p>
              A recession <strong>follows</strong> a period if it starts after the first inverted day and no later than 24 months after the last. A period still inside those 24 months is
              reported as too early to tell, not as a miss.
            </p>
            <p>
              <strong>Today against history</strong> compares the latest spread with every trading day in the chosen period: the share of days it was higher than, and its distance from the
              average in standard deviations. Neighboring days are very alike, so read it as a description, not a statistical test.
            </p>
          </Section>

          <Section id="pca" title="Curve factors" tool={{ href: "/pca", label: "Open curve factors" }}>
            <p>
              Principal component analysis looks for the few patterns that best explain how a dozen yields move together. By default it runs on <strong>daily changes</strong> in basis
              points, the usual choice in risk work. Each factor is drawn as the move on a day when that factor changes by one standard deviation, and its history as a running total.
            </p>
            <Formula>
              share<sub>k</sub> = λ<sub>k</sub> / Σ λ &nbsp;&nbsp;&nbsp; score<sub>k</sub>(day) = (Δy(day) − average) · v<sub>k</sub>
            </Formula>
            <p>
              λ<sub>k</sub> and v<sub>k</sub> are the eigenvalues and eigenvectors of the covariance matrix, found with a Jacobi solver written for this site. You can also run it on yield{" "}
              <strong>levels</strong>, but levels trend, so the result depends heavily on the period you pick.
            </p>
          </Section>

          <Section id="stocks" title="Stock comparison" tool={{ href: "/stocks", label: "Open stock comparison" }}>
            <p>
              Every line starts at 100, so it reads as the return since the first day. <strong>Volatility</strong> is the standard deviation of daily log returns scaled to a 252-day year.{" "}
              <strong>Worst fall</strong> is the largest drop from an earlier high in the period. Dividends aren’t included.
            </p>
          </Section>

          <Section id="assistant" title="Chart assistant" tool={{ href: "/command-panel", label: "Open the chart assistant" }}>
            <p>
              A language model writes a small chart for your request. It can’t look anything up: charts can only read five data sources that run the same functions as the other pages, so
              the numbers come from the Treasury data and not from the model. Requests are limited per visitor, because everyone shares one quota.
            </p>
          </Section>

          <Section id="limits" title="What’s left out">
            <ul className="list-disc space-y-2 pl-5 marker:text-faint">
              <li>
                Only the pricing page settles between coupon dates. The portfolio, and bonds priced by years to maturity, assume a coupon was just paid, so there’s no accrued interest.
              </li>
              <li>A payment that falls on a weekend or holiday is valued on its scheduled date, as quoted yields assume.</li>
              <li>Each bond is discounted at one yield, not payment by payment off the zero curve.</li>
              <li>The Treasury’s par curve is fitted to market prices. It isn’t the yield of one particular bond, and it doesn’t show bid and ask or on-the-run premiums.</li>
              <li>Carry uses one repo rate for every maturity, with no haircut and no specials.</li>
              <li>The recession signal describes what has happened before. Five inversions are too few to forecast from.</li>
            </ul>
          </Section>

          <Section id="engineering" title="How it’s built">
            <p>
              The site is a <strong>Next.js</strong> app in <strong>TypeScript</strong>, hosted on Vercel. All the math sits in pure functions with their own unit tests, separate from the
              pages. Outside data is fetched only on the server, and each page has its own loading and error states.
            </p>
            <p>
              Charts are drawn by React as SVG, with D3 working out scales and line paths; there’s no charting library. The colors were checked for contrast and for color-blind readers in
              both light and dark. Every push runs the unit tests, a build, and browser tests with an accessibility scan.
            </p>
            <p>
              It began as a Python and Streamlit app, which is still in the repository as the numerical reference. The parts are documented on the{" "}
              <Link href="/styleguide" className="link">
                design system
              </Link>{" "}
              page.
            </p>
            <p>
              Built by <a href={AUTHOR.url} className="link">{AUTHOR.name}</a>. Corrections are welcome as an <Out href={`${SOURCE_URL}/issues`}>issue on GitHub</Out>.
            </p>
          </Section>
        </div>
      </div>
    </div>
  );
}
