# BondViz — Bugs & Tech Debt

> Tiered by severity. Each item is self-contained: location, what's wrong, and a fix sketch, so an
> agent can pick one up cold. IDs are stable — reference them in commits/PRs. Reviewed 2026-06-28.
>
> Baseline at review time: web 105 tests pass, build + eslint clean; Python 18 tests pass. **None
> of these break the build or current tests** — they are latent correctness, polish, and debt.
>
> **Status 2026-10-14:** every item below is fixed (see each heading); web 174 tests pass. Two more
> found and fixed in the portfolio pass: an unlayered `a { color: inherit }` in `globals.css` that
> overrode every Tailwind color utility on links, and the pricing coupon-frequency control wrapping
> into a stacked blob in its half-width cell.
>
> **2026-10-16:** an axe + Lighthouse pass found and fixed more: `--faint` failing AA contrast,
> unlayered `.eyebrow` / focus / heading rules overriding utilities, chart legends jumping when the
> SVG mounted (CLS), page headings hidden until data loaded (late LCP), and a root `loading.tsx`
> that streamed a skeleton ahead of static pages (CLS 0.13). See the commit log for details.

## Severity legend

- **P1 — correctness**, can produce wrong output in some environment/input.
- **P2 — polish / UX / minor correctness**, visible but not wrong-by-much.
- **P3 — debt / consistency**, internal quality, no user-facing symptom.

---

## P1 — Correctness

### BUG-1 · Timezone-dependent Treasury date parsing — ✅ FIXED (2026-10-14: `toIsoDate()` + TZ tests)

- **Where:** `web/lib/treasury.ts:26-29` (`new Date(rawDate).toISOString().slice(0,10)`); same
  shape in `polygon.ts` is safe because its input is epoch-ms.
- **Problem:** `NEW_DATE` arrives as a wall-clock string (e.g. `2025-01-03T00:00:00`). `new Date()`
  interprets it in the **server's local timezone**, then `toISOString()` converts to UTC. On any
  server **east of UTC** (positive offset), midnight-local maps to the **previous** UTC day → every
  date shifts back one day. Production is currently safe only because **Vercel runs UTC**; local
  dev/tests on other zones can silently produce off-by-one dates and flaky fixtures.
- **Fix:** parse the date components explicitly (take the `YYYY-MM-DD` prefix, or construct with
  `Date.UTC(...)`), don't round-trip through local time. Add a test that sets `TZ=Asia/Tokyo`.

### BUG-2 · `next lint` script is broken on Next 16 — ✅ FIXED (2026-10-14: docs (README, web/README, ARCHITECTURE) all say `npx eslint .`)

- **Where:** `web/README.md` and any agent muscle-memory; `package.json` `scripts.lint` = `eslint`.
- **Problem:** `next lint` was **removed in Next 16** — running it errors with
  `Invalid project directory provided, no such directory: .../web/lint`. Docs/agents that reach for
  `next lint` will think the project is broken.
- **Fix:** ensure all docs say `npm run lint` / `npx eslint .`. (ARCHITECTURE.md already does.)
  Optionally add a clearer `lint` script comment. Low effort, prevents wasted agent cycles.

---

## P2 — Polish / UX / minor correctness

### BUG-3 · `LineChart` uses a linear scale for time axes — ✅ FIXED (2026-10-14: `scaleUtc` for `xType="time"`)

- **Where:** `web/components/charts/LineChart.tsx:45` — always `scaleLinear()`, even when
  `xType="time"`. `SpreadHistoryChart.tsx` correctly uses `scaleTime`.
- **Problem:** with `xType="time"` the x values are epoch-ms; `scaleLinear().nice()` snaps the
  domain to round **millisecond** numbers and `.ticks(6)` puts ticks at arbitrary ms, so month
  labels land at odd positions and can repeat. Affects spreads-over-time (yield-curve), PCA scores,
  and stocks charts. Cosmetic but visibly "off."
- **Fix:** branch on `xType`: use `scaleTime()` (from `d3-scale`) for time, `scaleLinear()`
  otherwise; format ticks from the time scale.

### BUG-4 · Heatmap has no date (row) axis or color legend — ✅ FIXED (2026-10-14: date axis + min→max colorbar)

- **Where:** `web/components/charts/Heatmap.tsx` (renders tenor labels only) + blurb in
  `YieldCurveClient.tsx` that says "each row is a date (old → new)".
- **Problem:** the explanatory text references a date axis that isn't drawn, and there's no
  colorbar to read magnitudes. The heatmap is decorative rather than legible.
- **Fix:** add sparse y-axis date ticks (first/last + a few in between) and a small min→max
  colorbar legend using the same `colorRamp`.

### BUG-5 · `PortfolioClient` resolves per-holding metrics by `indexOf` — ✅ FIXED (2026-10-14: map index)

- **Where:** `web/app/portfolio/PortfolioClient.tsx:109` —
  `metrics.holdings[holdings.indexOf(h)]`.
- **Problem:** `indexOf` is O(n) inside a `.map` (O(n²)) and couples the metrics array order to
  object identity. Harmless today (small books) but fragile if holdings are ever keyed/reordered.
- **Fix:** iterate with the map index (`holdings.map((h, i) => … metrics.holdings[i])`) since
  `portfolioMetrics` preserves input order.

### BUG-6 · Stocks fetch effect depends on the whole `cache` object — ✅ FIXED (2026-10-14: cache read via ref)

- **Where:** `web/app/stocks/StocksClient.tsx:74` — effect deps include `cache`.
- **Problem:** every cache write re-runs the effect for all tickers; it's guarded by a
  `cache[cacheKey]` early-return so it won't refetch, but it's needless churn and easy to turn into
  a refetch loop during edits.
- **Fix:** drop `cache` from deps and read latest via the `setCache` updater, or split the
  "has this key" check out of the effect.

---

## P3 — Debt / consistency

### BUG-7 · Hardcoded chart colors defeat tokenization — ✅ FIXED (`feat/design-tokens`, FEAT-2)

- **Where:** 20 hex literals across 8 files (full inventory in `docs/DESIGN-SYSTEM.md`).
- **Problem:** series colors don't come from CSS vars, so a theme/design-system change won't reach
  charts. This is the top blocker for the in-progress design-system work.
- **Fix:** `web/lib/chartColors.ts` palette sourced from new `--series-*` vars; replace literals.
  (Same work as **FEAT-2**.) **Done:** all chart/series colors (plus the Segmented selected-state
  ink/ring) now come from CSS-var tokens; `grep` for hex in `web/app`/`web/components` is clean.

### BUG-8 · `treasury/range` fetches years sequentially; `spreads` is parallel — ✅ FIXED (2026-10-14: `Promise.all` + route test)

- **Where:** `web/app/api/treasury/range/route.ts:15-18` (for-loop `await`) vs
  `spreads/route.ts:19` (`Promise.all`).
- **Problem:** inconsistent and slower for multi-year windows (PCA 5yr, yield-curve ~1yr). The
  parallel pattern already exists next door.
- **Fix:** mirror `spreads`: `await Promise.all(years.map(y => fetchTreasuryYear(y).catch(()=>[])))`.

### BUG-9 · Root `README.md` / `CLAUDE.md` describe only the Streamlit app — ✅ FIXED (2026-10-14: README rewritten around the web app)

- **Where:** repo-root `README.md`, `CLAUDE.md`.
- **Problem:** they predate the Vercel rebuild and present Streamlit as the product; an agent
  orienting from them builds the wrong mental model. `web/` is barely mentioned.
- **Fix:** add a prominent "the web app in `web/` is the active product; this section is the legacy
  Streamlit reference" banner at the top of both, pointing to `docs/ARCHITECTURE.md`. (`CLAUDE.md`
  banner added during the review; `README.md` still needs the same treatment.)

### BUG-10 · `web/README.md` page list is stale — ✅ FIXED (2026-10-14: lists every route)

- **Where:** `web/README.md:3-5` — "Home, Yield Curve explorer, and Bond Pricing".
- **Problem:** the app now also has Carry, Signal, Portfolio, PCA, Stocks. Doc drift.
- **Fix:** update to the current 8-route list (see ARCHITECTURE.md table).

### BUG-11 · `Kpi` and `Metric` primitives overlap — ✅ FIXED (2026-10-14: `Kpi` removed)

- **Where:** `web/components/ui/Kpi.tsx` vs `Metric.tsx`.
- **Problem:** two primitives do nearly the same job; `Kpi` is the older/simpler one and is now
  largely unused in favor of `Metric`. Redundant surface for the design-system refactor.
- **Fix:** fold `Kpi` usages into `Metric` and delete `Kpi`, or keep one deliberately. Do it as
  part of the restyle.

### BUG-12 · No route-level `loading.tsx` / `error.tsx` — ✅ FIXED (2026-10-14: root `error`/`global-error`/`not-found`; a root `loading.tsx` was tried and removed on 2026-10-16 because it made static pages stream the skeleton first, a 0.13 CLS hit; pages keep their own data skeletons)

- **Where:** `web/app/**` — pages handle their own loading/error inside the client component.
- **Problem:** initial navigation shows nothing until the client mounts; an uncaught render error
  has no boundary. Not wrong, but below App-Router norms.
- **Fix:** add `loading.tsx` skeletons and an `error.tsx` boundary per route (or a shared one).

### BUG-13 · `SpreadHistoryChart` inversion fill doesn't interpolate zero-crossings — ✅ FIXED (2026-10-14: `withZeroCrossings()`)

- **Where:** `web/components/charts/SpreadHistoryChart.tsx:45-48` (carried over as a known MINOR in
  `.superpowers/sdd/progress.md` Task 3).
- **Problem:** the red "inverted" area clips each point to zero rather than the exact crossing, so
  fills are very slightly clipped at sign changes. Acceptable for a dashboard; noted for honesty.
- **Fix (optional):** split segments at interpolated zero crossings before building the area.

### BUG-15 · Forward curve spikes at the 20Y tenor — ✅ FIXED (2026-10-20: monotone cubic par interpolation)

- **Where:** `web/lib/curve.ts` (`bootstrapZeros`), shown on `/yield-curve`.
- **Problem:** par yields were interpolated linearly between tenors. The slope of a linear fill
  jumps at every tenor, and since fwd ≈ zero + T·dzero/dT the 6-month forward turns each slope jump
  into a level jump, magnified by maturity: on a humped curve the forward leapt ~170 bp in one
  half-year step at 20Y. It read as a data glitch on the chart.
- **Fix:** `makePchip()` in `lib/interp.ts` (Fritsch–Carlson monotone cubic: continuous slope, no
  overshoot, exact at every quote) and `bootstrapZeros(par, { interpolation: "pchip" })`. The library
  default stays linear to match the Python reference; `/yield-curve` defaults to the cubic with a
  "Linear" toggle (`?interp=linear`). Tests pin both: par bonds price to par at every quoted tenor,
  and the long-end forward step drops from >100 bp to <30 bp.

### BUG-16 · Time axes read "Aug 26" and crowd at phone width — ✅ FIXED (2026-10-27: `timeTickLabels()`, width-aware tick count)

- **Where:** `web/components/charts/LineChart.tsx` (every time-axis line chart: spreads, PCA
  scores, Stocks).
- **Problem:** month ticks were formatted `month: "short", year: "2-digit"`, which renders "Aug 26"
  and reads as August 26th; and the chart always asked d3 for 6 ticks, so at 390px the labels ran
  together ("May 26Jun 26Jul 26…").
- **Fix:** labels read "May ’26", then "Jun", "Jul"…, with the year on the first tick and at each
  January (plain years for multi-year spans; "Oct 14" for day ticks). The tick count is
  `floor(innerWidth / 56)`, capped at 6. Tests cover both.

### BUG-18 · Recession signal counted day-to-day flickers as separate inversions — ✅ FIXED (2026-10-28: `inversionPeriods()`, `signalRecord()`)

- **Where:** `web/lib/signal.ts`, `/signal`.
- **Problem:** every run of inverted days was its own "episode", so 1990–2026 showed 42 episodes
  ("21 followed by recession") where there were five inversions; one-day dips of −1 to −3 bps
  filled the table. Episodes whose 24-month window was still open were marked "no recession",
  and while inverted the summary read "inverted before {episodes} of the last 4 recessions",
  mixing episode and recession counts.
- **Fix:** runs less than six months apart merge into a **period** (inverted days, runs, deepest
  point). Each period is scored once: the recession that followed with its lead from the first
  inverted day, no recession, or "too early to tell" while the window is open. The summary is a
  tested scorecard: recessions without two years of data before them (1990) aren't scored.

### BUG-19 · Spread-history years labelled a year early east of UTC — ✅ FIXED (2026-10-28: `scaleUtc`)

- **Where:** `web/components/charts/SpreadHistoryChart.tsx` (`/signal`).
- **Problem:** the x scale was local-time `scaleTime`, whose year ticks fall on local midnight of
  1 January, but labels read `getUTCFullYear()`. East of Greenwich (all of Europe and Asia) that
  instant is still 31 December in UTC, so the 2000 tick read "1999" and so on.
- **Fix:** a UTC scale, matching the UTC-midnight dates; a test renders under `Europe/Sofia`.

### BUG-20 · Curve charts crushed the front end; bar labels ran together on phones — ✅ FIXED (2026-10-28)

- **Where:** every yield-curve `LineChart`; `CategoryBarChart` (shock shifts, carry, key rates).
- **Problem:** on a linear 0–30y axis, six of the twelve tenors (1M–2Y) sat in the first 7% of the
  width, so the front end, where curves move most, was unreadable. With 12 bars at 390px the
  category labels touched ("10Y20Y30Y").
- **Fix:** a square-root maturity scale (`xScale="sqrt"`) on all seven curve charts, labelled
  "√ scale"; bar charts label every nth category when a label doesn't fit its band.

### BUG-21 · Code review of PR #4 — ✅ FIXED (2026-10-30)

An independent review of the PR #4 diff found these; all fixed except the last, which is documented.

- **Signal rule:** a recession already under way when the curve inverted counted as "preceded"
  (lead clamped to 0). A recession now has to start on or after the period's first inverted day.
  The unused per-episode `recessionFollowed` flag, which used a different 24-month rule, is gone.
- **Crosshair:** the index survived data changes, so after switching a lookback the readout named
  the wrong date; it now clears when the chart's data changes. Path strings were rebuilt on every
  pointer move (≈9,000 points on /signal); they're memoized. The readout markup and handlers were
  copied across three charts; they're one `ChartReadout` + `useCrosshair().svgProps`.
- **Dates:** "over the month" from Mar 31 measured from Mar 3 (Date overflow); export file names
  and the PNG stamp used the UTC date, not the viewer's; three copies of the month helpers with
  different time-zone handling. All now in `lib/dates.ts` (clamped month shifts, local "today").
- **Stocks:** a failed or rate-limited ticker was cached for the session with no way to retry; it
  now retries when the list or window changes, and a Retry button appears next to failures.
- **Accepted:** chart text in exported PNGs uses system fallback fonts (an SVG drawn as an image
  can't load web fonts); tick labels stay monospace, so their spacing holds.

### BUG-22 · Quoted yields were discounted as if continuously compounded — ✅ FIXED (2026-12-31)

- **Where:** `/pricing`, `/portfolio`, the curve shocks (`lib/finance.ts`, `lib/curveShocks.ts`).
- **Problem:** Treasury par yields and the yields people type are bond-equivalent (semiannual), but
  pages fed them straight into the continuous-compounding pricer. A new Treasury therefore didn't
  price at par, and duration was Macaulay rather than modified.
- **Fix:** `bondAnalytics`, `bondKeyRates`, `solveYield` and `scenarioShift` take a `convention`.
  Pages pass `"street"`; the library default stays continuous, matching the Python reference.
  `lib/conventions.test.ts` checks par bonds price at par and the two conventions agree.

### BUG-23 · PCA ran on yield levels — ✅ FIXED (2026-12-31: daily changes by default)

- **Where:** `lib/pca.ts`, `/pca`.
- **Problem:** levels trend, so nearly all variance lands on the first factor and the split says
  little about risk. Practice is to decompose daily changes.
- **Fix:** `pca(rows, k, "changes")` on daily changes in bps, unstandardized, so loadings read as "a
  typical move is x bps at 10Y". Levels remain as a setting.

### BUG-24 · Smaller items from the full pass — ✅ FIXED (2026-12-31)

- Holding-period return ignored reinvested coupons, so an unshifted bond didn't earn its own yield.
- Years that failed to load were silently missing from long ranges; the API now returns
  `missingYears` and `/signal` says which are absent.
- The inversion table said "within 24 months" without saying of what (it's the last inverted day).
- The site still had the default Vercel favicon.
- Stocks shifted by 0.113 (CLS) when the loading placeholder gave way to the "not connected" notice.

### BUG-25 · The first days of January looked like an outage — ✅ FIXED (2027-01-02)

- **Where:** `web/lib/treasury.ts`; seen on production on January 2.
- **Problem:** until a year's first curve is out, the Treasury feed answers a request for that year
  with an error. Four of the assistant's five data sources and `/api/treasury/latest` failed, and
  `/signal` warned that the new year was missing. The code expected an empty list instead.
- **Fix:** for a future year, and through January 5, that error means "no rows yet". Later in the
  year it's still an outage, so December's curve is never passed off as the latest.

---

## Security / dependencies

### BUG-14 · Next.js 16.2.7 and transitive dependencies had known advisories — ✅ FIXED (2026-10-20)

- **Where:** `web/package.json`, `web/package-lock.json`.
- **Problem:** `npm audit` reported 17 (1 critical, 13 high). `next@16.2.7` alone carried 17
  advisories, including RCE in `next/og` `ImageResponse` (this app renders its OG card with it),
  RCE/SSRF in the image optimizer and SSG/ISR cache poisoning; plus `postcss`, `sharp`, `undici`,
  `brace-expansion`, `js-yaml`, `browserslist`, `nanoid`, `source-map-js`, `vitest`.
- **Fix:** `next` / `eslint-config-next` → 16.4.2 (minor), in-range lockfile updates for the rest.
  Production dependencies: **0 vulnerabilities**. CI now fails on any high/critical production
  advisory (`npm audit --omit=dev --audit-level=high`).
- **Accepted residual (dev-only):** `eslint-config-next → @next/eslint-plugin-next → fast-glob →
  micromatch → braces` (ReDoS in glob parsing). No patched `braces` exists and npm's only
  "fix" is a downgrade to `eslint-config-next@14`; it only parses this repo's own lint globs.
  **Update 2026-11-02:** a high vite advisory (dev server, via Vitest) was fixed in range
  (vite 8.3.5). The remaining dev-only report is a moderate `minimatch` ReDoS
  (GHSA-g3hv-75wg-m249) under ESLint, whose only offered fix is a breaking ESLint downgrade; like
  `braces`, it only ever sees this repo's own glob patterns.
- **Gotcha:** npm 10's `npm audit fix` / `npm update` crash here (`Cannot read properties of null
  (reading 'edgesOut')`, an arborist peer-set bug). `npx npm@11 audit fix` works and writes the
  same lockfile v3 that npm 10's `npm ci` installs cleanly.

### BUG-17 · zod 4.4.3 memory-exhaustion advisory — ✅ FIXED (2026-10-27)

- **Where:** `web/package-lock.json` (zod is transitive, via the AI SDK the command panel uses).
- **Problem:** GHSA-mrhx-c7xc-m3w5 (high): zod < 4.6.6 can exhaust memory validating oversized
  constrained collections. Published after BUG-14's fix; the CI audit gate caught it on the next
  push.
- **Fix:** lockfile-only bump to zod 4.6.7 (`npx npm@11 audit fix --omit=dev`), verified with a
  clean npm 10 `npm ci`, the full test suite and a production build.
