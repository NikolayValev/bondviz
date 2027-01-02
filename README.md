# BondViz

**See what the Treasury curve is doing, and what it does to a bond.** BondViz takes the yields the
U.S. Treasury publishes each day and works out what they mean for prices, returns and risk. The bond
math and the charts are written from scratch in TypeScript, and tested.

**Live: [bondviz.nikolayvalev.com](https://bondviz.nikolayvalev.com)** ·
[Methods](https://bondviz.nikolayvalev.com/about) ·
[Design system](https://bondviz.nikolayvalev.com/styleguide)

[![CI](https://github.com/NikolayValev/bondviz/actions/workflows/ci.yml/badge.svg)](https://github.com/NikolayValev/bondviz/actions/workflows/ci.yml)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/yield-curve-dark.png">
  <img src="docs/img/yield-curve.png" alt="The yield curve page: today's Treasury curve against a year ago, and the change at each maturity in basis points">
</picture>

## What you can do with it

| Page | The question it answers |
| --- | --- |
| [**Yield curve**](https://bondviz.nikolayvalev.com/yield-curve) | How has the curve moved? Compare today with any date in the past two years, apply a parallel, twist, butterfly or bull/bear shock and see four benchmark Treasuries reprice, and read the zero and forward rates behind the curve. |
| [**Carry and roll-down**](https://bondviz.nikolayvalev.com/carry) | What does each maturity earn if rates don't move? Yield income, roll-down and repo cost, with the breakeven yield rise and breakeven repo rate. |
| [**Recession signal**](https://bondviz.nikolayvalev.com/signal) | Is the curve warning of a recession? 3m10y and 2s10s every trading day since 1990 against NBER recessions, and what followed each inversion. |
| [**Curve factors**](https://bondviz.nikolayvalev.com/pca) | What drives the curve from day to day? PCA of daily yield changes into level, slope and curvature, in basis points. |
| [**Bond pricing**](https://bondviz.nikolayvalev.com/pricing) | What happens to a bond when yields rise? Price from yield or yield from price, with accrued interest for exact dates, plus duration, convexity, DV01, key-rate durations, scenarios and holding-period return. |
| [**Portfolio risk**](https://bondviz.nikolayvalev.com/portfolio) | Where on the curve is a portfolio exposed? Total and key-rate DV01 for a set of bonds you can edit. |
| [**Stock comparison**](https://bondviz.nikolayvalev.com/stocks) | How have these stocks done against each other? Up to six tickers from a common start, with volatility and worst fall. |
| [**Chart assistant**](https://bondviz.nikolayvalev.com/command-panel) | Can I just ask for a chart? A language model builds it from this site's data, and can only read the sources it's given. |

| | |
| --- | --- |
| ![A 100 bp bear steepener applied to today's curve, and what it does to 2Y, 5Y, 10Y and 30Y Treasuries](docs/img/shock.png) | ![Key-rate durations of an example Treasury portfolio](docs/img/krd.png) |
| ![Bond pricing: a 10-year note between coupons, with clean price, accrued interest, full price, duration and DV01](docs/img/pricing.png) | ![Recession signal: 3m10y and 2s10s since 1990 with inversions and NBER recessions shaded](docs/img/signal.png) |
| ![Curve factors: level, slope and curvature, and how far each maturity moves](docs/img/pca.png) | ![Home: today's curve against a year ago, with a slider that moves every yield](docs/img/home.png) |

**Every view is a link.** Inputs live in the URL, so a bond, portfolio or scenario can be shared as
it stands: a [30-year 3% bond](https://bondviz.nikolayvalev.com/pricing?coupon=3&years=30&yield=4.5),
or a [100 bp bear steepener](https://bondviz.nikolayvalev.com/yield-curve?shock=bear-steepener&bp=100).
<kbd>⌘K</kbd> / <kbd>Ctrl-K</kbd> jumps between pages, and charts and tables download as **PNG or CSV**.

## The numbers

The [methods page](https://bondviz.nikolayvalev.com/about) gives every formula, convention and known
limit. In short:

- Yields are **bond-equivalent** (semiannual), as Treasuries are quoted. The pricing
  page can switch to continuous compounding.
- Given exact dates, bonds settle between coupons: clean and full price, actual/actual or 30/360
  accrual, next-business-day settlement. Results are tested against **QuantLib**.
- Zero rates are bootstrapped from par yields on a semiannual grid; a monotone cubic between
  quoted maturities keeps the forwards from jumping at each one.
- Key-rate durations add up to the bond's duration.
- PCA runs on **daily changes**, not levels, because trending levels overstate the first factor.
- An inversion counts once: runs less than six months apart are one period, and a recession
  "follows" it if it starts after the first inverted day and within 24 months of the last.
- The repo rate defaults to the 1-month bill yield as a stand-in, and the page says so.

The portfolio page, and bonds priced by years to maturity, assume a coupon was just paid, so they
have no accrued interest. It's for education and research, not investment advice.

## How it's built

```mermaid
flowchart LR
  B[Browser] --> P["Pages<br/>app/*/…Client.tsx"]
  P -- fetch --> A["API routes<br/>app/api/**"]
  P -- pure calls --> L["lib/*.ts<br/>bond math, curve, carry,<br/>signal, PCA, portfolio"]
  P --> C["components/charts<br/>D3 computes, React renders SVG"]
  A --> T[(U.S. Treasury<br/>par-yield XML)]
  A --> G[(Polygon.io)]
  A --> M[(GitHub Models<br/>chart assistant)]
```

- **Next.js 16 (App Router) · React 19 · TypeScript (strict) · Tailwind CSS v4.**
- **The math is pure and tested.** `web/lib/` holds plain functions with Vitest suites beside them.
  Network calls live only in `app/api/*`, which cache, and say so when a source is down.
- **No charting library.** D3 computes scales and paths, React owns the SVG, and one set of
  light and dark color tokens drives everything, including PNG exports.
- **Titles state the finding.** Each figure's heading is computed from the data under it.
- **Accessible.** Any chart can be read with the arrow keys and announces its values. Browser tests
  run axe-core (WCAG 2.1 AA) on every page at desktop and phone width, check contrast in both
  themes, and fail if a page scrolls sideways.
- **Fast.** Lighthouse (mobile defaults, local production build, 2026-12-31): accessibility, best
  practices and SEO 100 on every page; performance 93–99, except the assistant at 89.
- **CI** runs a dependency audit, unit tests, ESLint, `tsc`, a production build, the browser tests,
  and `pytest` for the Python reference on every push.
- **No keys needed for Treasury data.** Polygon and GitHub Models keys are optional and only switch on
  Stocks and the assistant.

More detail: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) (file map, conventions, how a page is
built) and [`docs/DESIGN-SYSTEM.md`](docs/DESIGN-SYSTEM.md).

## Run it locally

```bash
cd web
npm install
npm run dev        # http://localhost:3000
npm test           # Vitest
npx eslint .       # lint
npm run build      # production build
npm run e2e        # Playwright browser tests (after a build)
```

Optional keys go in `web/.env.local` (git-ignored):

```bash
POLYGON_API_KEY=...       # Stocks page
GITHUB_MODELS_TOKEN=...   # Chart assistant (fine-grained PAT with models:read)
```

Deployment (Vercel, root directory `web/`, custom domain via Cloudflare) is described in
[`web/README.md`](web/README.md).

## Repository layout

```
web/            Next.js app (the product)
docs/           architecture, design system, backlog, bugs, decision logs
src/bondviz/    Python reference implementation (+ optional pybind11 C++ extension)
app/, scripts/  Streamlit app and CLI for the Python version
tests/          pytest suite for the Python version
```

### The Python reference implementation

BondViz started as a Python/Streamlit app. Its pricing core has an optional **pybind11 C++
extension** (`bondviz._native`) that falls back to pure Python when it isn't compiled. The
TypeScript library in `web/lib/` is a port of it, and the Python tests were carried over with the
port. The Python code stays in the repo as the numerical reference and is still tested in CI.

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"                                # builds the C++ extension if a toolchain exists
pytest
streamlit run app/streamlit_app.py                     # http://localhost:8501
```

Windows/Unix helper scripts live in `scripts/win/` and `scripts/unix/`, and
[`CLAUDE.md`](CLAUDE.md) documents the Python architecture.

## License

[MIT](LICENSE)
