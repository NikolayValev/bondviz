# BondViz: portfolio entry

Copy for a portfolio site, résumé or LinkedIn project. Every claim here can be checked in the repo
or on the live site. Last updated 2026-12-31.

## One line

See what the U.S. Treasury curve is doing and what it does to a bond: curve analysis, bond and
portfolio risk and a recession signal, with the math and charts written from scratch in TypeScript.

## Short (2–3 sentences)

BondViz takes the yields the U.S. Treasury publishes each day and works out what they mean for
prices, returns and risk. You can compare the curve with any date in the past two years, stress it,
price a bond or a portfolio down to its key-rate risk, and see what followed every inversion since
1990. It's built with Next.js and TypeScript, and every formula and known limit is written up on the
site.

## Highlights (pick 3–5)

- **Market conventions, stated.** Bond-equivalent yields, par → zero → forward bootstrap, DV01 and
  key-rate durations that add up to the bond's duration, PCA on daily changes, and carry after repo
  cost with breakevens. The methods page lists what's left out, too.
- **A recession signal that doesn't oversell.** Every trading day of 3m10y and 2s10s since 1990.
  One-day flickers are merged into five inversion periods, each scored by what followed, including
  the one that wasn't followed by a recession and the one it's too early to judge.
- **Written for two readers.** Each figure's title states its finding in plain words, computed from
  the data; the trade's terms and the method are one step away.
- **Charts from scratch.** D3 computes scales and paths, React renders the SVG. Read any chart with a
  mouse, a finger or the arrow keys, and download it as PNG or CSV.
- **Tested.** 461 unit tests, and browser tests on every page at desktop and phone width with
  accessibility checks in light and dark. All of it runs on every push.
- **Every view is a link.** Inputs live in the URL, so a bond, portfolio or scenario can be shared.
- **A language model kept on a short leash.** The assistant builds charts from plain English, but can
  only read a fixed list of server-side data sources, and requests are rate-limited.

## Stack tags

Next.js 16 · React 19 · TypeScript · Tailwind CSS v4 · D3 · Vitest · GitHub Actions · Vercel ·
Python · pybind11 (C++) · U.S. Treasury XML · Polygon.io · GitHub Models

## Links

- Live: https://bondviz.nikolayvalev.com
- Source: https://github.com/NikolayValev/bondviz
- Methods (every formula, convention and limit): https://bondviz.nikolayvalev.com/about
- Design system: https://bondviz.nikolayvalev.com/styleguide

Deep links that show the depth in one click:

- [A 100 bp bear steepener and its effect on 2Y–30Y bonds](https://bondviz.nikolayvalev.com/yield-curve?shock=bear-steepener&bp=100)
- [A 30-year 3% bond priced at a 4.5% yield, with its key-rate risk](https://bondviz.nikolayvalev.com/pricing?coupon=3&years=30&yield=4.5)
- [A 10-year note between coupons: clean price, accrued interest, full price](https://bondviz.nikolayvalev.com/pricing?term=dates&settle=2027-01-04&mat=2036-11-15&coupon=4.25&yield=5.21)
- [The recession signal since 1990](https://bondviz.nikolayvalev.com/signal)

## Screenshots

In [`docs/img/`](img/): `home.png`, `yield-curve.png` (and `yield-curve-dark.png`), `shock.png`,
`krd.png`, `pricing.png`, `signal.png`, `pca.png`. For three, use home, the curve shock and the
recession signal.

## Still to do (needs you)

- Set the GitHub repo **description** to the one-line summary and the **website** field to
  https://bondviz.nikolayvalev.com, then pin the repo on your profile.
- Run Lighthouse against production and update the README's numbers, which come from a local
  production build (performance 93–99, the assistant 89; accessibility, best practices and SEO 100).
- Optional: a 30–45 s screen recording (curve shock → pricing key rates → signal).
