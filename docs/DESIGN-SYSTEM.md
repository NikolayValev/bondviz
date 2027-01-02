# BondViz: design system

What the app looks like, where each decision lives, and the rules that keep pages consistent. See it
rendered at [`/styleguide`](https://bondviz.nikolayvalev.com/styleguide). Last reviewed 2026-12-31.

## The idea

BondViz should read like a well-made research note: a finding, the chart that shows it, the source.
Two readers matter equally. A recruiter should understand each page in a few seconds; someone who
works in rates should find the conventions right and the detail one step away.

- **The title is the finding.** A figure's heading is computed from its data ("The curve is not
  inverted: ten-year yields are 60 bps above three-month bills"). The subtitle says what is plotted,
  in what units, for when.
- **Plain words first, the trade's term second.** "If the curve stays exactly where it is", then
  "carry and roll-down". No superlatives, no describing the site as impressive.
- **Quiet layout.** One column of figures separated by a rule. No cards around content, glows,
  gradients, badges or decorative icons. A tinted panel means "controls".
- **Color carries meaning.** Blue is interactive and the main series; orange is what changed; gray is
  the "before"; green and red only ever mean gain and loss.

## Where decisions live

| Concern | Source of truth |
| --- | --- |
| Color, fonts, base type, tables, chart box | `web/app/globals.css` (every color is `light-dark(light, dark)`) |
| Tailwind names (`bg-panel`, `text-muted`, `border-line`…) | the `@theme inline` block in the same file |
| Chart colors | `web/lib/chartColors.ts` (`SERIES`, `PRIMARY`, `CHANGED`, `REFERENCE`, `heatColor`) |
| Theme choice | `web/lib/theme.ts`, `components/ThemeToggle.tsx` |
| Buttons | `components/ui/button.ts` (`button("primary" \| "secondary" \| "quiet" \| "inline")`, `iconButton`) |
| Font | Public Sans via `next/font` in `app/layout.tsx`, exposed as `--font-public-sans` |
| Icons | `app/icon.svg`, `app/apple-icon.png`, `app/favicon.ico` (the logo mark on accent blue) |
| Link preview | `app/opengraph-image.tsx`, with literal colors from `lib/brand.ts` (a test catches drift) |

### Tokens

| Group | Tokens |
| --- | --- |
| Surfaces | `--bg` page · `--panel` tinted block for controls · `--raised` menus, readouts, inputs |
| Lines | `--line` hairline · `--line-strong` rule above a figure · `--control` input and button edges (3:1) · `--grid` |
| Type | `--text` · `--muted` · `--faint` (all 4.5:1 or better on `--bg` and `--panel`) |
| Meaning | `--accent`, `--accent-tint`, `--on-accent` · `--pos` · `--neg` · `--warn` |
| Charts | `--series-1…6` in fixed order · `--series-ref` · `--heat-low/mid/high` |

### Light and dark

The page follows the system. The button in the nav overrides it by setting `data-theme` on `<html>`
(stored as `bondviz-theme`); choosing the system's own theme again drops the override. A small script
in `<head>` applies a stored choice before first paint. Both icons are in the HTML and CSS shows the
right one, so the server never guesses. Dark is its own set of values, not an inversion.

## Primitives (`components/ui/`)

- **`PageHeader`**: page name, what it's for in plain words, a link to the method, page actions.
- **`Figure`**: the unit every page is made of: finding, subtitle, optional controls, content.
- **`Stats` / `Stat`**: a row of headline numbers with a line of context each.
- **`Segmented`**: pick one of a few options (a radio group). **`MultiSelect`**: pick several (checkboxes).
- **`NumberField`, `DateField`, `RangeField`, `SelectField`** (`fields.tsx`): labelled inputs. Number
  and date fields take a range, say what's wrong with a value outside it, and return to the last
  good value on blur. Give a date field a whole row on phones.
- **`ScrollRegion`**: labelled, keyboard-focusable sideways scroll for wide tables.
- **`Skeleton`**: a placeholder the size of what replaces it. **`LoadError`**: what failed, and Try again.
- **`CopyLinkButton`**, **`ExportButtons`**: share the view; download CSV / PNG.

Tables use the `.data-table` class: names left, numbers right, tabular figures.

## Charts (`components/charts/`)

`LineChart`, `CategoryBarChart`, `Heatmap` and `SpreadHistoryChart` share `parts.tsx` (axes, legend,
footer), `useCrosshair` and `ChartReadout`.

- Lines are 2px, bars at most 24px wide with a rounded data end and a square baseline, gridlines are
  solid hairlines. Dashes are only for estimates and what-ifs.
- One y axis, always. Two measures get two charts.
- Series colors are used in order and stay with their entity: a ticker keeps its color when the
  ranking changes. The order was checked for color-vision separation against both backgrounds; if you
  change a value, check it again.
- A legend for two or more series. Text stays in text colors; the mark beside it carries the color.
- Maturity axes use a square-root scale, so 1M to 2Y isn't squeezed into the first few percent.
- Hover, drag or arrow keys read values; the reading is announced through a live region.
- The box a chart measures itself in has `chart-plot` (`contain: inline-size`), so a fixed-width SVG
  can't hold its column open.
- PNG export copies the SVG, resolves the tokens for the current theme, and adds title, legend and
  source. Text in it uses system fonts, because an SVG drawn as an image can't load web fonts.

## Rules

- No raw hex outside `globals.css` and `lib/brand.ts` / `icon.svg`.
- Tailwind v4 utilities live in a layer, and **any unlayered rule in `globals.css` beats all of them**.
  Element styles go in `@layer base`, classes in `@layer components`.
- Grids need `grid-cols-1` as a base and `minmax(0, …)` tracks; an implicit column or a bare `fr`
  can't shrink below its content and pushes phones sideways.
- Controls are 36px tall, 44px on touch; inputs are 16px on touch so iOS doesn't zoom.
- Nothing scrolls sideways from 320px up. Wide tables go in a `ScrollRegion`.
- Color never carries meaning alone: gains and losses have a sign, series have a label.
- List transition properties; never `transition-all`. Reduced motion turns CSS motion off globally.

The browser tests check axe-core and sideways scrolling on every page at two widths, and contrast in
both themes. `lib/chartColors.test.ts`, `brand.test.ts` and `theme.test.ts` cover the rest.

## The assistant's widgets

Generated widgets come from `@nikolayvalev/command-panel`, which has its own tokens (`--vde-*`).
`globals.css` maps them onto the tokens above, so widgets follow the theme.
