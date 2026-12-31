"use client";
import { useEffect, useMemo, useRef, useState } from "react";
import { Figure } from "@/components/ui/Figure";
import { LoadError } from "@/components/ui/LoadError";
import { PageHeader } from "@/components/ui/PageHeader";
import { CopyLinkButton } from "@/components/ui/CopyLinkButton";
import { button } from "@/components/ui/button";
import { ExportButtons } from "@/components/ui/ExportButtons";
import { INPUT } from "@/components/ui/fields";
import { ScrollRegion } from "@/components/ui/ScrollRegion";
import { Segmented } from "@/components/ui/Segmented";
import { Skeleton } from "@/components/ui/Skeleton";
import { LineChart, Series } from "@/components/charts/LineChart";
import { useUrlState } from "@/components/useUrlState";
import { SERIES } from "@/lib/chartColors";
import { dayLabel, localIsoDate, shiftMonths } from "@/lib/dates";
import { money, money0, signedPct } from "@/lib/format";
import { comparePerformance, rebaseTo100 } from "@/lib/relativePerformance";
import { StockBar } from "@/lib/types";
import { oneOf, text, type Schema } from "@/lib/urlState";

interface CacheEntry {
  configured: boolean;
  bars: StockBar[];
  error?: string;
}

const LOOKBACKS = [
  { label: "1 month", value: "1M", months: 1 },
  { label: "3 months", value: "3M", months: 3 },
  { label: "6 months", value: "6M", months: 6 },
  { label: "1 year", value: "1Y", months: 12 },
];

const URL_DEFAULTS = { tickers: "AAPL, MSFT, GOOGL", lookback: "3M", active: "" };
const URL_SCHEMA: Schema<typeof URL_DEFAULTS> = {
  tickers: text(80),
  lookback: oneOf(LOOKBACKS.map((l) => l.value)),
  active: text(12),
};

/** One line per ticker on the comparison chart, so at most one per series color. */
const MAX_COMPARE = SERIES.length;
const SOURCE = "Source: Polygon.io daily closes, adjusted for splits";

const cacheKeyOf = (ticker: string, from: string, to: string) => `${ticker}|${from}|${to}`;

function parseTickers(s: string): string[] {
  return [...new Set(s.split(",").map((t) => t.trim().toUpperCase()).filter(Boolean))];
}

export function StocksClient() {
  const [url, setUrl, shareUrl] = useUrlState(URL_SCHEMA, URL_DEFAULTS);
  const lookback = LOOKBACKS.find((l) => l.value === url.lookback) ?? LOOKBACKS[1];
  const [cache, setCache] = useState<Record<string, CacheEntry>>({});
  // Bumped by "Try again" to re-run the fetch effect for tickers that failed (e.g. rate limited).
  const [attempt, setAttempt] = useState(0);
  const retryFailed = () => {
    setCache((prev) => Object.fromEntries(Object.entries(prev).filter(([, e]) => !e.error)));
    setAttempt((n) => n + 1);
  };

  const tickers = useMemo(() => parseTickers(url.tickers), [url.tickers]);
  const activeTicker = tickers.includes(url.active) ? url.active : (tickers[0] ?? null);

  // Recomputed only when the period changes, so the fetch effect has stable deps.
  const { from, to } = useMemo(() => {
    const today = localIsoDate();
    return { from: shiftMonths(today, -lookback.months), to: today };
  }, [lookback.months]);

  // Every compared ticker is fetched (plus the active one, which may sit past the cap).
  const compared = useMemo(() => tickers.slice(0, MAX_COMPARE), [tickers]);
  const wanted = useMemo(
    () => (activeTicker && !compared.includes(activeTicker) ? [...compared, activeTicker] : compared),
    [compared, activeTicker],
  );

  // The fetch effect reads the cache through a ref so that cache writes don't re-run it; it only
  // reacts to a new ticker list or window. Results are cached per ticker and window, and requests
  // in flight are remembered so a re-run never asks twice.
  const cacheRef = useRef(cache);
  useEffect(() => {
    cacheRef.current = cache;
  }, [cache]);
  const inFlight = useRef(new Set<string>());
  const settled = useRef(false);

  useEffect(() => {
    const missing = wanted.filter((t) => {
      const key = cacheKeyOf(t, from, to);
      // A failed load isn't final: it's tried again whenever the list, the window or "Try again" changes.
      return (!cacheRef.current[key] || cacheRef.current[key].error) && !inFlight.current.has(key);
    });
    if (missing.length === 0) return;
    // Wait for typing to pause so partial symbols ("MS", "MSF") aren't fetched against Polygon's
    // 5-calls-a-minute free tier. The first load goes at once; the re-render that swaps in a
    // shared link's tickers after hydration clears this timer before it fires.
    const id = window.setTimeout(
      () => {
        settled.current = true;
        for (const t of missing) {
          const key = cacheKeyOf(t, from, to);
          inFlight.current.add(key);
          fetch(`/api/stocks/aggregates?ticker=${encodeURIComponent(t)}&from=${from}&to=${to}`)
            .then((r) => r.json())
            .then((d) =>
              setCache((prev) => ({
                ...prev,
                [key]: { configured: d.configured ?? true, bars: d.bars ?? [], error: d.error },
              })),
            )
            .catch(() =>
              setCache((prev) => ({ ...prev, [key]: { configured: true, bars: [], error: "the request failed" } })),
            )
            .finally(() => inFlight.current.delete(key));
        }
      },
      settled.current ? 500 : 0,
    );
    return () => window.clearTimeout(id);
  }, [wanted, from, to, attempt]);

  const entry = activeTicker ? cache[cacheKeyOf(activeTicker, from, to)] : undefined;
  const notConfigured = entry !== undefined && !entry.configured;

  const comparison = useMemo(() => {
    const entries = compared.map((ticker) => ({ ticker, entry: cache[cacheKeyOf(ticker, from, to)] }));
    if (entries.some((e) => !e.entry)) return null;
    const loaded = entries.filter((e) => !e.entry.error && e.entry.bars.length > 0);
    const colorOf = (t: string) => SERIES[compared.indexOf(t) % SERIES.length];
    return {
      series: loaded.map<Series>((e) => ({ id: e.ticker, label: e.ticker, color: colorOf(e.ticker), points: rebaseTo100(e.entry.bars) })),
      ranking: comparePerformance(loaded.map((e) => ({ ticker: e.ticker, bars: e.entry.bars }))).map((r) => ({ ...r, color: colorOf(r.ticker) })),
      failed: entries.filter((e) => e.entry.error).map((e) => `${e.ticker} (${e.entry.error})`),
      empty: entries.filter((e) => !e.entry.error && e.entry.bars.length === 0).map((e) => e.ticker),
    };
  }, [compared, cache, from, to]);

  const over = `over ${lookback.label}`;
  const best = comparison?.ranking[0];
  const worst = comparison?.ranking.at(-1);

  return (
    <div className="space-y-14">
      <PageHeader title="Stock comparison" method="stocks" actions={<CopyLinkButton getUrl={shareUrl} />}>
        Put up to six U.S. stocks on one scale and compare what they returned, how much they swung, and how far they fell on the way.
      </PageHeader>

      <div className="flex flex-wrap items-end gap-x-6 gap-y-4">
        <div className="w-full sm:w-80">
          <label htmlFor="tickers" className="mb-1.5 block text-sm text-muted">
            Tickers, separated by commas
          </label>
          <input
            id="tickers"
            type="text"
            autoCapitalize="characters"
            autoComplete="off"
            spellCheck={false}
            value={url.tickers}
            onChange={(e) => setUrl({ tickers: e.target.value })}
            className={INPUT}
          />
        </div>
        <Segmented label="Period" options={LOOKBACKS} value={lookback.value} onChange={(v) => setUrl({ lookback: v })} />
      </div>

      {tickers.length === 0 ? (
        <p className="rounded-lg bg-panel px-5 py-8 text-center text-muted">Type a ticker, such as AAPL, to see its price history.</p>
      ) : notConfigured ? (
        // As tall as the loading placeholder, so the footer stays put when this replaces it.
        <div className="min-h-[32rem]">
          <div className="rounded-lg bg-panel px-5 py-4">
            <p className="font-medium">Stock prices aren’t connected here.</p>
            <p className="mt-1 max-w-[60ch] text-sm text-muted">
              This copy of the site has no Polygon.io key. To turn stock data on, set <code>POLYGON_API_KEY</code> on the server. Every other page works without it.
            </p>
          </div>
        </div>
      ) : !comparison ? (
        <div role="status" aria-label="Loading stock prices">
          <Skeleton className="h-[32rem]" />
        </div>
      ) : (
        <Figure
          title={
            !best || !worst
              ? "No prices for these tickers"
              : comparison.ranking.length === 1
                ? `${best.ticker} returned ${signedPct(best.change)} ${over}`
                : `${best.ticker} did best ${over} at ${signedPct(best.change)}, ${worst.ticker} worst at ${signedPct(worst.change)}`
          }
          subtitle="Each closing price is shown as an index that starts at 100, so the lines compare returns, not price levels. Dividends aren’t included."
        >
          {comparison.series.length > 0 && (
            <div className="grid grid-cols-1 items-start gap-x-12 gap-y-8 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
              <LineChart
                ariaLabel={`Closing prices of ${comparison.series.map((s) => s.label).join(", ")} indexed to 100 ${over}`}
                exportTitle={`Stock comparison ${lookback.value}`}
                series={comparison.series}
                xType="time"
                yLabel="Index, start = 100"
                height={340}
                source={SOURCE}
              />
              <ScrollRegion label="Return and risk by ticker">
                <table className="data-table">
                  <caption className="sr-only">Return and risk {over}</caption>
                  <thead>
                    <tr>
                      <th scope="col">Ticker</th>
                      <th scope="col">Return</th>
                      <th scope="col">Volatility</th>
                      <th scope="col">Worst fall</th>
                      <th scope="col">Last close</th>
                    </tr>
                  </thead>
                  <tbody>
                    {comparison.ranking.map((r) => (
                      <tr key={r.ticker}>
                        <th scope="row">
                          <span className="mr-2 inline-block size-2.5 rounded-full" style={{ background: r.color }} aria-hidden="true" />
                          {r.ticker}
                          {r.startsLate && <span aria-hidden="true"> *</span>}
                        </th>
                        <td className={r.change >= 0 ? "text-pos" : "text-neg"}>{signedPct(r.change)}</td>
                        <td>{r.volatility === null ? "–" : `${(r.volatility * 100).toFixed(0)}%`}</td>
                        <td>{r.maxDrawdown === 0 ? "0%" : `−${Math.abs(r.maxDrawdown * 100).toFixed(1)}%`}</td>
                        <td>${money(r.lastClose)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="mt-3 text-sm whitespace-normal text-muted">
                  Volatility is annualized from daily returns. Worst fall is the deepest drop from an earlier close in the period.
                </p>
              </ScrollRegion>
            </div>
          )}
          <div className="mt-4 space-y-2 text-sm text-muted">
            {comparison.ranking.some((r) => r.startsLate) && <p>* Its prices start later than the others’, so its index starts at 100 on its own first day.</p>}
            {comparison.empty.length > 0 && <p>No prices for {comparison.empty.join(", ")}. Check the spelling of the ticker.</p>}
            {comparison.failed.length > 0 && (
              <p className="flex flex-wrap items-center gap-x-3 gap-y-1">
                <span>Couldn’t load {comparison.failed.join(", ")}.</span>
                <button type="button" onClick={retryFailed} className={button("secondary")}>
                  Try again
                </button>
              </p>
            )}
            {tickers.length > MAX_COMPARE && <p>The chart compares the first {MAX_COMPARE} tickers. Pick any of the others below to see its prices.</p>}
          </div>
        </Figure>
      )}

      {activeTicker && !notConfigured && (
        <Detail
          ticker={activeTicker}
          tickers={tickers}
          onPick={(v) => setUrl({ active: v })}
          entry={entry}
          period={lookback.value}
          onRetry={retryFailed}
        />
      )}
    </div>
  );
}

/** One ticker's own prices: the latest ten days, with the whole period in the CSV. */
function Detail({
  ticker,
  tickers,
  onPick,
  entry,
  period,
  onRetry,
}: {
  ticker: string;
  tickers: string[];
  onPick: (t: string) => void;
  entry: CacheEntry | undefined;
  period: string;
  onRetry: () => void;
}) {
  const bars = entry?.bars ?? [];
  const last = bars.at(-1);
  return (
    <Figure
      title={last ? `${ticker} closed at $${money(last.close)} on ${dayLabel(last.date)}` : `${ticker} daily prices`}
      subtitle="The latest ten trading days. The CSV has the whole period."
      controls={tickers.length > 1 && <Segmented label="Ticker" options={tickers.map((t) => ({ label: t, value: t }))} value={ticker} onChange={onPick} />}
    >
      {!entry ? (
        <div role="status" aria-label={`Loading ${ticker}`}>
          <Skeleton className="h-80" />
        </div>
      ) : entry.error ? (
        <LoadError what={`${ticker} prices`} detail={`The price source said: ${entry.error}.`} onRetry={onRetry} />
      ) : bars.length === 0 ? (
        <p className="text-muted">No prices for {ticker} in this period. Check the spelling of the ticker.</p>
      ) : (
        <>
          <ScrollRegion label={`Recent daily prices of ${ticker}`}>
            <table className="data-table">
              <thead>
                <tr>
                  {["Date", "Open", "High", "Low", "Close", "Volume"].map((h) => (
                    <th key={h} scope="col">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {bars
                  .slice(-10)
                  .reverse()
                  .map((b) => (
                    <tr key={b.date}>
                      <th scope="row" className="font-normal!">
                        {dayLabel(b.date)}
                      </th>
                      <td>{money(b.open)}</td>
                      <td>{money(b.high)}</td>
                      <td>{money(b.low)}</td>
                      <td className="font-semibold">{money(b.close)}</td>
                      <td>{money0(b.volume)}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </ScrollRegion>
          <div className="mt-2 flex justify-end">
            <ExportButtons
              title={`${ticker} daily prices ${period}`}
              csv={() => ({
                columns: ["Date", "Open", "High", "Low", "Close", "Volume", "VWAP"],
                rows: bars.map((b) => [b.date, b.open, b.high, b.low, b.close, b.volume, b.vwap]),
              })}
            />
          </div>
        </>
      )}
    </Figure>
  );
}
