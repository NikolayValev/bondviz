import type { StockBar } from "@/lib/types";

// Several tickers on one chart: each close series is rebased so its first close in the window is
// 100, which puts a $30 stock and a $3,000 one on the same scale and reads directly as "% since
// the start of the window".

/** Closes as an index, first close = 100, keyed by epoch-ms at UTC midnight (a chart's time x). */
export function rebaseTo100(bars: StockBar[]): [number, number][] {
  const valid = bars.filter((b) => Number.isFinite(b.close) && b.close > 0);
  if (valid.length === 0) return [];
  const base = valid[0].close;
  return valid.map((b) => [Date.parse(b.date), (b.close / base) * 100]);
}

export interface TickerPerformance {
  ticker: string;
  firstDate: string;
  lastClose: number;
  /** Return over the window, decimal (0.05 = +5%). */
  change: number;
  /** Annualized standard deviation of daily log returns, decimal; null with fewer than three closes. */
  volatility: number | null;
  /** Deepest fall from an earlier high within the window, decimal and never positive. */
  maxDrawdown: number;
  /** First bar is after the earliest first bar among the compared tickers (listed mid-window or
   *  missing early data), so its index starts later than the others'. */
  startsLate: boolean;
}

const TRADING_DAYS = 252;

/** Annualized volatility of consecutive closes (sample standard deviation of log returns). */
export function annualizedVolatility(closes: number[]): number | null {
  const r = closes.slice(1).map((c, i) => Math.log(c / closes[i]));
  if (r.length < 2) return null;
  const mean = r.reduce((a, b) => a + b, 0) / r.length;
  return Math.sqrt((r.reduce((a, b) => a + (b - mean) ** 2, 0) / (r.length - 1)) * TRADING_DAYS);
}

/** Largest fall from a running high: −0.2 means 20% below an earlier close. */
export function maxDrawdown(closes: number[]): number {
  let high = -Infinity;
  let worst = 0;
  for (const c of closes) {
    high = Math.max(high, c);
    worst = Math.min(worst, c / high - 1);
  }
  return worst;
}

/** Window return and risk for each ticker with data, best first. */
export function comparePerformance(entries: { ticker: string; bars: StockBar[] }[]): TickerPerformance[] {
  const rows = entries
    .map(({ ticker, bars }) => {
      const valid = bars.filter((b) => Number.isFinite(b.close) && b.close > 0);
      if (valid.length === 0) return null;
      const first = valid[0];
      const last = valid[valid.length - 1];
      const closes = valid.map((b) => b.close);
      return {
        ticker,
        firstDate: first.date,
        lastClose: last.close,
        change: last.close / first.close - 1,
        volatility: annualizedVolatility(closes),
        maxDrawdown: maxDrawdown(closes),
      };
    })
    .filter((r): r is Omit<TickerPerformance, "startsLate"> => r !== null);
  const earliest = rows.reduce((min, r) => (r.firstDate < min ? r.firstDate : min), rows[0]?.firstDate ?? "");
  return rows
    .map((r) => ({ ...r, startsLate: r.firstDate > earliest }))
    .sort((a, b) => b.change - a.change);
}
