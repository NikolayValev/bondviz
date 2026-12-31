import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { __resetTreasuryRows, loadTreasuryRows } from "@/lib/treasuryRows";

const row = (daysAgo: number) => ({ date: new Date(Date.now() - daysAgo * 86_400_000).toISOString().slice(0, 10), BC_10YEAR: 5 });
const respond = (body: unknown, status = 200) => vi.fn(async () => new Response(JSON.stringify(body), { status }));

beforeEach(__resetTreasuryRows);
afterEach(() => vi.unstubAllGlobals());

describe("loadTreasuryRows", () => {
  it("fetches a window once and serves shorter windows from it", async () => {
    const fetch = respond({ rows: [row(400), row(20), row(1)] });
    vi.stubGlobal("fetch", fetch);
    expect(await loadTreasuryRows(745)).toHaveLength(3);
    expect(await loadTreasuryRows(745)).toHaveLength(3);
    expect(await loadTreasuryRows(30)).toHaveLength(2);
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it.each([
    ["an error status", respond({ rows: [] }, 503)],
    ["no rows", respond({ rows: [] })],
  ])("rejects on %s and tries again next time", async (_, failing) => {
    vi.stubGlobal("fetch", failing);
    await expect(loadTreasuryRows(30)).rejects.toThrow();
    vi.stubGlobal("fetch", respond({ rows: [row(1)] }));
    expect(await loadTreasuryRows(30)).toHaveLength(1);
  });
});
