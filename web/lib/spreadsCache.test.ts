import { describe, it, expect, vi, afterEach } from "vitest";
import { loadSpreads, __resetSpreadsCache } from "@/lib/spreadsCache";

afterEach(() => {
  __resetSpreadsCache();
  vi.restoreAllMocks();
});

describe("loadSpreads", () => {
  it("fetches once and shares the result across concurrent callers", async () => {
    const body = JSON.stringify({ points: [{ date: "2020-01-01", s10y3m: -0.1, s2s10s: 0 }] });
    const fetchMock = vi.fn(async () => new Response(body, { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);

    const [a, b] = await Promise.all([loadSpreads(), loadSpreads()]);
    expect(a).toBe(b); // same shared array
    expect(a).toEqual({ points: [{ date: "2020-01-01", s10y3m: -0.1, s2s10s: 0 }], missingYears: [] });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it.each([
    ["the network fails", async () => { throw new Error("net"); }],
    ["the feed is down", async () => new Response(JSON.stringify({ points: [] }), { status: 503 })],
    ["there are no days", async () => new Response(JSON.stringify({ points: [] }), { status: 200 })],
  ])("rejects when %s, and a later call retries", async (_, failing) => {
    vi.stubGlobal("fetch", vi.fn(failing));
    await expect(loadSpreads()).rejects.toThrow();

    const ok = vi.fn(async () => new Response(JSON.stringify({ points: [{ date: "2020-01-01", s10y3m: 1, s2s10s: 1 }], missingYears: [2004] })));
    vi.stubGlobal("fetch", ok);
    await expect(loadSpreads()).resolves.toMatchObject({ missingYears: [2004] });
    expect(ok).toHaveBeenCalledTimes(1);
  });
});
