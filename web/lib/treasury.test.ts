import { describe, it, expect, vi, afterEach } from "vitest";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { parseTreasuryXml, fetchLatestTreasuryRow, fetchTreasuryYear, toIsoDate } from "@/lib/treasury";
import { fetchTreasuryRange } from "@/lib/treasuryYears";

const xml = readFileSync(
  fileURLToPath(new URL("../test/fixtures/treasury-sample.xml", import.meta.url)),
  "utf-8",
);

describe("parseTreasuryXml", () => {
  it("extracts sorted rows with numeric BC_* fields", () => {
    const rows = parseTreasuryXml(xml);
    expect(rows).toHaveLength(2);
    expect(rows[0].date).toBe("2025-01-02");
    expect(rows[0].BC_10YEAR).toBe(4.5);
    expect(rows[1].date).toBe("2025-01-03");
  });
  it("returns [] for empty/garbage input", () => {
    expect(parseTreasuryXml("<feed></feed>")).toEqual([]);
  });
});

describe("timezone safety", () => {
  const original = process.env.TZ;
  afterEach(() => {
    process.env.TZ = original;
  });
  it.each(["Asia/Tokyo", "Pacific/Kiritimati", "America/Los_Angeles", "UTC"])(
    "keeps the feed's calendar date when the server runs in %s",
    (tz) => {
      process.env.TZ = tz;
      const rows = parseTreasuryXml(xml);
      expect(rows.map((r) => r.date)).toEqual(["2025-01-02", "2025-01-03"]);
    },
  );
});

describe("toIsoDate", () => {
  it("takes the calendar date from ISO-like strings", () => {
    expect(toIsoDate("2025-01-03T00:00:00")).toBe("2025-01-03");
    expect(toIsoDate("2024-12-31")).toBe("2024-12-31");
  });
  it("rejects impossible and unparseable dates", () => {
    expect(toIsoDate("2025-02-30T00:00:00")).toBeNull();
    expect(toIsoDate("not a date")).toBeNull();
  });
});

describe("fetchTreasuryYear", () => {
  afterEach(() => vi.restoreAllMocks());
  it("fetches and parses the year feed", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(xml, { status: 200 })));
    const rows = await fetchTreasuryYear(2025);
    expect(rows).toHaveLength(2);
  });
  it("throws on non-OK responses", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("", { status: 500 })));
    await expect(fetchTreasuryYear(2025)).rejects.toThrow();
  });
});

describe("the turn of the year", () => {
  /** A feed that has 2025 but answers any other year with an error, as it does before a year's first curve. */
  const only2025 = () =>
    vi.stubGlobal("fetch", vi.fn(async (url: string) => (url.endsWith("=2025") ? new Response(xml) : new Response("", { status: 404 }))));
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("falls back to last year's final curve until the new year has one", async () => {
    vi.useFakeTimers({ now: new Date("2026-01-02T08:00:00Z") });
    only2025();
    expect(await fetchTreasuryYear(2026)).toEqual([]);
    expect((await fetchLatestTreasuryRow()).date).toBe("2025-01-03");
  });

  it("doesn't report a year that hasn't started as missing", async () => {
    vi.useFakeTimers({ now: new Date("2026-01-02T08:00:00Z") });
    only2025();
    const { rows, missingYears } = await fetchTreasuryRange("2025-01-01", "2026-01-02");
    expect(rows).toHaveLength(2);
    expect(missingYears).toEqual([]);
  });

  it("still fails later in the year, instead of passing off old data as the latest", async () => {
    vi.useFakeTimers({ now: new Date("2026-01-06T08:00:00Z") });
    only2025();
    await expect(fetchLatestTreasuryRow()).rejects.toThrow("2026");
    expect((await fetchTreasuryRange("2025-01-01", "2026-01-06")).missingYears).toEqual([2026]);
  });
});
