import { describe, it, expect } from "vitest";
import { SERIES, PRIMARY, CHANGED, REFERENCE, heatColor } from "@/lib/chartColors";

describe("chartColors", () => {
  it("exposes six series colors, all CSS vars", () => {
    expect(SERIES).toHaveLength(6);
    for (const c of SERIES) expect(c).toMatch(/^var\(--series-\d\)$/);
  });

  it("names the roles used across charts", () => {
    expect([PRIMARY, CHANGED, REFERENCE]).toEqual(["var(--series-1)", "var(--series-2)", "var(--series-ref)"]);
  });
});

describe("heatColor", () => {
  it("runs low → mid → high", () => {
    expect(heatColor(0)).toBe("color-mix(in oklab, var(--heat-mid) 0%, var(--heat-low))");
    expect(heatColor(0.25)).toBe("color-mix(in oklab, var(--heat-mid) 50%, var(--heat-low))");
    expect(heatColor(0.5)).toBe("color-mix(in oklab, var(--heat-high) 0%, var(--heat-mid))");
    expect(heatColor(1)).toBe("color-mix(in oklab, var(--heat-high) 100%, var(--heat-mid))");
  });
  it("clamps out-of-range and non-finite input", () => {
    expect(heatColor(-5)).toBe(heatColor(0));
    expect(heatColor(5)).toBe(heatColor(1));
    expect(heatColor(NaN)).toBe(heatColor(0));
  });
});
