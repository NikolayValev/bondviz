import { describe, it, expect } from "vitest";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { BRAND_HEX, THEME_BG } from "@/lib/brand";

const css = readFileSync(fileURLToPath(new URL("../app/globals.css", import.meta.url)), "utf-8");
const TOKEN: Record<keyof typeof BRAND_HEX, string> = {
  bg: "--bg",
  text: "--text",
  muted: "--muted",
  line: "--line",
  accent: "--accent",
  seriesRef: "--series-ref",
};

/** A token's [light, dark] pair as written in globals.css. */
function pair(token: string): string[] {
  const m = new RegExp(`\\s${token}:\\s*light-dark\\((#[0-9a-f]{6}), (#[0-9a-f]{6})\\)`).exec(css);
  return m ? [m[1], m[2]] : [];
}

/** WCAG contrast ratio of two hex colors. */
function contrast(a: string, b: string): number {
  const lum = (h: string) => {
    const [r, g, b] = [1, 3, 5]
      .map((i) => parseInt(h.slice(i, i + 2), 16) / 255)
      .map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  };
  const [hi, lo] = [lum(a), lum(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

describe("brand colors", () => {
  it.each(Object.entries(TOKEN))("%s matches %s in globals.css", (key, token) => {
    expect(pair(token)[0]).toBe(BRAND_HEX[key as keyof typeof BRAND_HEX]);
  });
  it("matches the page background in both schemes", () => {
    expect(pair("--bg")).toEqual([THEME_BG.light, THEME_BG.dark]);
  });
});

describe.each([["light", 0], ["dark", 1]] as const)("%s theme contrast", (_, mode) => {
  const at = (token: string) => pair(token)[mode];
  it.each(["--text", "--muted", "--faint", "--accent", "--pos", "--neg", "--warn"])("%s is readable on every surface", (token) => {
    for (const surface of ["--bg", "--panel", "--raised"]) {
      expect(contrast(at(token), at(surface)), surface).toBeGreaterThanOrEqual(4.5);
    }
  });
  it("text on the accent and on its tint is readable", () => {
    expect(contrast(at("--on-accent"), at("--accent"))).toBeGreaterThanOrEqual(4.5);
    expect(contrast(at("--accent"), at("--accent-tint"))).toBeGreaterThanOrEqual(4.5);
  });
  it.each(["--control", "--series-1", "--series-2", "--series-3", "--series-4", "--series-5", "--series-6", "--series-ref"])(
    "%s is visible against the page",
    (token) => expect(contrast(at(token), at("--bg"))).toBeGreaterThanOrEqual(3),
  );
});
