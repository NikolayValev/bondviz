// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { THEME_KEY, THEME_SCRIPT, toggleTheme } from "@/lib/theme";

const root = document.documentElement;
const system = (dark: boolean) => vi.stubGlobal("matchMedia", () => ({ matches: dark }));
/** Run the inline <head> script the way the browser does. */
const boot = () => new Function(THEME_SCRIPT)();

beforeEach(() => {
  localStorage.clear();
  delete root.dataset.theme;
});
afterEach(() => vi.unstubAllGlobals());

describe("theme", () => {
  it("overrides the system, then goes back to following it", () => {
    system(true);
    expect(toggleTheme()).toBe("light");
    expect(root.dataset.theme).toBe("light");
    expect(localStorage.getItem(THEME_KEY)).toBe("light");
    expect(toggleTheme()).toBe("dark");
    expect(root.dataset.theme).toBeUndefined();
    expect(localStorage.getItem(THEME_KEY)).toBeNull();
  });

  it("restores a stored choice before paint and ignores anything else", () => {
    boot();
    expect(root.dataset.theme).toBeUndefined();
    localStorage.setItem(THEME_KEY, "purple");
    boot();
    expect(root.dataset.theme).toBeUndefined();
    localStorage.setItem(THEME_KEY, "dark");
    boot();
    expect(root.dataset.theme).toBe("dark");
  });
});
