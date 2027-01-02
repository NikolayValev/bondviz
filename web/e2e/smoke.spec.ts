import { test, expect } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";
import { mockApis, walkPage } from "./mocks";

// Every route, at desktop and phone width (the two projects in playwright.config.ts): it renders
// its heading, logs no errors, never scrolls sideways, and has no axe-core WCAG 2.1 AA or
// best-practice violations with all of its charts mounted, nor any contrast failure in the other
// color theme. This is what backs the README's accessibility claim.
const ROUTES: [path: string, heading: string][] = [
  ["/", "See what the Treasury curve is doing, and what it does to a bond"],
  ["/yield-curve", "Yield curve"],
  ["/carry", "Carry and roll-down"],
  ["/signal", "Recession signal"],
  ["/pca", "Curve factors"],
  ["/pricing", "Bond pricing"],
  ["/pricing?term=dates&settle=2027-01-04&mat=2036-11-15", "Bond pricing"],
  ["/portfolio", "Portfolio risk"],
  ["/stocks", "Stock comparison"],
  ["/command-panel", "Chart assistant"],
  ["/about", "Methods"],
  ["/styleguide", "Design system"],
  ["/no-such-page", "There’s no page at this address"],
];

for (const [path, heading] of ROUTES) {
  test(`${path} renders cleanly and passes axe`, async ({ page }) => {
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (m) => {
      // The 404 route's own status line is expected.
      if (m.type() === "error" && !(path === "/no-such-page" && m.text().includes("404"))) errors.push(m.text());
    });
    await mockApis(page);
    await page.goto(path);
    await expect(page.getByRole("heading", { level: 1, name: heading })).toBeVisible();
    await page.waitForLoadState("networkidle");
    await walkPage(page);

    const [content, viewport] = await page.evaluate(() => [document.documentElement.scrollWidth, document.documentElement.clientWidth]);
    expect(content).toBeLessThanOrEqual(viewport);

    const { violations } = await new AxeBuilder({ page })
      .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "best-practice"])
      .analyze();
    expect(violations.map((v) => `${v.id} (${v.nodes.length}): ${v.help}`)).toEqual([]);

    // Styles settle a frame or two after the switch; wait for the new page color before measuring.
    const background = () => page.evaluate(() => getComputedStyle(document.body).backgroundColor);
    const before = await background();
    await page.emulateMedia({ colorScheme: test.info().project.use.colorScheme === "dark" ? "light" : "dark", reducedMotion: "reduce" });
    await expect.poll(background).not.toBe(before);
    await page.waitForTimeout(150);
    const contrast = await new AxeBuilder({ page }).withRules(["color-contrast"]).analyze();
    expect(contrast.violations.flatMap((v) => v.nodes.map((n) => `${n.html}: ${n.any[0]?.message}`))).toEqual([]);
    expect(errors).toEqual([]);
  });
}
