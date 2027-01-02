import { test, expect, type Page } from "@playwright/test";
import { readFileSync } from "node:fs";
import { mockApis } from "./mocks";

// The interactions the README promises, end to end in a real browser. Keyboard-driven, so they
// run once, on the desktop project.
test.skip(({ isMobile }) => isMobile, "keyboard flows run on desktop");

test.beforeEach(async ({ page }) => {
  await mockApis(page);
});

/** Go to a page and wait until React has taken it over. That happens shortly after the load event,
 *  and until then the page looks ready but ignores clicks and keys. */
async function open(page: Page, path: string) {
  await page.goto(path);
  await page.waitForFunction(() => Object.keys(document.querySelector("nav button") ?? {}).some((k) => k.startsWith("__react")));
}

/** The figure whose title matches, scrolled into view, and its first chart once mounted. */
async function figure(page: Page, title: RegExp) {
  const box = page.getByRole("region", { name: title }).first();
  await box.scrollIntoViewIfNeeded();
  const svg = box.locator("svg[role=img]").first();
  await expect(svg).toBeVisible();
  return { box, svg };
}

test("⌘K / Ctrl-K jumps to a tool", async ({ page }) => {
  await open(page, "/");
  const search = page.getByRole("combobox", { name: "Search pages" });
  // The shortcut is attached in an effect, a moment after React takes over.
  await expect(async () => {
    await page.keyboard.press("Control+k");
    await expect(search).toBeVisible({ timeout: 1000 });
  }).toPass();
  await search.fill("carry");
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/\/carry$/);
  await expect(page.getByRole("heading", { level: 1, name: "Carry and roll-down" })).toBeVisible();
});

test("the theme button overrides the system theme and sticks", async ({ page }) => {
  const background = () => page.evaluate(() => getComputedStyle(document.body).backgroundColor);
  await open(page, "/pricing");
  const light = await background();
  await page.getByRole("button", { name: /dark/i }).click();
  await expect.poll(background).not.toBe(light);
  const dark = await background();
  await page.reload();
  expect(await background()).toBe(dark);
});

test("a shared link restores the curve shock", async ({ page }) => {
  await open(page, "/yield-curve?shock=twist&bp=100");
  await expect(page.getByRole("combobox", { name: "Move" })).toHaveValue("twist");
  await expect(page.getByRole("radio", { name: "100 bp" })).toBeChecked();
  await expect(page.getByRole("heading", { name: /^A 100 bp twist would cost the 30Y Treasury/ })).toBeVisible();
  await page.getByRole("combobox", { name: "Move" }).selectOption("butterfly");
  await expect(page).toHaveURL(/shock=butterfly/);
});

test("pricing inputs live in the URL", async ({ page }) => {
  await open(page, "/pricing?coupon=3&years=30&yield=4.5");
  await expect(page.getByRole("spinbutton", { name: "Coupon" })).toHaveValue("3");
  await expect(page.getByRole("spinbutton", { name: "Maturity", exact: true })).toHaveValue("30");
  // PV of a 3% semiannual 30-year bond at a 4.5% bond-equivalent yield.
  await expect(page.getByRole("heading", { name: "This bond is worth 75.44 per 100 of face value" })).toBeVisible();
});

test("a bond with exact dates is quoted clean and costs accrued interest on top", async ({ page }) => {
  // The November 2036 note, 50 days into its coupon period. Figures agree with QuantLib.
  await open(page, "/pricing?term=dates&settle=2027-01-04&mat=2036-11-15&coupon=4.25&yield=5.21");
  await expect(page.getByRole("heading", { name: "This bond is quoted at 92.66 and costs 93.25 with accrued interest" })).toBeVisible();
  await expect(page.getByText("50 of 181 days")).toBeVisible();

  const maturity = page.getByLabel("Maturity", { exact: true });
  await maturity.fill("2026-11-15");
  await expect(page.getByText("Enter a date after settlement.")).toBeVisible();
  await maturity.fill("2037-01-04"); // settles on a coupon date: nothing has accrued
  await expect(page.getByRole("heading", { name: /^This bond is worth 92\.\d\d per 100 of face value$/ })).toBeVisible();
  await expect(page).toHaveURL(/mat=2037-01-04/);

  // Back to years keeps the bond's length.
  await page.getByRole("region", { name: "Bond terms" }).getByRole("radio", { name: "Years" }).check();
  await expect(page.getByRole("spinbutton", { name: "Maturity", exact: true })).toHaveValue("10");
});

test("an impossible input is explained and the last good one kept", async ({ page }) => {
  await open(page, "/pricing");
  const maturity = page.getByRole("spinbutton", { name: "Maturity", exact: true });
  await maturity.fill("900");
  await expect(page.getByText(/^Enter a number from/)).toBeVisible();
  await maturity.blur();
  await expect(maturity).toHaveValue("10");
});

test("a chart reads its values by keyboard", async ({ page }) => {
  await open(page, "/yield-curve");
  const { box, svg } = await figure(page, /since Oct \d+, 2025$/);
  await svg.focus();
  await page.keyboard.press("End");
  await expect(box.locator("[aria-live]").first()).toHaveText(/^30Y: Oct 13, 2026 5\.56%, Oct \d+, 2025 .+%/);
  await page.keyboard.press("Escape");
  await expect(box.locator(".crosshair")).toHaveCount(0);
});

test("the heatmap reads date and maturity by keyboard", async ({ page }) => {
  await open(page, "/yield-curve");
  const { box, svg } = await figure(page, /^Two years of curves/);
  await svg.focus();
  await page.keyboard.press("ArrowRight");
  await expect(box.locator("[aria-live]")).toHaveText("Oct 13, 2026, 1M: 4.10%");
  await page.keyboard.press("ArrowUp");
  await expect(box.locator("[aria-live]")).toHaveText("Oct 13, 2026, 2M: 4.15%");
});

test("a table downloads as CSV", async ({ page }) => {
  await open(page, "/carry");
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: /^Download .* data as CSV$/ }).last().click(),
  ]);
  expect(download.suggestedFilename()).toMatch(/^bondviz-carry-.*\d{4}-\d{2}-\d{2}\.csv$/);
  const text = readFileSync(await download.path(), "utf-8");
  expect(text.slice(1).split("\r\n")[0]).toBe(
    "Maturity,Yield (%),Income (bps),Roll-down (bps),Repo cost (bps),Net (bps),Breakeven rise (bps),Breakeven repo (%)",
  );
});

test("a chart downloads as a PNG", async ({ page }) => {
  await open(page, "/yield-curve");
  const { box } = await figure(page, /since Oct \d+, 2025$/);
  const [download] = await Promise.all([page.waitForEvent("download"), box.getByRole("button", { name: /as PNG$/ }).first().click()]);
  const png = readFileSync(await download.path());
  expect(png.subarray(1, 4).toString()).toBe("PNG");
  expect(png.readUInt32BE(16)).toBeGreaterThan(1000); // width: drawn at two pixels per CSS pixel
});

test("the feed being down is said plainly, and Try again recovers", async ({ page }) => {
  let down = true;
  await page.route("**/api/treasury/range**", (r) => (down ? r.fulfill({ status: 503, json: { error: "unavailable" } }) : r.fallback()));
  await open(page, "/carry");
  await expect(page.getByText("Couldn’t load Treasury yields.")).toBeVisible();
  down = false;
  await page.getByRole("button", { name: "Try again" }).click();
  await expect(page.getByRole("heading", { name: /earns the most over 3 months/ })).toBeVisible();
});

test("a portfolio is edited, repriced and shared by link", async ({ page }) => {
  await open(page, "/portfolio");
  await expect(page.getByRole("listitem", { name: "10-year note" })).toBeVisible();
  await page.getByRole("button", { name: "Remove 30-year bond" }).click();
  await expect(page.getByRole("listitem", { name: "30-year bond" })).toHaveCount(0);
  await page.getByRole("button", { name: "Add a bond" }).click();
  await expect(page.getByRole("textbox", { name: "Name of bond 4" })).toHaveValue("Bond 4");
  await expect(page).toHaveURL(/\?/);
  const title = await page.getByRole("heading", { name: /for every basis point yields rise$/ }).textContent();
  await page.reload();
  await expect(page.getByRole("heading", { name: title ?? "" })).toBeVisible();
});

test("the recession signal lists inversion periods with what followed", async ({ page }) => {
  await open(page, "/signal");
  await expect(page.getByText(/the curve has inverted in five separate periods/)).toBeVisible();
  const table = page.getByRole("table").filter({ hasText: "What followed" });
  await expect(table.getByText(/Recession from Dec 2007/)).toBeVisible();
  await expect(table.getByText(/Too early to tell/)).toBeVisible();
});

test("stocks compares tickers from a common start", async ({ page }) => {
  await open(page, "/stocks?tickers=AAPL,MSFT,GOOGL");
  const table = page.getByRole("table", { name: /Return and risk over 3 months/ });
  await expect(table.getByRole("row")).toHaveCount(4);
});
