import { pageMetadata } from "@/lib/site";

// The one list of tools in the app. Nav, Home, the search palette, the sitemap and per-page
// metadata all read it, so adding a page is one entry here (plus the route itself).

export type ToolGroup = "Rates" | "Risk" | "More";

export interface Tool {
  href: string;
  /** Short label for the nav. */
  nav: string;
  /** Full name: the page's <h1> and <title>. */
  title: string;
  /** The question the page answers, shown on Home. */
  question: string;
  /** One or two sentences: the page's meta description and the fallback blurb on Home. */
  description: string;
  group: ToolGroup;
}

export const TOOLS: Tool[] = [
  {
    href: "/yield-curve",
    nav: "Yield curve",
    title: "Yield curve",
    question: "How has the curve moved?",
    description: "Today’s Treasury curve against any date in the past two years, what a parallel, twist or butterfly shock would do, and the zero and forward rates behind it.",
    group: "Rates",
  },
  {
    href: "/carry",
    nav: "Carry",
    title: "Carry and roll-down",
    question: "What does each maturity earn if rates don’t move?",
    description: "Carry, roll-down and repo financing for every Treasury maturity, with the breakeven yield rise and breakeven repo rate.",
    group: "Rates",
  },
  {
    href: "/signal",
    nav: "Recession signal",
    title: "Recession signal",
    question: "Is the curve warning of a recession?",
    description: "The 3m10y and 2s10s spreads every trading day since 1990 against NBER recessions: each inversion, what followed it and how long it took.",
    group: "Rates",
  },
  {
    href: "/pca",
    nav: "Curve factors",
    title: "Curve factors",
    question: "What drives the curve from day to day?",
    description: "Principal component analysis of daily Treasury yield changes: how much of each day’s move is level, slope and curvature.",
    group: "Rates",
  },
  {
    href: "/pricing",
    nav: "Bond pricing",
    title: "Bond pricing",
    question: "What happens to a bond when yields rise?",
    description: "Price any fixed-coupon bond, accrued interest included, and see its duration, convexity, DV01, key-rate risk, rate scenarios and holding-period return.",
    group: "Risk",
  },
  {
    href: "/portfolio",
    nav: "Portfolio",
    title: "Portfolio risk",
    question: "Where on the curve is a portfolio exposed?",
    description: "Combine bonds into a portfolio and see its duration, DV01 and key-rate risk, then test it against a shift in yields.",
    group: "Risk",
  },
  {
    href: "/stocks",
    nav: "Stocks",
    title: "Stock comparison",
    question: "How have these stocks done against each other?",
    description: "Up to six U.S. tickers rebased to 100 over the same period, with return, volatility and drawdown.",
    group: "More",
  },
  {
    href: "/command-panel",
    nav: "Assistant",
    title: "Chart assistant",
    question: "Can I just ask for a chart?",
    description: "Describe a chart in plain English; a language model builds it from this site’s live data, and you can pin it to a dashboard.",
    group: "More",
  },
];

export const TOOL_GROUPS: ToolGroup[] = ["Rates", "Risk", "More"];

/** Nav menu: every tool, then the methods page. */
export const NAV_LINKS: { href: string; label: string }[] = [
  ...TOOLS.map((t) => ({ href: t.href, label: t.nav })),
  { href: "/about", label: "Methods" },
];

export function toolByHref(href: string): Tool {
  const tool = TOOLS.find((t) => t.href === href);
  if (!tool) throw new Error(`No tool registered for ${href}`);
  return tool;
}

/** Next.js `metadata` for a tool's page wrapper (title, description, canonical, previews). */
export function toolMetadata(href: string) {
  const tool = toolByHref(href);
  return pageMetadata({ title: tool.title, description: tool.description, path: tool.href });
}
