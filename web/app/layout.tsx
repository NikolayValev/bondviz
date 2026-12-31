import type { Metadata, Viewport } from "next";
import { Public_Sans } from "next/font/google";
import "./globals.css";
import { Nav } from "@/components/Nav";
import { CommandPalette } from "@/components/CommandPalette";
import { THEME_BG } from "@/lib/brand";
import { AUTHOR, SOURCE_URL, TREASURY_URL, rootMetadata } from "@/lib/site";
import { THEME_SCRIPT } from "@/lib/theme";

// Public Sans was drawn for U.S. government sites, a fitting voice for Treasury data, and has
// both proportional and tabular figures.
const publicSans = Public_Sans({ subsets: ["latin"], variable: "--font-public-sans", display: "swap" });

export const metadata: Metadata = rootMetadata;

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: THEME_BG.light },
    { media: "(prefers-color-scheme: dark)", color: THEME_BG.dark },
  ],
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    // The inline script may set data-theme before React hydrates.
    <html lang="en" className={publicSans.variable} suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} />
      </head>
      <body className="flex min-h-svh flex-col">
        <Nav />
        <CommandPalette />
        <main id="main" tabIndex={-1} className="mx-auto w-full max-w-6xl flex-1 px-5 py-10 outline-none sm:px-6 sm:py-14">
          {children}
        </main>
        <footer className="border-t border-line">
          <div className="mx-auto flex max-w-6xl flex-col gap-3 px-5 py-8 text-sm text-muted sm:px-6 lg:flex-row lg:justify-between">
            <p className="max-w-[60ch]">
              Yields from the{" "}
              <a href={TREASURY_URL} target="_blank" rel="noreferrer" className="link">
                U.S. Treasury
              </a>
              , stock prices from Polygon.io. For education and research, not investment advice.
            </p>
            <p>
              Built by{" "}
              <a href={AUTHOR.url} className="link">
                {AUTHOR.name}
              </a>
              . The{" "}
              <a href={SOURCE_URL} target="_blank" rel="noreferrer" className="link">
                source is on GitHub
              </a>
              .
            </p>
          </div>
        </footer>
      </body>
    </html>
  );
}
