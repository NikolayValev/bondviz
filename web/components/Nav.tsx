"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { NAV_LINKS as LINKS } from "@/lib/tools";
import { OPEN_PALETTE_EVENT } from "@/components/CommandPalette";
import { ThemeToggle } from "@/components/ThemeToggle";
import { iconButton } from "@/components/ui/button";

/** The wordmark's glyph: a small upward-sloping curve. */
function Mark() {
  return (
    <svg width="22" height="22" viewBox="0 0 22 22" fill="none" aria-hidden="true">
      <path d="M2.5 17.5C5 9.5 9.5 6 19.5 4.5" stroke="var(--accent)" strokeWidth="2.4" strokeLinecap="round" />
      <path d="M2.5 11.5C6.5 14.5 12 15 19.5 13" stroke="var(--series-ref)" strokeWidth="1.8" strokeLinecap="round" />
    </svg>
  );
}

export function Nav() {
  const pathname = usePathname();
  const [open, setOpen] = useState(false);
  const isActive = (href: string) => pathname === href || pathname.startsWith(href + "/");

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);

  return (
    <header className="sticky top-0 z-30 border-b border-line bg-bg">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-3 focus:z-10 focus:rounded-md focus:bg-raised focus:px-3 focus:py-2 focus:text-sm">
        Skip to content
      </a>
      <nav aria-label="Main" className="mx-auto flex h-14 max-w-6xl items-center justify-between gap-4 px-5 sm:px-6">
        <Link href="/" className="flex items-center gap-2 text-lg font-semibold tracking-tight" onClick={() => setOpen(false)}>
          <Mark />
          BondViz
        </Link>

        <div className="hidden h-full items-stretch text-sm lg:flex">
          {LINKS.map((l) => {
            const active = isActive(l.href);
            return (
              <Link
                key={l.href}
                href={l.href}
                aria-current={active ? "page" : undefined}
                className={`flex items-center whitespace-nowrap border-b-2 border-t-2 border-t-transparent px-2.5 transition-colors ${
                  active ? "border-b-accent font-medium text-text" : "border-b-transparent text-muted hover:text-text"
                }`}
              >
                {l.label}
              </Link>
            );
          })}
        </div>

        <div className="-mr-2 flex items-center">
          <button
            type="button"
            aria-label="Search pages (⌘K)"
            title="Search pages (⌘K)"
            onClick={() => window.dispatchEvent(new Event(OPEN_PALETTE_EVENT))}
            className={iconButton()}
          >
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true">
              <circle cx="11" cy="11" r="6.5" />
              <path d="m20 20-4.2-4.2" />
            </svg>
          </button>
          <ThemeToggle />
          <button
            type="button"
            aria-label={open ? "Close navigation menu" : "Open navigation menu"}
            aria-expanded={open}
            aria-controls="mobile-nav"
            onClick={() => setOpen((v) => !v)}
            className={iconButton("lg:hidden")}
          >
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true">
              {open ? <path d="M18 6 6 18M6 6l12 12" /> : <path d="M4 7h16M4 12h16M4 17h16" />}
            </svg>
          </button>
        </div>
      </nav>

      {open && (
        <div id="mobile-nav" className="menu-drop origin-top border-t border-line lg:hidden">
          <div className="mx-auto grid max-w-6xl grid-cols-2 gap-x-4 px-5 py-2 sm:px-6">
            {LINKS.map((l) => {
              const active = isActive(l.href);
              return (
                <Link
                  key={l.href}
                  href={l.href}
                  aria-current={active ? "page" : undefined}
                  onClick={() => setOpen(false)}
                  className={`-mx-3 flex h-11 items-center rounded-md px-3 transition-colors ${
                    active ? "bg-accent-tint font-medium text-accent" : "text-muted hover:bg-panel hover:text-text"
                  }`}
                >
                  {l.label}
                </Link>
              );
            })}
          </div>
        </div>
      )}
    </header>
  );
}
