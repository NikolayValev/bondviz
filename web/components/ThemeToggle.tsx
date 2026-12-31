"use client";
import { iconButton } from "@/components/ui/button";
import { toggleTheme } from "@/lib/theme";

/** Light/dark switch. Both icons are rendered and CSS shows the right one, so the server's HTML
 *  never disagrees with the visitor's theme. */
export function ThemeToggle() {
  return (
    <button type="button" aria-label="Switch between light and dark" title="Switch between light and dark" onClick={() => toggleTheme()} className={iconButton()}>
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <path className="dark:hidden" d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5Z" />
        <g className="hidden dark:inline">
          <circle cx="12" cy="12" r="4" />
          <path d="M12 3v1.5M12 19.5V21M3 12h1.5M19.5 12H21M5.6 5.6l1.1 1.1M17.3 17.3l1.1 1.1M18.4 5.6l-1.1 1.1M6.7 17.3l-1.1 1.1" />
        </g>
      </svg>
    </button>
  );
}
