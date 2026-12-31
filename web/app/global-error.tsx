"use client";
import "./globals.css";
import { button } from "@/components/ui/button";

// Last-resort boundary for errors in the root layout itself. It replaces the layout, so it
// brings its own <html>/<body> and keeps to plain markup.
export default function GlobalError({ unstable_retry }: { error: Error & { digest?: string }; unstable_retry: () => void }) {
  return (
    <html lang="en">
      <body>
        <title>BondViz didn’t load</title>
        <main role="alert" className="mx-auto max-w-xl px-5 py-20">
          <h1 className="text-3xl">BondViz didn’t load</h1>
          <p className="mt-3 text-muted">An unexpected error stopped the site from starting.</p>
          <button type="button" onClick={() => unstable_retry()} className={button("primary", "mt-6")}>
            Try again
          </button>
        </main>
      </body>
    </html>
  );
}
