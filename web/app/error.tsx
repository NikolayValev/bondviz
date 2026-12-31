"use client";
import Link from "next/link";
import { useEffect } from "react";
import { button } from "@/components/ui/button";

// Route-level error boundary: catches render errors in any page under the root layout, so a
// failure shows this panel (with nav and footer intact) instead of a blank screen.
export default function Error({
  error,
  unstable_retry,
}: {
  error: Error & { digest?: string };
  unstable_retry: () => void;
}) {
  useEffect(() => {
    console.error(error);
  }, [error]);

  return (
    <div role="alert">
      <h1 className="text-3xl sm:text-4xl">This page didn’t load</h1>
      <p className="mt-3 max-w-[60ch] text-lg text-muted">Something went wrong while building it. Trying again usually works; the other pages aren’t affected.</p>
      <div className="mt-6 flex flex-wrap gap-2">
        <button type="button" onClick={() => unstable_retry()} className={button("primary")}>
          Try again
        </button>
        <Link href="/" className={button("secondary")}>
          Go to the home page
        </Link>
      </div>
      {error.digest && <p className="mt-6 text-sm text-faint">Reference for a bug report: {error.digest}</p>}
    </div>
  );
}
