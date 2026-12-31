"use client";
import { useCallback, useEffect, useState } from "react";
import { loadTreasuryRows } from "@/lib/treasuryRows";
import type { YieldRow } from "@/lib/types";

/** Daily Treasury curves for the past `days`, oldest first: null while loading. `error` is true
 *  when there is nothing to show, and `retry` asks again. */
export function useTreasuryRows(days: number): { rows: YieldRow[] | null; error: boolean; retry: () => void } {
  const [attempt, setAttempt] = useState(0);
  // Each result remembers the request it answers, so a changed window shows loading again and a
  // late answer to an old request is ignored.
  const [result, setResult] = useState<{ key: string; rows: YieldRow[] | null } | null>(null);
  const key = `${days}/${attempt}`;

  useEffect(() => {
    let current = true;
    loadTreasuryRows(days).then(
      (rows) => current && setResult({ key, rows }),
      () => current && setResult({ key, rows: null }),
    );
    return () => {
      current = false;
    };
  }, [days, key]);

  const done = result?.key === key ? result : null;
  const retry = useCallback(() => setAttempt((n) => n + 1), []);
  return { rows: done?.rows ?? null, error: done !== null && done.rows === null, retry };
}
