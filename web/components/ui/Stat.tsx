import type { ReactNode } from "react";

type Tone = "neutral" | "pos" | "neg";
const TONE: Record<Tone, string> = { neutral: "text-text", pos: "text-pos", neg: "text-neg" };

/** A row of headline numbers. */
export function Stats({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <dl className={`grid grid-cols-2 gap-x-6 gap-y-6 sm:grid-cols-[repeat(auto-fit,minmax(9rem,1fr))] ${className}`}>{children}</dl>;
}

/** One headline number: what it is, the value, and a line of context. */
export function Stat({ label, value, sub, tone = "neutral" }: { label: ReactNode; value: ReactNode; sub?: ReactNode; tone?: Tone }) {
  return (
    <div className="min-w-0">
      <dt className="text-sm text-muted">{label}</dt>
      <dd className={`mt-1 text-2xl font-semibold tracking-tight ${TONE[tone]}`}>{value}</dd>
      {sub != null && <dd className="mt-1 text-sm text-muted">{sub}</dd>}
    </div>
  );
}
