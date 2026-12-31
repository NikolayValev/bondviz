import { useId, type ReactNode } from "react";

/**
 * A chart or table with its finding as the title. The title says what the data shows, computed
 * from that data; the subtitle says what is plotted, in what units and for when.
 */
export function Figure({
  title,
  subtitle,
  controls,
  children,
  className = "",
  as: Heading = "h2",
  busy,
}: {
  title: ReactNode;
  subtitle?: ReactNode;
  /** Controls that change this figure only; they sit between the heading and the chart. */
  controls?: ReactNode;
  children: ReactNode;
  className?: string;
  as?: "h2" | "h3";
  busy?: boolean;
}) {
  const id = useId();
  return (
    <section aria-labelledby={id} aria-busy={busy || undefined} className={`min-w-0 border-t border-line-strong pt-4 ${className}`}>
      <Heading id={id} className={Heading === "h2" ? "text-xl sm:text-2xl" : "text-lg"}>
        {title}
      </Heading>
      {subtitle && <p className="mt-1 max-w-[68ch] text-balance text-sm text-muted">{subtitle}</p>}
      {controls && <div className="mt-4 flex flex-wrap items-end gap-x-6 gap-y-4">{controls}</div>}
      <div className="mt-5">{children}</div>
    </section>
  );
}
