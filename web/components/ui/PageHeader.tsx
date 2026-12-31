import Link from "next/link";
import type { ReactNode } from "react";

/** The top of every page: its name, what it's for in plain words, a link to the method behind the
 *  numbers, and page-level actions. */
export function PageHeader({
  title,
  children,
  method,
  actions,
}: {
  title: string;
  /** The introduction: what the page shows and any term a newcomer needs. */
  children: ReactNode;
  /** Section id on the methods page. */
  method?: string;
  actions?: ReactNode;
}) {
  return (
    <header className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between lg:gap-10">
      <div className="max-w-[44rem]">
        <h1 className="text-3xl sm:text-4xl">{title}</h1>
        <p className="mt-3 text-base text-muted sm:text-lg">
          {children}
          {method && (
            <>
              {" "}
              <Link href={`/about#${method}`} className="link whitespace-nowrap">
                How it’s calculated
              </Link>
            </>
          )}
        </p>
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </header>
  );
}
