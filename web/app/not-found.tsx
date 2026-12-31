import Link from "next/link";
import { button } from "@/components/ui/button";
import { TOOLS } from "@/lib/tools";

export const metadata = { title: "Page not found" };

export default function NotFound() {
  return (
    <div className="grid grid-cols-1 gap-x-16 gap-y-12 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
      <section>
        <h1 className="text-3xl sm:text-4xl">There’s no page at this address</h1>
        <p className="mt-3 max-w-[60ch] text-lg text-muted">The link may be old or mistyped. Everything on the site is listed here.</p>
        <Link href="/" className={button("primary", "mt-6")}>
          Go to the home page
        </Link>
      </section>
      <nav aria-label="All pages">
        <ul className="divide-y divide-line border-y border-line">
          {TOOLS.map((t) => (
            <li key={t.href}>
              <Link href={t.href} className="block py-2.5 text-accent hover:underline">
                {t.title}
              </Link>
            </li>
          ))}
        </ul>
      </nav>
    </div>
  );
}
