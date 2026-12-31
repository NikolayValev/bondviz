import { button } from "@/components/ui/button";

/** Says what couldn't be loaded and offers another try. */
export function LoadError({ what, detail, onRetry }: { what: string; detail?: string | null; onRetry: () => void }) {
  return (
    <div role="alert" className="flex flex-wrap items-center justify-between gap-4 rounded-lg bg-panel px-5 py-4">
      <div className="max-w-[60ch]">
        <p className="font-medium">Couldn’t load {what}.</p>
        <p className="mt-0.5 text-sm text-muted">{detail || "The data source may be slow to answer. Trying again usually works."}</p>
      </div>
      <button type="button" onClick={onRetry} className={button("secondary")}>
        Try again
      </button>
    </div>
  );
}
