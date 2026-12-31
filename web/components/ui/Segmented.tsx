"use client";
import { useId } from "react";

export interface SegmentedOption<T extends string | number> {
  label: string;
  value: T;
}

interface Common<T extends string | number> {
  options: SegmentedOption<T>[];
  /** Names the group for screen readers, and shows above it unless `hideLabel`. */
  label: string;
  hideLabel?: boolean;
}

const OPTION =
  "relative inline-flex h-9 pointer-coarse:h-11 cursor-pointer items-center whitespace-nowrap rounded-md px-3 text-sm transition-colors has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-accent";
/** The real control, stretched over its label so clicks, focus and arrow keys are the browser's own. */
const INPUT = "absolute inset-0 cursor-pointer appearance-none rounded-md outline-none";

function Group({ label, hideLabel, id, role, children }: { label: string; hideLabel?: boolean; id: string; role: string; children: React.ReactNode }) {
  return (
    <div role={role} aria-labelledby={id} className="min-w-0">
      <div id={id} className={hideLabel ? "sr-only" : "mb-1.5 text-sm text-muted"}>
        {label}
      </div>
      <div className="flex flex-wrap gap-1">{children}</div>
    </div>
  );
}

/** Pick one option. Native radio buttons, so arrow keys move the choice. */
export function Segmented<T extends string | number>({ options, label, hideLabel, value, onChange }: Common<T> & { value: T; onChange: (next: T) => void }) {
  const id = useId();
  return (
    <Group id={id} role="radiogroup" label={label} hideLabel={hideLabel}>
      {options.map((o) => {
        const on = o.value === value;
        return (
          <label key={String(o.value)} className={`${OPTION} ${on ? "bg-accent font-medium text-on-accent" : "text-muted hover:bg-panel hover:text-text"}`}>
            <input type="radio" name={id} checked={on} onChange={() => onChange(o.value)} className={INPUT} />
            <span className="pointer-events-none">{o.label}</span>
          </label>
        );
      })}
    </Group>
  );
}

/** Pick any number of options. */
export function MultiSelect<T extends string | number>({ options, label, hideLabel, value, onChange }: Common<T> & { value: T[]; onChange: (next: T[]) => void }) {
  const id = useId();
  return (
    <Group id={id} role="group" label={label} hideLabel={hideLabel}>
      {options.map((o) => {
        const on = value.includes(o.value);
        return (
          <label
            key={String(o.value)}
            className={`${OPTION} border ${on ? "border-accent bg-accent-tint font-medium text-accent" : "border-line text-muted hover:bg-panel hover:text-text"}`}
          >
            <input
              type="checkbox"
              checked={on}
              onChange={() => onChange(on ? value.filter((v) => v !== o.value) : [...value, o.value])}
              className={INPUT}
            />
            <span className="pointer-events-none">{o.label}</span>
          </label>
        );
      })}
    </Group>
  );
}
