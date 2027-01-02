"use client";
import { useId, useState, type ReactNode } from "react";

/** Shared look of text-like inputs: 16px on touch screens, so iOS doesn't zoom in. */
export const INPUT =
  "h-9 pointer-coarse:h-11 w-full min-w-0 rounded-md border border-control bg-raised px-3 text-sm pointer-coarse:text-base tabular-nums text-text placeholder:text-faint disabled:opacity-60";

/** How often a bond pays: yearly, twice a year (as Treasuries do) or quarterly. */
export const COUPONS_A_YEAR = ([1, 2, 4] as const).map((n) => ({ label: String(n), value: n }));

const LABEL = "mb-1.5 block text-sm text-muted";

/** A number with its unit. Typing is free-form; only valid numbers reach `onChange`, and leaving
 *  the field tidies it back to the current value. */
export function NumberField({
  label,
  value,
  onChange,
  unit,
  min,
  max,
  step,
  hint,
  labelClass = "",
  className = "",
}: {
  label: string;
  value: number;
  onChange: (v: number) => void;
  unit?: string;
  min?: number;
  max?: number;
  step?: number;
  hint?: ReactNode;
  /** Extra classes for the label, e.g. to hide it where a table header names the column. */
  labelClass?: string;
  className?: string;
}) {
  const id = useId();
  const [draft, setDraft] = useState<string | null>(null);
  const inRange = (v: number) => Number.isFinite(v) && (min === undefined || v >= min) && (max === undefined || v <= max);
  const bad = draft !== null && (draft.trim() === "" || !inRange(Number(draft)));
  return (
    <div className={`min-w-0 ${className}`}>
      <label htmlFor={id} className={`${LABEL} ${labelClass}`}>
        {label}
      </label>
      <div className="relative">
        <input
          id={id}
          type="number"
          inputMode="decimal"
          min={min}
          max={max}
          step={step}
          value={draft ?? value}
          aria-invalid={bad || undefined}
          aria-describedby={bad || hint ? `${id}-hint` : undefined}
          onChange={(e) => {
            setDraft(e.target.value);
            const v = Number(e.target.value);
            if (e.target.value.trim() !== "" && inRange(v)) onChange(v);
          }}
          onBlur={() => setDraft(null)}
          className={`${INPUT} ${unit ? (unit.length > 2 ? "pr-14" : "pr-8") : ""} aria-invalid:border-neg`}
        />
        {unit && (
          <span aria-hidden="true" className="pointer-events-none absolute inset-y-0 right-3 flex items-center text-sm text-faint">
            {unit}
          </span>
        )}
      </div>
      {(bad || hint) && (
        <p id={`${id}-hint`} className={`mt-1.5 text-sm ${bad ? "text-neg" : "text-muted"}`}>
          {bad ? rangeText(min, max) : hint}
        </p>
      )}
    </div>
  );
}

function rangeText(min?: number, max?: number): string {
  if (min !== undefined && max !== undefined) return `Enter a number from ${min.toLocaleString("en-US")} to ${max.toLocaleString("en-US")}.`;
  if (min !== undefined) return `Enter ${min.toLocaleString("en-US")} or more.`;
  return "Enter a number.";
}

/** A calendar date. As with NumberField, only dates in range reach `onChange`; `error` says what's
 *  wrong with one that isn't. */
export function DateField({
  label,
  value,
  onChange,
  min,
  max,
  error,
  className = "",
}: {
  label: string;
  /** ISO dates, "YYYY-MM-DD". */
  value: string;
  onChange: (v: string) => void;
  min: string;
  max: string;
  error: string;
  className?: string;
}) {
  const id = useId();
  const [draft, setDraft] = useState<string | null>(null);
  const inRange = (v: string) => v >= min && v <= max; // ISO dates sort as text
  const bad = draft !== null && !inRange(draft);
  return (
    <div className={`min-w-0 ${className}`}>
      <label htmlFor={id} className={LABEL}>
        {label}
      </label>
      <input
        id={id}
        type="date"
        required
        min={min}
        max={max}
        value={draft ?? value}
        aria-invalid={bad || undefined}
        aria-describedby={bad ? `${id}-hint` : undefined}
        onChange={(e) => {
          setDraft(e.target.value);
          if (inRange(e.target.value)) onChange(e.target.value);
        }}
        onBlur={() => setDraft(null)}
        className={`${INPUT} pr-2 aria-invalid:border-neg`}
      />
      {bad && (
        <p id={`${id}-hint`} className="mt-1.5 text-sm text-neg">
          {error}
        </p>
      )}
    </div>
  );
}

/** A slider with its value beside the label. */
export function RangeField({
  label,
  value,
  onChange,
  min,
  max,
  step,
  format,
  className = "",
}: {
  label: string;
  value: number;
  onChange: (v: number) => void;
  min: number;
  max: number;
  step: number;
  format: (v: number) => string;
  className?: string;
}) {
  const id = useId();
  return (
    <div className={`min-w-0 ${className}`}>
      <div className="flex items-baseline justify-between gap-4">
        <label htmlFor={id} className="text-sm text-muted">
          {label}
        </label>
        <output htmlFor={id} className="text-base font-semibold tabular-nums">
          {format(value)}
        </output>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        aria-valuetext={format(value)}
        onChange={(e) => onChange(Number(e.target.value))}
        className="mt-1 h-9 w-full cursor-pointer pointer-coarse:h-11"
      />
    </div>
  );
}

export function SelectField<T extends string | number>({
  label,
  value,
  options,
  onChange,
  labelClass = "",
  className = "",
}: {
  label: string;
  value: T;
  options: { label: string; value: T }[];
  onChange: (v: T) => void;
  labelClass?: string;
  className?: string;
}) {
  const id = useId();
  return (
    <div className={`min-w-0 ${className}`}>
      <label htmlFor={id} className={`${LABEL} ${labelClass}`}>
        {label}
      </label>
      <select
        id={id}
        value={String(value)}
        onChange={(e) => {
          const next = options.find((o) => String(o.value) === e.target.value);
          if (next) onChange(next.value);
        }}
        className={INPUT}
      >
        {options.map((o) => (
          <option key={String(o.value)} value={String(o.value)}>
            {o.label}
          </option>
        ))}
      </select>
    </div>
  );
}
