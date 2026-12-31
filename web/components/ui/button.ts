/** Class names for buttons and links that look like buttons. 44px tall on touch screens. */
const BASE =
  "relative inline-flex shrink-0 items-center justify-center gap-2 whitespace-nowrap rounded-md text-sm font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50";

const VARIANT = {
  primary: "bg-accent px-4 text-on-accent hover:bg-[color-mix(in_srgb,var(--accent)_88%,var(--text))]",
  secondary: "border border-control bg-bg px-3.5 text-text hover:bg-panel",
  quiet: "px-2.5 text-muted hover:bg-panel hover:text-text",
  /** An action that reads as a link; its hover background sticks out past the text. */
  inline: "-mx-2.5 px-2.5 text-accent hover:bg-accent-tint",
} as const;

export function button(variant: keyof typeof VARIANT = "secondary", className = ""): string {
  return `${BASE} h-9 pointer-coarse:h-11 ${VARIANT[variant]} ${className}`;
}

/** A square button holding one icon; give it an aria-label. */
export function iconButton(className = ""): string {
  return `${BASE} size-9 pointer-coarse:size-11 text-muted hover:bg-panel hover:text-text ${className}`;
}
