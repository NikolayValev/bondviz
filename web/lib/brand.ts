// Literal values of the light-theme color tokens in app/globals.css, for renderers that can't
// read CSS variables (the Open Graph image is drawn by Satori, outside the page). Everything that
// renders in the browser keeps using var(--…); brand.test.ts fails if these drift.

export const BRAND_HEX = {
  bg: "#fcfdfe",
  text: "#141b26",
  muted: "#4b5768",
  line: "#dfe5ec",
  accent: "#1b5fae",
  seriesRef: "#8492a5",
} as const;

/** The page background per color scheme, for the browser's own chrome (viewport.themeColor). */
export const THEME_BG = { light: "#fcfdfe", dark: "#11161e" } as const;
