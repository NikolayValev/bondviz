// Light/dark theme. The page follows the system until the visitor picks one; the pick is stored
// and set as data-theme on <html>, which app/globals.css reads through color-scheme.

export type Theme = "light" | "dark";

export const THEME_KEY = "bondviz-theme";

/** Runs in <head> before first paint, so a stored choice never flashes the other theme. */
export const THEME_SCRIPT = `try{var t=localStorage.getItem("${THEME_KEY}");if(t==="light"||t==="dark")document.documentElement.dataset.theme=t}catch(e){}`;

const systemTheme = (): Theme => (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");

/** Switch to the other theme. Landing back on the system's own drops the override, so the page
 *  goes back to following it. */
export function toggleTheme(): Theme {
  const root = document.documentElement;
  const current = (root.dataset.theme as Theme | undefined) ?? systemTheme();
  const next: Theme = current === "dark" ? "light" : "dark";
  const followSystem = next === systemTheme();
  if (followSystem) delete root.dataset.theme;
  else root.dataset.theme = next;
  try {
    if (followSystem) localStorage.removeItem(THEME_KEY);
    else localStorage.setItem(THEME_KEY, next);
  } catch {
    // Storage can be blocked; the choice then lasts for this page view.
  }
  return next;
}
