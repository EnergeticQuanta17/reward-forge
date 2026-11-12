/** Verbose client logging, off by default. Enable with `localStorage.debug = "1"` in a dev build. */
export function debugLog(...args: unknown[]) {
  if (!import.meta.env.DEV) return;
  try {
    if (!window.localStorage.getItem("debug")) return;
  } catch {
    return;
  }
  console.log(...args);
}
