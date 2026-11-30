/**
 * Public-deployment switches. Read once at build time.
 *
 * - VITE_SHOWCASE_ONLY=1 : zero-backend build (Landing + recorded showcases only).
 * - VITE_PUBLIC_MODE=1   : read-only curated studio for a public site. Hides operator
 *                          chrome (connection/agent badges, delete/promote actions, raw ids,
 *                          session ids) and internal tools (Lab, Experiments) from navigation.
 *
 * Showcase-only implies public mode.
 */
const flag = (v: unknown) => v === "1" || v === "true";

export const IS_SHOWCASE_ONLY: boolean = flag(import.meta.env.VITE_SHOWCASE_ONLY);
/**
 * A browser holding the owner token (Settings > Owner access) leaves public mode on the live-studio
 * build so operator controls appear. The token is checked by the backend, not here; saving or clearing
 * it reloads the page so this constant is re-evaluated.
 */
const hasOwnerToken = (() => {
  try {
    return !!localStorage.getItem("rls_admin_token");
  } catch {
    return false;
  }
})();
export const IS_PUBLIC_BUILD: boolean = IS_SHOWCASE_ONLY || flag(import.meta.env.VITE_PUBLIC_MODE);
export const IS_PUBLIC_MODE: boolean = IS_SHOWCASE_ONLY || (IS_PUBLIC_BUILD && !hasOwnerToken);

/** Public repository URL; when set, "Run it locally" / GitHub links appear. */
export const REPO_URL: string | undefined = import.meta.env.VITE_REPO_URL || undefined;
