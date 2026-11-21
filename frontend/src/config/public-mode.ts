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
export const IS_PUBLIC_MODE: boolean = IS_SHOWCASE_ONLY || flag(import.meta.env.VITE_PUBLIC_MODE);

/** Public repository URL; when set, "Run it locally" / GitHub links appear. */
export const REPO_URL: string | undefined = import.meta.env.VITE_REPO_URL || undefined;
