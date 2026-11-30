import { expect, test } from "@playwright/test";

/**
 * Smoke test for the zero-backend static build (`npm run build:showcase`).
 * Serve dist/ with an SPA fallback, then:
 *   STATIC_SITE_URL=http://127.0.0.1:5201/ npx playwright test showcase-static
 * For a subpath build (VITE_BASE_PATH=/rl-studio/) pass STATIC_SITE_URL=http://host:port/rl-studio/
 * Uses the real exported bundles in public/showcase (no fixtures).
 */
const site = process.env.STATIC_SITE_URL;
test.skip(!site, "set STATIC_SITE_URL to a served showcase-only build");

const url = (p: string) => new URL(p, site!.endsWith("/") ? site! : `${site}/`).toString();

test.describe("static showcase-only site", () => {
  test("landing, showcase deep link and 404 work without a backend", async ({ page }) => {
    const errors: string[] = [];
    const apiCalls: string[] = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("request", (r) => {
      if (/\/(api|backend)\//.test(new URL(r.url()).pathname)) apiCalls.push(r.url());
    });

    await page.goto(url(""));
    await expect(page.getByRole("heading", { level: 1 })).toContainText(/Describe a behavior/i);
    await expect(page.locator("video").first()).toBeVisible();

    await page.goto(url("showcase/halfcheetah-backflips"));
    await expect(page.getByRole("heading", { level: 1 })).toContainText(/backflips/i);
    await expect(page.getByText(/Re-run score|Validated/i).first()).toBeVisible();

    await page.goto(url("definitely/not/a/page"));
    await expect(page.getByRole("heading", { level: 1 })).toHaveText(/Page not found/i);

    // Operator routes must not render the studio in a static build.
    await page.goto(url("dashboard"));
    await expect(page.getByRole("heading", { level: 1 })).toHaveText(/Page not found/i);

    expect(errors).toEqual([]);
    expect(apiCalls).toEqual([]);
  });

  test("every media file referenced by a listed showcase resolves", async ({ page, request }) => {
    for (const slug of ["halfcheetah-backflips", "hopper-hop-backwards", "halfcheetah-front-leg-lift", "go1-trot-backwards-v2"]) {
      const res = await request.get(url(`showcase/${slug}/report.json`));
      expect(res.ok(), slug).toBeTruthy();
      expect((await res.json()).forge_id).toMatch(/^forge_/);
    }
    await page.goto(url("showcase"));
    const bad: string[] = [];
    page.on("response", (r) => {
      if (r.status() >= 400) bad.push(`${r.status()} ${r.url()}`);
    });
    await page.waitForTimeout(1500);
    expect(bad).toEqual([]);
  });
});
