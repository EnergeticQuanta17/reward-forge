import { defineConfig, devices } from "@playwright/test";

const testPort = Number(process.env.PLAYWRIGHT_PORT ?? 4173);

export default defineConfig({
  testDir: "./e2e",
  // Specs parked in e2e/_disabled cover retired pages; keep them out of the default run.
  testIgnore: ["**/_disabled/**"],
  fullyParallel: true,
  // Most specs share one live dev backend (single uvicorn process). Unbounded parallelism
  // (half the CPU cores) queued its requests past the 30s page timeout; 4 workers keeps the
  // suite fast without flaky page-load timeouts. Override with PLAYWRIGHT_WORKERS.
  workers: Number(process.env.PLAYWRIGHT_WORKERS ?? 4),
  forbidOnly: Boolean(process.env.CI),
  retries: process.env.CI ? 2 : 0,
  reporter: "list",
  outputDir: "../output/playwright-test",
  expect: {
    timeout: 10_000,
  },
  use: {
    baseURL: `http://127.0.0.1:${testPort}`,
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"] },
    },
  ],
  webServer: {
    command: `npm run dev -- --host 127.0.0.1 --port ${testPort} --strictPort`,
    url: `http://127.0.0.1:${testPort}`,
    reuseExistingServer: true,
    timeout: 120_000,
  },
});
