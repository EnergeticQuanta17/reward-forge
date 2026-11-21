import { expect, test } from "@playwright/test";
import {
  capabilitiesFixture,
  draftContractFixture,
  activeForgeFixture,
} from "./fixtures/forge/fixtures";

test.describe("Reward Forge end-to-end flow", () => {
  test("composer -> draft contract -> run execution -> cards & reflection -> validation report -> promote", async ({
    page,
  }) => {
    // Intercept backend API routes
    await page.route("**/api/forge/capabilities", async (route) => {
      // A real engine must be ready; the offline fixture engine is not selectable in the UI.
      await route.fulfill({ json: { ...capabilitiesFixture, engines: { anthropic: { ready: true } } } });
    });

    await page.route("**/api/forge/draft", async (route) => {
      await route.fulfill({
        status: 201,
        json: draftContractFixture,
      });
    });

    let forgeState = {
      ...draftContractFixture,
    };

    await page.route("**/api/forge", async (route) => {
      if (route.request().method() === "POST") {
        await route.fulfill({
          status: 201,
          json: { id: "forge-test-123", status: "awaiting_approval" },
        });
      } else {
        await route.fulfill({ json: [forgeState] });
      }
    });

    await page.route("**/api/forge/forge-test-123", async (route) => {
      await route.fulfill({ json: forgeState });
    });

    await page.route("**/api/forge/forge-test-123/contract", async (route) => {
      forgeState = { ...activeForgeFixture, status: "completed" };
      await route.fulfill({ json: { status: "contract_approved" } });
    });

    await page.route("**/api/forge/forge-test-123/start", async (route) => {
      forgeState = { ...activeForgeFixture, status: "completed" };
      await route.fulfill({ json: { status: "started" } });
    });

    await page.route("**/api/forge/**/promote", async (route) => {
      await route.fulfill({
        json: {
          status: "promoted",
          policy_id: "pol_test_12345",
          artifact: { id: "pol_test_12345", name: "Candidate G0-C1 (CartPole-v1)" },
        },
      });
    });

    // 1. Visit Forge Home
    await page.goto("/forge");
    await expect(page.getByRole("heading", { name: /Reward Forge/i })).toBeVisible();

    // 2. Fill in goal description in the composer
    const textarea = page.locator("#forge-goal");
    await textarea.fill("Keep the pole balanced vertically while staying centered at x=0");

    // 3. Turn off autopilot so the contract review step is shown, then draft
    await page.getByText("Advanced options").click();
    await page.getByRole("checkbox", { name: /Autopilot/i }).uncheck();
    await page.getByRole("button", { name: /Draft reward functions/i }).click();

    // 4. Verify contract review screen
    await expect(page.getByText(/Review · /i)).toBeVisible();
    await expect(page.getByText(/Squared deviation from center/i)).toBeVisible();
    await expect(page.getByText(/Candidate G0-C1/i).first()).toBeVisible();

    // Now transition state to completed to inspect cards, reflections, and report
    forgeState = { ...activeForgeFixture };

    // 5. Approve and launch
    await page.getByRole("button", { name: /^Start$/ }).click();

    // 6. Verify candidate cards and flags on run screen
    await page.goto("/forge/forge-test-123");
    await page.getByRole("tab", { name: /Candidates/i }).click();
    await expect(page.getByText(/Candidate G0-C1/i).first()).toBeVisible();
    await expect(page.getByText(/Candidate G0-C2/i).first()).toBeVisible();
    await expect(page.getByText(/oscillation cheating/i).first()).toBeVisible();

    // 7. Verify LLM Reflection Feed
    await expect(page.getByRole("heading", { name: /Reflections/i })).toBeVisible();
    await expect(page.getByText(/^Generation 1$/i).last()).toBeVisible();
    // Verdict chips show candidate labels, not raw ids.
    await expect(page.getByText("Candidate G0-C1:")).toBeVisible();
    await expect(page.getByText("Candidate G0-C2:")).toBeVisible();
    await expect(page.getByText(/promising/i).first()).toBeVisible();

    // 8. Inspect Validation Report Tab
    await page.getByRole("tab", { name: /^Report$/i }).click();
    await expect(page.getByText(/^Validated/).first()).toBeVisible();
    // Plain-language verdict up top; the precise headline (CI, seeds) sits under "How confident is this?".
    await expect(page.getByRole("heading", { name: /Forge.s reward beat the default/i })).toBeVisible();
    await expect(page.getByText(/Winner vs default reward/i)).toBeVisible();
    await page.getByText("How confident is this?").click();
    await expect(page.getByText(/Forge reward beat the default reward on fitness/i).first()).toBeVisible();

    // 10. Click Promote to Policy Library
    const promoteBtn = page.getByRole("button", { name: /Promote winner/i }).first();
    await expect(promoteBtn).toBeVisible();
    await promoteBtn.click();
    await expect(page.getByRole("button", { name: /^Promoted$/ })).toBeVisible();
  });
});
