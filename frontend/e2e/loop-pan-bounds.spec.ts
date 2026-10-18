import { expect, test } from "@playwright/test";

for (const width of [390, 768, 1487]) {
  test(`background pan cannot lose the diagram at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 1100 });
    await page.goto("/dashboard?setup=graph");
    for (const expanded of [false, true]) {
      if (expanded) await page.getByRole("button", { name: "Configure Reward", exact: true }).click();
      await page.waitForTimeout(700);
      for (const zoomed of [false, true]) {
        if (zoomed) {
          for (let i = 0; i < 3; i++) await page.getByRole("button", { name: "Zoom in", exact: true }).click();
          await page.waitForTimeout(300);
        }
        for (const [dx, dy] of [[1800, 0], [-1800, 0], [0, 1800], [0, -1800]]) {
          const surface = page.locator(".cycle-flow-surface");
          await surface.scrollIntoViewIfNeeded();
          const start = await page.evaluate(() => {
            const box = document.querySelector(".cycle-flow-surface")!.getBoundingClientRect();
            for (const fx of [.02, .98, .5, .25, .75]) for (const fy of [.02, .98, .5, .25, .75]) {
              const x = box.left + box.width * fx, y = box.top + box.height * fy;
              if (document.elementFromPoint(x, y)?.matches(".react-flow__pane")) return { x, y };
            }
            return null;
          });
          expect(start, "drag starts on actual background, never a zoomed card").not.toBeNull();
          await page.mouse.move(start!.x, start!.y);
          await page.mouse.down();
          await page.mouse.move(start!.x + dx, start!.y + dy, { steps: 12 });
          await page.mouse.up();
          const visibleArea = await page.evaluate(() => {
            const canvas = document.querySelector(".cycle-flow-surface")!.getBoundingClientRect();
            return [...document.querySelectorAll(".cycle-node")].reduce((area, node) => {
              const card = node.getBoundingClientRect();
              return area + Math.max(0, Math.min(canvas.right, card.right) - Math.max(canvas.left, card.left)) * Math.max(0, Math.min(canvas.bottom, card.bottom) - Math.max(canvas.top, card.top));
            }, 0);
          });
          expect(visibleArea).toBeGreaterThan(5000);
        }
        await page.getByRole("button", { name: "Fit view", exact: true }).click();
        await page.waitForTimeout(300);
      }
    }
    await page.screenshot({ path: `../output/loop-pan-bounded-${width}.png`, fullPage: true });
  });
}
