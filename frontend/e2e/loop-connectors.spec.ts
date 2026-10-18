import { expect, test } from "@playwright/test";

for (const width of [390, 768, 1487]) {
  test(`connector labels clear the cards at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 1100 });
    await page.addInitScript(() => {
      localStorage.setItem("rl-studio-theme", "light");
      localStorage.setItem("rl-playground-training-state", JSON.stringify({ selectedEnvironment: "Pendulum-v1", selectedAlgorithm: "PPO" }));
    });
    await page.goto("/dashboard?setup=graph");
    for (const expanded of [false, true]) {
      if (expanded) await page.getByRole("button", { name: "Configure Reward", exact: true }).click();
      await page.waitForTimeout(700);
      const collisions = await page.evaluate(() => {
        const cards = [...document.querySelectorAll(".cycle-node")].map((card) => ({ name: card.querySelector("button")?.textContent, box: card.getBoundingClientRect() }));
        return [...document.querySelectorAll(".react-flow__edge-textwrapper")].flatMap((label) => {
          const box = label.getBoundingClientRect();
          return cards.filter(({ box: card }) => box.left < card.right - 1 && box.right > card.left + 1 && box.top < card.bottom - 1 && box.bottom > card.top + 1).map(({ name }) => `${label.textContent} overlaps ${name}`);
        });
      });
      expect(collisions).toEqual([]);
      const blockedPaths = await page.evaluate(() => {
        const cards = [...document.querySelectorAll(".cycle-node")].map((card) => ({ name: card.querySelector("button")?.textContent, box: card.getBoundingClientRect() }));
        return [...document.querySelectorAll<SVGPathElement>(".react-flow__edge-path")].flatMap((path) => {
          const matrix = path.getScreenCTM();
          if (!matrix) return [];
          const hits = new Set<string>();
          for (let length = 8; length < path.getTotalLength() - 8; length += 4) {
            const point = path.getPointAtLength(length).matrixTransform(matrix);
            for (const { name, box } of cards) {
              if (point.x > box.left + 3 && point.x < box.right - 3 && point.y > box.top + 3 && point.y < box.bottom - 3) hits.add(`${path.closest(".react-flow__edge")?.getAttribute("data-id")} passes through ${name}`);
            }
          }
          return [...hits];
        });
      });
      expect(blockedPaths).toEqual([]);
      await page.screenshot({ path: `../output/loop-connectors-${width}-${expanded ? "expanded" : "compact"}.png`, fullPage: true });
    }
  });
}
