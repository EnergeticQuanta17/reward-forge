import { expect, test } from "@playwright/test";

test("keeps a live demo rollout separate from its historical source episode", async ({ page }) => {
  await page.addInitScript(() => {
    class DemoContractWebSocket {
      static last: DemoContractWebSocket | null = null;
      readonly url: string;
      readyState = 0;
      onopen: ((event: Event) => void) | null = null;
      onmessage: ((event: MessageEvent<string>) => void) | null = null;
      onclose: ((event: CloseEvent) => void) | null = null;
      onerror: ((event: Event) => void) | null = null;

      constructor(url: string) {
        this.url = url;
        DemoContractWebSocket.last = this;
        queueMicrotask(() => {
          this.readyState = 1;
          this.onopen?.(new Event("open"));
        });
      }

      send(raw: string) {
        const message = JSON.parse(raw);
        if (message.type === "initialize_session") {
          this.emit({
            type: "session_initialized",
            data: {
              success: true,
              session_id: message.data.session_id,
              session_exists: false,
              status: "inactive",
            },
          });
        }
      }

      close() {
        this.readyState = 3;
        this.onclose?.({ code: 1000, reason: "test complete", wasClean: true } as CloseEvent);
      }

      emit(message: unknown) {
        this.onmessage?.({ data: JSON.stringify(message) } as MessageEvent<string>);
      }
    }

    Object.assign(DemoContractWebSocket, { CONNECTING: 0, OPEN: 1, CLOSING: 2, CLOSED: 3 });
    Object.assign(window, {
      WebSocket: DemoContractWebSocket,
      emitDemoPlayback: (message: unknown) => DemoContractWebSocket.last?.emit(message),
    });
  });

  await page.goto("/dashboard");

  await page.evaluate(() => {
    const emit = (window as typeof window & { emitDemoPlayback: (message: unknown) => void }).emitDemoPlayback;
    emit({
      type: "demo_started",
      data: {
        session_id: "session-1",
        run_id: "run-current",
        run_index: 1,
        total_runs: 1,
        selected_episode: "latest",
        source_training_episode: 100,
      },
    });
    // The worker is allowed to emit the first frame immediately after its
    // start event, before React has committed a render for the start state.
    emit({
      type: "demo_frame",
      data: {
        session_id: "session-1",
        run_id: "run-current",
        run_index: 1,
        total_runs: 1,
        episode: 100,
        step: 125,
        reward: 1,
        total_reward: 125,
        done: false,
        frame: null,
      },
    });
  });

  await expect(page.getByText("Demo run 1/1", { exact: false })).toBeVisible();
  await expect(page.getByText("source episode 100", { exact: false })).toBeVisible();
  await expect(page.getByText("Demo run 1 • Step 125")).toBeVisible();
  await expect(page.getByText("125/53", { exact: true })).toHaveCount(0);

  await page.evaluate(() => {
    (window as typeof window & { emitDemoPlayback: (message: unknown) => void }).emitDemoPlayback({
      type: "demo_frame",
      data: {
        session_id: "session-1",
        run_id: "run-current",
        run_index: 1,
        total_runs: 1,
        episode: 100,
        step: 125,
        total_steps: 125,
        reward: 1,
        total_reward: 125,
        done: true,
        frame: null,
      },
    });
  });

  await expect(page.getByText("Demo run 1 • Step 125/125")).toBeVisible();

  await page.evaluate(() => {
    (window as typeof window & { emitDemoPlayback: (message: unknown) => void }).emitDemoPlayback({
      type: "demo_frame",
      data: {
        session_id: "session-1",
        run_id: "run-cancelled",
        run_index: 1,
        total_runs: 1,
        episode: 99,
        step: 999,
        total_steps: 999,
        reward: 1,
        total_reward: 999,
        done: true,
        frame: null,
      },
    });
  });

  await expect(page.getByText("Demo run 1 • Step 125/125")).toBeVisible();
  await expect(page.getByText("Demo run 1 • Step 999/999")).toHaveCount(0);
});
