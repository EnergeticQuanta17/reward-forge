import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { API_BASE } from "@/lib/backend";

export type BackendStatus = "checking" | "online" | "offline";
const Ctx = createContext<{ status: BackendStatus }>({ status: "checking" });

const POLL_MS = 20_000;
const TIMEOUT_MS = 5_000;

async function probe(): Promise<boolean> {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), TIMEOUT_MS);
  try {
    const res = await fetch(`${API_BASE}/health`, { signal: ctl.signal, cache: "no-store" });
    if (!res.ok) return false;
    const body = await res.json().catch(() => null);
    return body?.status === "healthy";
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
  }
}

/** Polls GET /health. `offline` drives the "Live GPU box offline" banner and the recorded-run fallback. */
export function BackendStatusProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<BackendStatus>("checking");
  useEffect(() => {
    let alive = true;
    const tick = async () => {
      const ok = await probe();
      if (alive) setStatus(ok ? "online" : "offline");
    };
    tick();
    const id = setInterval(tick, POLL_MS);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, []);
  return <Ctx.Provider value={{ status }}>{children}</Ctx.Provider>;
}

export const useBackendStatus = () => useContext(Ctx);
