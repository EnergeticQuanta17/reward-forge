import { useSearchParams } from "react-router-dom";
import { useEffect } from "react";

export type SetupMode = "classic" | "graph";
const storageKey = "rl-studio-setup-mode";

export function useSetupMode() {
  const [params, setParams] = useSearchParams();
  const requested = params.get("setup");
  let saved: string | null = null;
  try { saved = localStorage.getItem(storageKey); } catch { /* Storage may be disabled. */ }
  const mode: SetupMode = requested === "classic" || requested === "graph" ? requested : saved === "graph" ? "graph" : "classic";
  useEffect(() => {
    if (requested === "classic" || requested === "graph") {
      try { localStorage.setItem(storageKey, requested); } catch { /* URL still records the selection. */ }
    }
  }, [requested]);
  const setMode = (next: SetupMode) => {
    try { localStorage.setItem(storageKey, next); } catch { /* URL still records the selection. */ }
    setParams((current) => { const updated = new URLSearchParams(current); updated.set("setup", next); return updated; }, { replace: true });
  };
  return [mode, setMode] as const;
}
