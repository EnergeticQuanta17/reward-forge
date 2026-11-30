import { Link } from "react-router-dom";
import { WifiOff } from "lucide-react";
import { useBackendStatus } from "@/context/BackendStatus";
import { IS_SHOWCASE_ONLY } from "@/config/public-mode";

/** Shown whenever the live backend does not answer /health. */
export function OfflineBanner() {
  const { status } = useBackendStatus();
  if (IS_SHOWCASE_ONLY || status !== "offline") return null;
  return (
    <div role="status" className="flex flex-wrap items-center justify-center gap-x-3 gap-y-1 border-b border-warning/40 bg-warning/10 px-4 py-2 text-center text-sm text-foreground">
      <WifiOff className="size-4 shrink-0" aria-hidden />
      <span className="font-semibold">Live GPU box offline.</span>
      <span className="text-muted-foreground">Showing recorded runs only; live data and new runs are unavailable.</span>
      <Link to="/showcase" className="font-medium text-primary underline-offset-4 hover:underline">Recorded runs</Link>
      <Link to="/results" className="font-medium text-primary underline-offset-4 hover:underline">Results table</Link>
    </div>
  );
}
