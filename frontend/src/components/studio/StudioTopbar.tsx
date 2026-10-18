import { Bell, FolderKanban } from "lucide-react";
import { Link, useLocation } from "react-router-dom";
import { Separator } from "@/components/ui/separator";
import { SidebarTrigger } from "@/components/ui/sidebar";
import { findNavigationItem } from "@/config/studio-navigation";
import { useWebSocket } from "@/context/WebSocketContext";
import { ThemeToggle } from "./ThemeToggle";
import { useSetupMode } from "@/pages/training-studio/setup-mode";

export function StudioTopbar() {
  const { pathname } = useLocation();
  const [setupMode, setSetupMode] = useSetupMode();
  const current = findNavigationItem(pathname);
  const { connectionState, forceReconnect } = useWebSocket();

  return (
    <header className="sticky top-0 z-30 flex h-10 shrink-0 items-center gap-2 border-b border-border/80 bg-background/95 px-3 backdrop-blur-xl sm:px-4">
      <SidebarTrigger className="size-8" />
      <Separator orientation="vertical" className="mx-1 h-4" />
      <div className="flex min-w-0 items-center gap-2">
        <Link
          to="/overview"
          aria-label="Workspace"
          className="hidden items-center gap-1.5 text-xs text-muted-foreground transition-colors hover:text-foreground sm:flex"
          title="Back to Projects"
        >
          <FolderKanban className="size-3.5" />
          <span>Projects</span>
        </Link>
        {current?.to !== "/overview" ? <>
          <span className="hidden text-muted-foreground/50 sm:inline">/</span>
          <span className="truncate text-xs font-medium">{current?.label ?? "RL Studio"}</span>
        </> : null}
      </div>
      <div className="ml-auto flex items-center gap-1.5">
        {pathname === "/dashboard" && <div role="group" aria-label="Experiment setup view" className="flex shrink-0 rounded-md border border-border bg-muted/40 p-0.5">
          {(["classic", "graph"] as const).map((mode) => <button key={mode} type="button" aria-pressed={setupMode === mode} onClick={() => setSetupMode(mode)} className={`rounded px-2 py-1 text-[0.65rem] font-medium transition-colors ${setupMode === mode ? "bg-primary text-primary-foreground shadow-sm" : "text-muted-foreground hover:text-foreground"}`}>{mode === "classic" ? "Classic" : "RL Loop"}</button>)}
        </div>}
        <button
          type="button"
          onClick={() => !connectionState.isConnected && forceReconnect()}
          className="hidden items-center gap-1.5 rounded-md px-2 py-1 text-[0.65rem] text-muted-foreground transition-colors hover:bg-accent hover:text-foreground lg:flex"
          aria-label={connectionState.isConnected ? "Backend connected" : "Reconnect to backend"}
        >
          <span className={`size-1.5 rounded-full ${connectionState.isConnected ? "bg-success" : connectionState.isConnecting ? "bg-warning animate-pulse" : "bg-muted-foreground"}`} />
          {connectionState.isConnected ? "Connected" : connectionState.isConnecting ? "Connecting" : "Offline"}
        </button>
        <Link to="/experiment-queue" aria-label="Open run notifications" className="grid size-8 place-items-center rounded-md text-muted-foreground transition-colors hover:bg-accent hover:text-foreground">
          <Bell className="size-3.5" />
        </Link>
        <ThemeToggle />
      </div>
    </header>
  );
}
