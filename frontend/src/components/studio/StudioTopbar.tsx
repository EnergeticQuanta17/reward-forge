import { Home, ListOrdered } from "lucide-react";
import { Link, useLocation } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Separator } from "@/components/ui/separator";
import { SidebarTrigger } from "@/components/ui/sidebar";
import { findNavigationItem } from "@/config/studio-navigation";
import { useWebSocket } from "@/context/WebSocketContext";
import { RunStatus } from "./RunStatus";
import { ThemeToggle } from "./ThemeToggle";

export function StudioTopbar() {
  const { pathname } = useLocation();
  const current = findNavigationItem(pathname);
  const { connectionState, forceReconnect } = useWebSocket();

  return (
    <header className="sticky top-0 z-30 flex h-14 shrink-0 items-center gap-2 border-b border-border/80 bg-background/92 px-3 backdrop-blur-xl sm:px-4">
      <SidebarTrigger className="size-8" />
      <Separator orientation="vertical" className="mx-1 h-4" />
      <div className="flex min-w-0 items-center gap-2">
        <Link
          to="/overview"
          className="hidden items-center gap-1.5 text-xs text-muted-foreground transition-colors hover:text-foreground sm:flex"
          title="Back to Workspace Overview"
        >
          <Home className="size-3.5" />
          <span>Workspace</span>
        </Link>
        <span className="hidden text-muted-foreground/50 sm:inline">/</span>
        <span className="truncate text-sm font-medium">{current?.label ?? "RL Studio"}</span>
      </div>
      <div className="ml-auto flex items-center gap-1.5">
        <button
          type="button"
          onClick={() => !connectionState.isConnected && forceReconnect()}
          className="hidden items-center gap-1.5 rounded-md px-2 py-1.5 text-xs text-muted-foreground transition-colors hover:bg-accent hover:text-foreground sm:flex"
          aria-label={connectionState.isConnected ? "Backend connected" : "Reconnect to backend"}
        >
          <span className={`size-1.5 rounded-full ${connectionState.isConnected ? "bg-success" : connectionState.isConnecting ? "bg-warning animate-pulse" : "bg-muted-foreground"}`} />
          {connectionState.isConnected ? "Connected" : connectionState.isConnecting ? "Connecting" : "Offline"}
        </button>
        <RunStatus compact={false} />
        <Button asChild variant="ghost" size="icon" className="hidden size-8 sm:inline-flex">
          <Link to="/experiment-queue" aria-label="Open experiment queue">
            <ListOrdered className="size-4" />
          </Link>
        </Button>
        <ThemeToggle />
      </div>
    </header>
  );
}
