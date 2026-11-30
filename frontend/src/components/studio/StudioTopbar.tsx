import { useMemo } from "react";
import { Bell } from "lucide-react";
import { Link, useLocation } from "react-router-dom";
import { Separator } from "@/components/ui/separator";
import { SidebarTrigger } from "@/components/ui/sidebar";
import { IS_PUBLIC_MODE } from "@/config/public-mode";
import { findNavigationItem } from "@/config/studio-navigation";
import { useWebSocket } from "@/context/WebSocketContext";
import { ThemeToggle } from "./ThemeToggle";
import { OwnerAccess } from "@/components/site/OwnerAccess";
import { useSetupMode } from "@/pages/training-studio/setup-mode";
import { useForgeCapabilities } from "@/pages/forge/forge-data";

const LAB_TOOL_LABELS: [string, string][] = [
  ["/dashboard", "Training Studio"],
  ["/environments", "Environments"],
  ["/algorithms", "Algorithms"],
  ["/reward-policy", "Reward policy"],
  ["/explainable-rl", "Explainable RL"],
];

export function StudioTopbar() {
  const { pathname } = useLocation();
  const [setupMode, setSetupMode] = useSetupMode();
  const current = findNavigationItem(pathname);
  const { connectionState, forceReconnect } = useWebSocket();
  const { data: forgeCapabilities } = useForgeCapabilities();

  const agentConnected = forgeCapabilities?.engines?.agent?.connected ?? false;
  const agentClient = forgeCapabilities?.engines?.agent?.client || "MCP agent";

  // Find primary section from the 4 studio navigation items (U3)
  const primarySection = useMemo<{ label: string; to: string } | null>(() => {
    if (pathname.startsWith("/forge")) {
      return { label: "Forge", to: "/forge" };
    }
    if (
      pathname.startsWith("/experiments") ||
      pathname.startsWith("/overview") ||
      pathname.startsWith("/past-experiments") ||
      pathname.startsWith("/experiment-queue")
    ) {
      return { label: "Experiments", to: "/experiments" };
    }
    if (pathname.startsWith("/policies")) {
      return { label: "Policies", to: "/policies" };
    }
    if (pathname.startsWith("/about")) {
      return { label: "About", to: "/about" };
    }
    // Only known Lab tools get a Lab breadcrumb; unknown routes (404) get none.
    if (pathname.startsWith("/lab") || current?.to === "/lab") {
      return { label: "Lab", to: "/lab" };
    }
    return null;
  }, [pathname, current]);

  const subLabel = useMemo(() => {
    if (!primarySection || pathname === primarySection.to) return null;
    // Never surface raw run ids in the breadcrumb; the page heading names the run.
    if (pathname.startsWith("/forge/")) return "Run";
    const labTool = LAB_TOOL_LABELS.find(([prefix]) => pathname.startsWith(prefix));
    if (labTool) return labTool[1];
    if (current && current.to !== primarySection.to) {
      return current.label;
    }
    return null;
  }, [pathname, primarySection, current]);

  return (
    <header className="sticky top-0 z-30 flex h-10 shrink-0 items-center gap-2 border-b border-border/80 bg-background/95 px-3 backdrop-blur-xl sm:px-4">
      <SidebarTrigger className="size-8" />
      <Separator orientation="vertical" className="mx-1 h-4" />
      <div className="flex min-w-0 items-center gap-2">
        {primarySection && (
          <Link
            to={primarySection.to}
            className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground transition-colors hover:text-foreground"
          >
            <span>{primarySection.label}</span>
          </Link>
        )}
        {subLabel && (
          <>
            <span className="text-muted-foreground/50">/</span>
            <span className="truncate text-xs font-semibold max-w-[200px] sm:max-w-xs">{subLabel}</span>
          </>
        )}
      </div>
      <div className="ml-auto flex items-center gap-1.5">
        {pathname === "/dashboard" && <div role="group" aria-label="Experiment setup view" className="flex shrink-0 rounded-md border border-border bg-muted/40 p-0.5">
          {(["classic", "graph"] as const).map((mode) => <button key={mode} type="button" aria-pressed={setupMode === mode} onClick={() => setSetupMode(mode)} className={`rounded px-2 py-1 text-[0.6875rem] font-medium transition-colors ${setupMode === mode ? "bg-primary text-primary-foreground shadow-sm" : "text-muted-foreground hover:text-foreground"}`}>{mode === "classic" ? "Classic" : "RL Loop"}</button>)}
        </div>}
        {!IS_PUBLIC_MODE && (<>
        <button
          type="button"
          onClick={() => !connectionState.isConnected && forceReconnect()}
          className="hidden items-center gap-1.5 rounded-md px-2 py-1 text-[0.6875rem] text-muted-foreground transition-colors hover:bg-accent hover:text-foreground lg:flex"
          aria-label={connectionState.isConnected ? "Backend connected" : "Reconnect to backend"}
        >
          <span className={`size-1.5 rounded-full ${connectionState.isConnected ? "bg-success" : connectionState.isConnecting ? "bg-warning animate-pulse motion-reduce:animate-none" : "bg-muted-foreground"}`} />
          {connectionState.isConnected ? "Connected" : connectionState.isConnecting ? "Connecting" : "Offline"}
        </button>
        {/* Agent Connection Pill (5.3) */}
        <div
          title={agentConnected ? `Agent connected: ${agentClient}` : "No MCP agent connected. Connect via Claude Code: claude mcp add rl-studio ..."}
          className="hidden items-center gap-1.5 rounded-md px-2 py-1 text-[0.6875rem] text-muted-foreground transition-colors hover:bg-accent hover:text-foreground lg:flex font-mono"
        >
          <span className={`size-1.5 rounded-full ${agentConnected ? "bg-emerald-400" : "bg-muted-foreground/40"}`} />
          <span>{agentConnected ? `Agent: ${agentClient}` : "Agent: Offline"}</span>
        </div>
        </>)}
        {!IS_PUBLIC_MODE && (
          <Link to="/experiment-queue" aria-label="Open run notifications" className="grid size-8 place-items-center rounded-md text-muted-foreground transition-colors hover:bg-accent hover:text-foreground">
            <Bell className="size-3.5" />
          </Link>
        )}
        <OwnerAccess />
        <ThemeToggle />
      </div>
    </header>
  );
}
