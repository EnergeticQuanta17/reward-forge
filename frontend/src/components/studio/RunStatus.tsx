import { Activity, Pause, WifiOff } from "lucide-react";
import { Link } from "react-router-dom";
import { useTrainingState } from "@/context/TrainingContext";
import { useWebSocket } from "@/context/WebSocketContext";
import { IS_PUBLIC_MODE } from "@/config/public-mode";
import { cn } from "@/lib/utils";

export function RunStatus({ compact = false }: { compact?: boolean }) {
  const { state } = useTrainingState();
  const { connectionState } = useWebSocket();

  const status = !connectionState.isConnected
    ? { label: connectionState.isConnecting ? "Connecting" : "Backend offline", icon: WifiOff, className: "text-muted-foreground" }
    : state.isTraining && state.isPaused
      ? { label: "Run paused", icon: Pause, className: "text-warning" }
      : state.isTraining
        ? { label: `Episode ${state.metrics.episode}`, icon: Activity, className: "text-info" }
        : { label: "Ready to train", icon: Activity, className: "text-success" };
  const Icon = status.icon;

  if (IS_PUBLIC_MODE) return null;

  return (
    <Link
      to="/dashboard"
      className={cn(
        "flex min-w-0 items-center gap-2 rounded-md border border-border/70 bg-card px-2.5 py-1.5 text-xs shadow-sm transition-colors hover:border-primary/25 hover:bg-accent",
        status.className,
      )}
    >
      <Icon className={cn("size-3.5 shrink-0", state.isTraining && !state.isPaused && "animate-pulse")} />
      {!compact && <span className="truncate font-medium">{status.label}</span>}
    </Link>
  );
}
