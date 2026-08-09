import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";

export type StatusTone = "neutral" | "primary" | "info" | "success" | "warning" | "danger";
export type StudioStatus = "ready" | "running" | "queued" | "paused" | "completed" | "failed" | "offline" | "draft";

const statusStyles: Record<StudioStatus, { label: string; className: string; dot: string }> = {
  ready: { label: "Ready", className: "border-success/20 bg-success/10 text-success", dot: "bg-success" },
  running: { label: "Running", className: "border-info/20 bg-info/10 text-info", dot: "bg-info animate-pulse" },
  queued: { label: "Queued", className: "border-primary/20 bg-primary/10 text-primary", dot: "bg-primary" },
  paused: { label: "Paused", className: "border-warning/25 bg-warning/10 text-warning", dot: "bg-warning" },
  completed: { label: "Complete", className: "border-success/20 bg-success/10 text-success", dot: "bg-success" },
  failed: { label: "Failed", className: "border-destructive/20 bg-destructive/10 text-destructive", dot: "bg-destructive" },
  offline: { label: "Offline", className: "border-border bg-muted text-muted-foreground", dot: "bg-muted-foreground" },
  draft: { label: "Draft", className: "border-border bg-muted text-muted-foreground", dot: "bg-muted-foreground" },
};

export function StatusBadge({ status, label, className }: { status: StudioStatus; label?: string; className?: string }) {
  const styles = statusStyles[status];
  return (
    <Badge variant="outline" className={cn("gap-1.5 whitespace-nowrap", styles.className, className)}>
      <span className={cn("size-1.5 rounded-full", styles.dot)} aria-hidden="true" />
      {label ?? styles.label}
    </Badge>
  );
}
