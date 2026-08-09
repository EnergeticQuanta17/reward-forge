import type { LucideIcon } from "lucide-react";
import type { ReactNode } from "react";
import { cn } from "@/lib/utils";
import type { StatusTone } from "./StatusBadge";

const toneStyles: Record<StatusTone, string> = {
  neutral: "bg-muted text-muted-foreground",
  primary: "bg-primary/10 text-primary",
  info: "bg-info/10 text-info",
  success: "bg-success/10 text-success",
  warning: "bg-warning/10 text-warning",
  danger: "bg-destructive/10 text-destructive",
};

export function MetricTile({ label, value, detail, icon: Icon, tone = "neutral" }: { label: string; value: ReactNode; detail?: string; icon: LucideIcon; tone?: StatusTone }) {
  return (
    <div className="studio-panel flex items-start gap-4 p-4">
      <div className={cn("grid size-9 shrink-0 place-items-center rounded-lg", toneStyles[tone])}>
        <Icon className="size-4" />
      </div>
      <div className="min-w-0">
        <p className="text-xs font-medium text-muted-foreground">{label}</p>
        <div className="metric-value mt-0.5 truncate">{value}</div>
        {detail && <p className="mt-1 truncate text-xs text-muted-foreground">{detail}</p>}
      </div>
    </div>
  );
}
