import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

export function TrainingControlBar({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <div className={cn("flex flex-wrap items-center justify-center gap-3 rounded-lg border border-border/70 bg-muted/25 p-3 sm:justify-start", className)}>
      {children}
    </div>
  );
}
