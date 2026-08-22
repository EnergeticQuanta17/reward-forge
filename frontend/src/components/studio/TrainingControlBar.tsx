import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

export function TrainingControlBar({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <div
      className={cn(
        "flex flex-wrap items-center justify-between gap-3.5 rounded-xl border border-border/80 bg-card/60 p-3.5 shadow-sm backdrop-blur-sm transition-all",
        className
      )}
    >
      {children}
    </div>
  );
}
