import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

export function InspectorPanel({ title, description, children, footer, className }: { title: string; description?: string; children: ReactNode; footer?: ReactNode; className?: string }) {
  return (
    <aside className={cn("studio-panel overflow-hidden", className)}>
      <div className="border-b border-border/70 px-4 py-3.5">
        <h2 className="font-heading text-sm font-semibold">{title}</h2>
        {description && <p className="mt-0.5 text-xs leading-5 text-muted-foreground">{description}</p>}
      </div>
      <div className="p-4">{children}</div>
      {footer && <div className="border-t border-border/70 bg-muted/20 px-4 py-3">{footer}</div>}
    </aside>
  );
}
