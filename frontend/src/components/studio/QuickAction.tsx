import type { LucideIcon } from "lucide-react";
import { ArrowUpRight } from "lucide-react";
import { Link } from "react-router-dom";

export function QuickAction({ title, description, to, icon: Icon, badge }: { title: string; description: string; to: string; icon: LucideIcon; badge?: string }) {
  return (
    <Link to={to} className="group flex items-center gap-3 rounded-lg border border-border/80 bg-card p-3.5 shadow-sm transition-all hover:-translate-y-0.5 hover:border-primary/25 hover:shadow-md">
      <span className="grid size-9 shrink-0 place-items-center rounded-lg bg-accent text-accent-foreground">
        <Icon className="size-4" />
      </span>
      <span className="min-w-0 flex-1">
        <span className="flex items-center gap-2">
          <span className="text-sm font-semibold leading-tight">{title}</span>
          {badge && <span className="rounded bg-muted px-1.5 py-0.5 font-mono text-[0.6rem] uppercase text-muted-foreground">{badge}</span>}
        </span>
        <span className="mt-0.5 block text-xs leading-tight text-muted-foreground">{description}</span>
      </span>
      <ArrowUpRight className="size-4 shrink-0 text-muted-foreground transition-transform group-hover:-translate-y-0.5 group-hover:translate-x-0.5 group-hover:text-primary" />
    </Link>
  );
}
