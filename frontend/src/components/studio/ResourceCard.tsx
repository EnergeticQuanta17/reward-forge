import type { ReactNode } from "react";
import { Check, Info } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

export function ResourceCard({
  selected,
  disabled,
  title,
  identifier,
  description,
  preview,
  badges,
  facts,
  compatibility,
  onSelect,
  onInspect,
}: {
  selected?: boolean;
  disabled?: boolean;
  title: string;
  identifier: string;
  description: string;
  preview?: ReactNode;
  badges?: ReactNode;
  facts?: ReactNode;
  compatibility?: ReactNode;
  onSelect: () => void;
  onInspect?: () => void;
}) {
  return (
    <article className={cn("studio-panel overflow-hidden transition-all hover:-translate-y-0.5 hover:border-primary/25 hover:shadow-md", selected && "border-primary/40 ring-1 ring-primary/15", disabled && "opacity-60")}>
      {preview}
      <div className="space-y-4 p-4">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <h3 className="font-heading text-base font-semibold">{title}</h3>
            <p className="mt-0.5 truncate font-mono text-[0.65rem] text-muted-foreground">{identifier}</p>
          </div>
          {badges}
        </div>
        <p className="line-clamp-3 text-sm leading-6 text-muted-foreground">{description}</p>
        {facts}
        {compatibility}
        <div className="flex gap-2">
          {onInspect && <Button type="button" variant="outline" size="sm" className="flex-1" onClick={onInspect}><Info /> Inspect</Button>}
          <Button type="button" size="sm" className="flex-1" onClick={onSelect} disabled={disabled}><Check /> {selected ? "Selected" : "Select"}</Button>
        </div>
      </div>
    </article>
  );
}
