import type { ReactNode } from "react";
import { Search } from "lucide-react";
import { Input } from "@/components/ui/input";

export function ResourcePickerShell({
  query,
  onQueryChange,
  placeholder,
  filters,
  summary,
  resultCount,
  resultLabel,
  children,
}: {
  query?: string;
  onQueryChange?: (value: string) => void;
  placeholder?: string;
  filters?: ReactNode;
  summary?: ReactNode;
  resultCount: number;
  resultLabel: string;
  children: ReactNode;
}) {
  return (
    <section className="space-y-4">
      <div className="studio-panel p-3 sm:p-4">
        <div className="flex flex-col gap-3 xl:flex-row xl:items-center">
          {onQueryChange && (
            <div className="relative min-w-0 flex-1 xl:max-w-md">
              <Search className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" />
              <Input
                value={query ?? ""}
                onChange={(event) => onQueryChange(event.target.value)}
                placeholder={placeholder}
                className="h-9 bg-background pl-9 shadow-none"
                aria-label={placeholder}
              />
            </div>
          )}
          {filters && <div className="min-w-0 overflow-x-auto pb-1 xl:flex-1 xl:pb-0">{filters}</div>}
          <div className="ml-auto flex shrink-0 items-center gap-2 font-mono text-[0.68rem] text-muted-foreground">
            <span className="size-1.5 rounded-full bg-primary" />
            {resultCount} {resultLabel}
          </div>
        </div>
      </div>
      {summary}
      {children}
    </section>
  );
}
