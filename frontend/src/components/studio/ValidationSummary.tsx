import { AlertTriangle, CheckCircle2, CircleDashed, Loader2, XCircle } from "lucide-react";
import { cn } from "@/lib/utils";

export type ValidationState = "idle" | "validating" | "valid" | "warning" | "invalid";

const styles: Record<ValidationState, { icon: typeof CircleDashed; className: string }> = {
  idle: { icon: CircleDashed, className: "border-border bg-muted/25 text-muted-foreground" },
  validating: { icon: Loader2, className: "border-info/20 bg-info/5 text-info" },
  valid: { icon: CheckCircle2, className: "border-success/20 bg-success/5 text-success" },
  warning: { icon: AlertTriangle, className: "border-warning/25 bg-warning/5 text-warning" },
  invalid: { icon: XCircle, className: "border-destructive/20 bg-destructive/5 text-destructive" },
};

export function ValidationSummary({ state, title, issues = [] }: { state: ValidationState; title: string; issues?: string[] }) {
  const style = styles[state];
  const Icon = style.icon;
  return (
    <div className={cn("rounded-lg border p-3.5", style.className)} role={state === "invalid" ? "alert" : "status"}>
      <div className="flex items-center gap-2 text-sm font-medium">
        <Icon className={cn("size-4", state === "validating" && "animate-spin")} />
        {title}
      </div>
      {issues.length > 0 && (
        <ul className="mt-2 space-y-1 border-t border-current/10 pt-2 text-xs leading-5 text-muted-foreground">
          {issues.map((issue) => <li key={issue}>• {issue}</li>)}
        </ul>
      )}
    </div>
  );
}
