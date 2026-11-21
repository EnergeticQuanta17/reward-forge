import { AlertTriangle, Lock, Target } from "lucide-react";
import type { FitnessSpec } from "../forge-data";

function formatNumber(n: number): string {
  if (!Number.isFinite(n)) return String(n);
  const abs = Math.abs(n);
  if (abs !== 0 && (abs >= 10000 || abs < 0.01)) return n.toExponential(2);
  return abs >= 100 ? n.toFixed(1) : n.toFixed(2);
}

function Stat({ label, children, title }: { label: string; children: React.ReactNode; title?: string }) {
  return (
    <div className="min-w-0 space-y-1" title={title}>
      <dt className="font-mono text-[0.6875rem] uppercase tracking-wider text-muted-foreground">{label}</dt>
      <dd className="text-sm font-semibold text-foreground">{children}</dd>
    </div>
  );
}

/**
 * The fixed fitness metric every candidate is scored on. Read-only: the fitness spec is
 * locked for the whole run so candidates are compared on the same yardstick.
 */
export function FitnessCard({
  fitness,
  randomBaseline,
  warning,
}: {
  fitness?: FitnessSpec;
  randomBaseline?: number | null;
  warning?: string | null;
}) {
  if (!fitness) return null;
  const hasThreshold = typeof fitness.success_threshold === "number";
  const cmp = fitness.direction === "minimize" ? "≤" : "≥";

  return (
    <section
      aria-labelledby="fitness-heading"
      className="rounded-xl border border-primary/30 bg-primary/5 p-5 sm:p-6 space-y-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-primary">
          <Target className="size-4" />
          <h2 id="fitness-heading" className="studio-kicker !text-primary">
            How every candidate is scored
          </h2>
        </div>
        <span
          className="inline-flex items-center gap-1 rounded-full border border-border bg-card px-2 py-0.5 font-mono text-[0.6875rem] uppercase text-muted-foreground"
          title="The fitness metric is fixed for the whole run so every candidate is compared on the same yardstick."
        >
          <Lock className="size-3" /> Fixed fitness · not editable
        </span>
      </div>

      <p className="font-heading text-base font-semibold leading-snug text-foreground sm:text-lg">
        {fitness.description || "Primary fitness metric evaluated deterministically across multi-seed rollouts."}
      </p>

      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_auto] lg:items-end">
        <div className="min-w-0 space-y-1">
          <span className="text-sm font-medium text-foreground">
            Per-step fitness
          </span>
          <code className="block overflow-x-auto whitespace-pre rounded-md border border-border/80 bg-card px-3 py-2 font-mono text-xs text-foreground">
            {fitness.per_step_expression}
          </code>
        </div>
        <dl className="grid grid-cols-2 gap-x-6 gap-y-3 sm:grid-cols-3">
          <Stat label="Aggregate">
            <span className="font-mono">
              {fitness.aggregate}, {fitness.direction}
            </span>
          </Stat>
          <Stat label="Success">
            <span className="font-mono">
              {hasThreshold ? `${cmp} ${formatNumber(fitness.success_threshold as number)}` : "—"}
            </span>
          </Stat>
          <Stat
            label="Random baseline"
            title="Measured: mean fitness of a uniform-random policy over 5 dry-run episodes"
          >
            <span className="font-mono">
              {typeof randomBaseline === "number" ? formatNumber(randomBaseline) : "Not measured"}
            </span>
          </Stat>
        </dl>
      </div>

      {warning && (
        <div className="rounded-lg border border-amber-300 bg-amber-50 p-2.5 text-xs text-amber-900 dark:border-amber-700 dark:bg-amber-950 dark:text-amber-100 flex items-start gap-2">
          <AlertTriangle className="size-4 shrink-0 text-amber-600 dark:text-amber-400 mt-0.5" />
          <span className="leading-relaxed">{warning}</span>
        </div>
      )}
    </section>
  );
}
