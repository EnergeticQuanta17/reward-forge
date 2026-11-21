export type RunStat = { label: string; value: string; title?: string };

/** Compact row of labeled stat pills describing what "Start" will launch. */
export function RunSummary({ stats }: { stats: RunStat[] }) {
  return (
    <dl className="flex flex-wrap items-center gap-1.5" aria-label="Run summary">
      {stats.map((s) => (
        <div
          key={s.label}
          title={s.title}
          className="inline-flex items-baseline gap-1.5 rounded-full border border-border bg-card px-2.5 py-1"
        >
          <dt className="font-mono text-[0.6875rem] uppercase tracking-wider text-muted-foreground">{s.label}</dt>
          <dd className="text-xs font-semibold text-foreground">{s.value}</dd>
        </div>
      ))}
    </dl>
  );
}
