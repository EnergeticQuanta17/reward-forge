import { useMemo } from "react";
import { parseInterpretation, splitParentheticals, InterpretationTone } from "./interpretation";

const TONE_CLASS: Record<InterpretationTone, string> = {
  goal: "bg-primary/10 text-primary border-primary/20",
  success: "bg-emerald-500/10 text-emerald-800 dark:text-emerald-400 border-emerald-500/20",
  exploit: "bg-rose-500/10 text-rose-600 dark:text-rose-400 border-rose-500/20",
  constraint: "bg-amber-500/10 text-amber-700 dark:text-amber-400 border-amber-500/20",
  note: "bg-muted text-muted-foreground border-border",
};

export function InterpretationList({ text }: { text: string }) {
  const bullets = useMemo(() => parseInterpretation(text), [text]);
  if (bullets.length === 0) {
    return <p className="text-xs text-muted-foreground">No interpretation provided.</p>;
  }
  return (
    <ul className="space-y-2" aria-label="Goal interpretation">
      {bullets.map((b, i) => (
        <li key={i} className="flex items-start gap-2 text-[0.8rem] leading-snug text-foreground/90">
          {b.label ? (
            <span
              className={`mt-px inline-flex min-w-[4.75rem] shrink-0 items-center justify-center rounded border px-1.5 py-px font-mono text-[0.6875rem] uppercase tracking-wide ${
                TONE_CLASS[b.tone ?? "note"]
              }`}
            >
              {b.label}
            </span>
          ) : (
            <span aria-hidden className="mt-[0.45rem] size-1.5 shrink-0 rounded-full bg-primary/70" />
          )}
          <span className="min-w-0">
            {splitParentheticals(b.text).map((seg, j) =>
              seg.aside ? (
                <span key={j} className="text-[0.72rem] text-muted-foreground">
                  {seg.text}
                </span>
              ) : (
                <span key={j}>{seg.text}</span>
              )
            )}
          </span>
        </li>
      ))}
    </ul>
  );
}
