import { BadgeCheck, FlaskConical } from "lucide-react";
import { EVIDENCE_COPY, evidenceLevel } from "@/lib/evidence";

export function EvidenceBadge({ claimReady }: { claimReady: boolean }) {
  const level = evidenceLevel(claimReady);
  const Icon = level === "validated" ? BadgeCheck : FlaskConical;
  return (
    <span
      title={EVIDENCE_COPY[level].tooltip}
      className={`inline-flex min-h-7 items-center gap-1.5 rounded-full border px-2.5 text-xs font-semibold ${
        level === "validated"
          ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-800 dark:text-emerald-300"
          : "border-amber-500/40 bg-amber-500/10 text-amber-900 dark:text-amber-300"
      }`}
    >
      <Icon className="size-3.5" aria-hidden />
      {EVIDENCE_COPY[level].label}
    </span>
  );
}
