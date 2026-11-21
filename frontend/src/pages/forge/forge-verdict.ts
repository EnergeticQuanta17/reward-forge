import type { FitnessSpec, ForgeRecord, ForgeValidation } from "./forge-data";

export type VerdictKind = "better" | "worse" | "tie";

export interface ForgeVerdict {
  kind: VerdictKind | null;
  /** Short metric name without the trailing unit, e.g. "Backward distance travelled". */
  metricName: string | null;
  /** Unit parsed from a trailing "(...)" in the fitness description, e.g. "m". */
  unit: string | null;
  direction: "maximize" | "minimize";
  winner: number | null;
  baseline: number | null;
  diff: number | null;
  diffCi: { lower: number; upper: number } | null;
  seeds: number | null;
  threshold: number | null;
  /** Whether the winner's estimate meets the contract's success threshold (null if unknown). */
  metTarget: boolean | null;
}

/**
 * Derives a plain-language verdict from the API's validation block. Every number comes
 * straight from `forge.validation` / `forge.contract`; nothing is estimated here.
 */
export function getForgeVerdict(forge: ForgeRecord): ForgeVerdict {
  return verdictFrom(forge.validation, forge.contract?.fitness);
}

/** Same as getForgeVerdict, from a raw validation block + fitness spec (e.g. a promoted policy). */
export function verdictFrom(
  v: ForgeValidation | null | undefined,
  fitness: Partial<FitnessSpec> | null | undefined,
): ForgeVerdict {
  const direction = (fitness?.direction ?? "maximize") as "maximize" | "minimize";
  const desc = fitness?.description?.trim().replace(/\.$/, "") ?? "";
  const unitMatch = desc.match(/\(([^()]{1,12})\)\s*$/);
  const unit = unitMatch ? unitMatch[1].trim() : null;
  const metricName = desc ? desc.replace(/\s*\([^()]{1,12}\)\s*$/, "") || null : null;

  const winner = v?.treatment?.estimate ?? null;
  const baseline = v?.baseline?.estimate ?? null;
  const ci = v?.comparison?.confidence_interval ?? null;
  const diff = v?.comparison?.estimate ?? (winner != null && baseline != null ? winner - baseline : null);

  let kind: VerdictKind | null = null;
  if (ci && ci.lower != null && ci.upper != null) {
    const better = direction === "maximize" ? ci.lower > 0 : ci.upper < 0;
    const worse = direction === "maximize" ? ci.upper < 0 : ci.lower > 0;
    kind = better ? "better" : worse ? "worse" : "tie";
  }

  const threshold = typeof fitness?.success_threshold === "number" ? fitness.success_threshold : null;
  const metTarget =
    threshold != null && winner != null ? (direction === "maximize" ? winner >= threshold : winner <= threshold) : null;

  return {
    kind,
    metricName,
    unit,
    direction,
    winner,
    baseline,
    diff,
    diffCi: ci ? { lower: ci.lower, upper: ci.upper } : null,
    seeds: v?.comparison?.paired_training_seeds ?? null,
    threshold,
    metTarget,
  };
}

/** Formats a value with a typographic minus and optional unit: -8.75 -> "−8.75 m". */
export function fmtValue(value: number | null | undefined, unit?: string | null, digits = 2): string {
  if (value == null || !Number.isFinite(value)) return "—";
  const s = Math.abs(value).toFixed(digits);
  const signed = value < 0 ? `−${s}` : s;
  return unit ? `${signed} ${unit}` : signed;
}

export function fmtSigned(value: number | null | undefined, unit?: string | null, digits = 2): string {
  if (value == null || !Number.isFinite(value)) return "—";
  const s = Math.abs(value).toFixed(digits);
  const signed = value < 0 ? `−${s}` : `+${s}`;
  return unit ? `${signed} ${unit}` : signed;
}

export const VERDICT_COPY: Record<VerdictKind, { short: string; title: string }> = {
  better: { short: "Beat default", title: "Forge's reward beat the default" },
  worse: { short: "Default was better", title: "The default reward did better" },
  tie: { short: "No clear difference", title: "No clear difference from the default" },
};
