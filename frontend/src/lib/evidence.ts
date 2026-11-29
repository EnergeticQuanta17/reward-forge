/**
 * One vocabulary for how strong a result is, and for which number a score is.
 * Use these everywhere instead of ad-hoc words ("Preliminary", "inconclusive", "not claim-ready").
 */

export type EvidenceLevel = "validated" | "exploratory";

export const EVIDENCE_COPY: Record<EvidenceLevel, { label: string; tooltip: string }> = {
  validated: {
    label: "Validated",
    tooltip: "Independent training seeds agree and the comparison with the default reward passed every check.",
  },
  exploratory: {
    label: "Exploratory",
    tooltip: "A real measured result, but too few independent seeds (or a failed check) to claim a reliable improvement.",
  },
};

export function evidenceLevel(claimReady: boolean | null | undefined): EvidenceLevel {
  return claimReady ? "validated" : "exploratory";
}

/**
 * Two different numbers describe a Forge winner. Always label which one you show.
 * - search:    fitness measured during the reward search (one training seed, few episodes).
 * - validated: estimate from the independent validation retrain (several training seeds).
 */
export type ScoreRole = "search" | "validated";

export const SCORE_ROLE_COPY: Record<ScoreRole, { label: string; tooltip: string }> = {
  search: {
    label: "Search score",
    tooltip: "Measured during the reward search: one training seed, a few evaluation episodes.",
  },
  validated: {
    label: "Re-run score",
    tooltip: "Measured by retraining from scratch on independent seeds after the search finished.",
  },
};

/** e.g. "3 seeds" / "1 seed". */
export const seedsLabel = (n: number | null | undefined) =>
  n == null ? "" : `${n} seed${n === 1 ? "" : "s"}`;
