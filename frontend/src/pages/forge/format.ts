/** Fitness values range from ~0.1 m (heights) to thousands (returns); fixed decimals hide one or the other. */
export function formatFitness(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return "—";
  const a = Math.abs(v);
  return v.toFixed(a >= 100 ? 1 : a >= 10 ? 2 : 3);
}
