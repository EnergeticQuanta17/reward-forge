/**
 * Wall-clock estimate for a forge run, derived from the backend's real step budgets and
 * worker count instead of hard-coded strings.
 *
 * Calibrated on HalfCheetah-v5 runs with 3 RQ workers (Nov 2026): a 20k-step job took
 * ~50 s end to end (≈30 s fixed cost for env setup, artifact writing and evaluation, plus
 * ~650 env steps/s per worker with 3 jobs in parallel: a 1M-step job took ~26 min), and
 * the agent spent ~1 min per generation on judge/reflection.
 */
const FIXED_JOB_S = 30;
const STEPS_PER_S = 650;
const AGENT_S_PER_GEN = 60;

export interface PresetShape {
  candidates: number;
  generations: number;
  validation_seeds: number;
}

export function estimateForgeSeconds(
  preset: PresetShape,
  searchSteps: number,
  workers: number,
  candidates = preset.candidates,
  validationSteps = 2 * searchSteps,
): number {
  const w = Math.max(1, workers);
  const job = (steps: number) => FIXED_JOB_S + steps / STEPS_PER_S;
  const search = preset.generations * Math.ceil(candidates / w) * job(searchSteps);
  // Validation trains the winner and the default-reward baseline on every seed.
  const validation = Math.ceil((2 * preset.validation_seeds) / w) * job(validationSteps);
  return search + validation + preset.generations * AGENT_S_PER_GEN;
}

export function formatEstimate(seconds: number): string {
  const lo = Math.max(1, Math.round((seconds * 0.8) / 60));
  const hi = Math.max(lo + 1, Math.round((seconds * 1.4) / 60));
  return `≈ ${lo}–${hi} min`;
}
