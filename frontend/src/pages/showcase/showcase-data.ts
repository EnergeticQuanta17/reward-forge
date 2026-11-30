// Types + normalisation for an exported showcase bundle (see scripts/export_showcase.sh).
// Bundle layout (static, no backend): <base>/showcase/<slug>/{report.json,report.md,media/*}

export type Flag = { code: string; severity: string; evidence: string };
export type Term = { name: string; expression: string; weight: number; intent?: string };
export type Interval = { lower: number; upper: number };
export type Estimate = {
  estimate: number;
  confidence_interval?: Interval;
  video_url?: string | null;
  independent_training_runs?: number;
};

export type ShowcaseCandidate = {
  id: string;
  label: string;
  generation: number;
  strategy?: string;
  score?: number | null;
  status?: string;
  flags?: Flag[];
  verdict?: string;
  reason?: string;
  keyframes?: string[]; // media file names
  video?: string | null; // media file name
  isWinner?: boolean;
};

export type ShowcaseData = {
  forge_id: string;
  goal: string;
  title?: string;
  environment_id: string;
  algorithm_id: string;
  preset?: string;
  recorded_at?: string;
  headline?: string;
  llm_provider?: string;
  llm_model?: string;
  cost_usd?: number | null;
  contract?: {
    interpretation?: string;
    fitness?: { description: string; per_step_expression: string; aggregate: string; direction: string };
  };
  best_candidate?: { id: string; label: string; generation: number; strategy: string; score: number | null; terms: Term[] };
  candidates: ShowcaseCandidate[];
  reflections: Record<number, string>;
  generations: number[];
  validation?: {
    baseline?: Estimate;
    treatment?: Estimate;
    comparison?: Estimate & { paired_training_seeds?: number; claim_ready?: boolean };
  };
};

/** Last path segment of a recorded media URL, e.g. "/videos/x.mp4" -> "x.mp4". */
export function mediaName(url?: string | null): string | null {
  if (!url) return null;
  const name = url.split("?")[0].split("/").pop();
  return name || null;
}

/** Static-file URL for a media file, resolved relative to the site base (no backend). */
export function mediaUrl(slug: string, name: string): string {
  const base = (import.meta.env.BASE_URL || "/").replace(/\/?$/, "/");
  return `${base}showcase/${encodeURIComponent(slug)}/media/${encodeURIComponent(name)}`;
}

export function reportUrl(slug: string): string {
  const base = (import.meta.env.BASE_URL || "/").replace(/\/?$/, "/");
  return `${base}showcase/${encodeURIComponent(slug)}/report.json`;
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Raw = any;

export function normalizeShowcase(raw: Raw): ShowcaseData {
  const forgeId: string = raw.forge_id ?? "";
  const best = raw.best_candidate ?? undefined;
  const reflectionList: Raw[] = Array.isArray(raw.reflections) ? raw.reflections : [];
  const flagged: Raw[] = raw.flagged_candidates ?? [];
  const prov = raw.provenance ?? {};

  const byId = new Map<string, ShowcaseCandidate>();
  const add = (c: ShowcaseCandidate) => {
    const prev = byId.get(c.id);
    byId.set(c.id, { ...prev, ...Object.fromEntries(Object.entries(c).filter(([, v]) => v !== undefined)) } as ShowcaseCandidate);
  };

  if (Array.isArray(raw.candidates)) {
    raw.candidates.forEach((c: Raw) => add({ ...c, label: c.label ?? c.id }));
  } else {
    // report.json has no flat candidate list: rebuild from contract (gen 0) + reflections (next gens).
    (raw.contract?.candidates ?? []).forEach((c: Raw, i: number) =>
      add({ id: `${forgeId}_c_g0_${i}`, label: c.label, generation: 0, strategy: c.strategy }),
    );
    reflectionList.forEach((r) =>
      (r.next_candidates ?? []).forEach((c: Raw, i: number) =>
        add({ id: `${forgeId}_c_g${(r.generation ?? 0) + 1}_${i}`, label: c.label, generation: (r.generation ?? 0) + 1, strategy: c.strategy }),
      ),
    );
  }

  flagged.forEach((f) => add({ id: f.id, label: f.label, generation: f.generation, flags: f.flags }));
  reflectionList.forEach((r) =>
    (r.per_candidate ?? []).forEach((p: Raw) => {
      const existing = byId.get(p.candidate_id);
      if (existing) add({ id: p.candidate_id, label: existing.label, generation: existing.generation, verdict: p.verdict, reason: p.reason });
    }),
  );
  if (best) {
    const ev = best.evaluation ?? {};
    add({
      id: best.id,
      label: best.label,
      generation: best.generation ?? 0,
      strategy: best.strategy,
      score: best.score ?? null,
      status: best.status,
      flags: best.flags,
      keyframes: (ev.keyframe_urls ?? []).map(mediaName).filter(Boolean),
      video: mediaName(ev.video_url),
      isWinner: true,
    });
  }

  const candidates = [...byId.values()].sort((a, b) => a.generation - b.generation);
  const generations = [...new Set(candidates.map((c) => c.generation))].sort((a, b) => a - b);

  const reflections: Record<number, string> = {};
  if (Array.isArray(raw.reflections)) {
    reflectionList.forEach((r) => {
      if (r.analysis) reflections[r.generation ?? 0] = r.analysis;
    });
  } else if (raw.reflections && typeof raw.reflections === "object") {
    Object.entries(raw.reflections as Record<string, Raw>).forEach(([g, r]) => {
      if (r?.analysis) reflections[Number(g)] = r.analysis;
    });
  }

  return {
    forge_id: forgeId,
    goal: raw.goal ?? "",
    title: raw.title || undefined,
    environment_id: raw.environment_id ?? "",
    algorithm_id: raw.algorithm_id ?? "",
    preset: raw.preset,
    recorded_at: raw.recorded_at ?? (raw.created_at ? String(raw.created_at).slice(0, 10) : undefined),
    headline: raw.headline,
    llm_provider: raw.llm_provider ?? prov.llm_provider,
    llm_model: raw.llm_model ?? prov.llm_model,
    cost_usd: raw.cost_usd ?? prov.usage?.cost_usd ?? null,
    contract: raw.contract ?? undefined,
    best_candidate: best ? { ...best, terms: best.terms ?? [] } : undefined,
    candidates,
    reflections,
    generations,
    validation: raw.validation ?? undefined,
  };
}

// Real exported runs (see scripts/export_showcase.sh); each slug maps to frontend/public/showcase/<slug>/.
// `poster`: optional media file (a still from the validated Forge-reward rollout) used instead of the
// search-stage winner keyframe, for runs where the short search rollout doesn't show the final behaviour.
export type ShowcaseRun = { slug: string; title: string; poster?: string };
export const SHOWCASE_RUNS: ShowcaseRun[] = [
  {
    slug: "go1-trot-backwards-v2",
    title: "Robot dog trots backwards",
    poster: "forge-eval-9ba8e51d-e596-4fb3-94ff-ad0aa7673803-poster.jpg", // frame at 8 s of the validated rollout
  }, // forge_e1bd5590bbd5 (MJX, Go1)
];
export const DEFAULT_SHOWCASE_SLUG = SHOWCASE_RUNS[0].slug;
/** Bundle used for the landing hero before/after clip. */
export const HERO_SHOWCASE_SLUG = "go1-trot-backwards-v2";

/**
 * Unlisted: these three bundles name forge_ids (forge_f03f739ba546, forge_b29ca203afad,
 * forge_002234cb1dfe) that cannot be found in backend/database/forge.db, so under the Results
 * Integrity Rule they are not shown. They are also stripped from the production build (vite.config.ts).
 */
export const UNLISTED_SLUGS = ["halfcheetah-backflips", "halfcheetah-front-leg-lift", "hopper-hop-backwards"];

/** Honest labels for the baseline comparison. */
export const BASELINE_LABEL = "Untargeted default reward";
export const TREATED_LABEL = "Task-trained reward";
export const REFERENCE_NOTE =
  "Task-trained vs untargeted default reward (reference only): the default reward optimises joystick tracking, not walking backwards, so this is not evidence that the task-trained reward beats a tuned default.";
export const RETEST_NOTE =
  "A fairer re-test is in progress: the task-trained reward against a backwards-commanded default and against training directly on the scoring rule, 5 training seeds each. Nothing is claimed until it finishes.";

/** Neutral headline built from the bundle's own numbers; the exported text says "beat the default reward". */
export function neutralHeadline(d: ShowcaseData): string | undefined {
  const raw = d.headline;
  if (!raw) return undefined;
  const warning = raw.match(/^Warning:[^.]*\./)?.[0];
  const r = summarizeResult(d);
  const body = r
    ? `Scored ${fmtSigned(r.winner)} for the task-trained reward and ${fmtSigned(r.baseline)} for the untargeted default reward (reference only).`
    : undefined;
  return [warning, body].filter(Boolean).join(" ") || undefined;
}

const upperFirst = (s: string) => (s ? s[0].toUpperCase() + s.slice(1) : s);

/** Short human title: the bundle's own title, else the first clause of the goal. */
export function showcaseTitle(d: Pick<ShowcaseData, "title" | "goal">): string {
  if (d.title) return d.title;
  let t = (d.goal || "").trim().split(/[:;\u2014\u2013]|\.\s|\s-\s/)[0].trim();
  if (t.length > 64) {
    const cut = t.slice(0, 64);
    t = cut.slice(0, Math.max(cut.lastIndexOf(" "), 24)).replace(/[,\s]+$/, "");
  }
  return upperFirst(t.replace(/[.,\s]+$/, ""));
}

/** Fitness description without raw expressions, e.g. "Mean height of the front foot in metres". */
export function metricLabel(d: ShowcaseData): string {
  const raw = d.contract?.fitness?.description ?? "";
  const t = raw
    .replace(/\s*\([^)]*[['][^)]*\)/g, "")
    .split(",")[0]
    .trim();
  return upperFirst(t);
}

export type ShowcaseResult = {
  baseline: number;
  winner: number;
  seeds: number | null;
  claimReady: boolean;
  better: boolean;
};

/** Validated numbers straight from the bundle; null if the bundle has no validation. */
export function summarizeResult(d: ShowcaseData): ShowcaseResult | null {
  const v = d.validation;
  if (v?.treatment?.estimate == null || v?.baseline?.estimate == null) return null;
  const ciRange = v.comparison?.confidence_interval;
  const minimize = d.contract?.fitness?.direction === "minimize";
  return {
    baseline: v.baseline.estimate,
    winner: v.treatment.estimate,
    seeds: v.comparison?.paired_training_seeds ?? v.treatment.independent_training_runs ?? null,
    claimReady: !!v.comparison?.claim_ready,
    better: ciRange ? (minimize ? ciRange.upper < 0 : ciRange.lower > 0) : false,
  };
}

/** Still for a run: the configured poster, else a mid-episode frame (not frame-0, the reset pose) of the winner rollout. */
export function midFrame(d: ShowcaseData, slug?: string): string | undefined {
  const poster = slug ? SHOWCASE_RUNS.find((r) => r.slug === slug)?.poster : undefined;
  if (poster) return poster;
  const k = d.candidates.find((c) => c.isWinner)?.keyframes ?? [];
  return k[2] ?? k[3] ?? k[1] ?? k[0];
}

export const fmtSigned = (v: number) => (v < 0 ? `\u2212${Math.abs(v).toFixed(2)}` : v.toFixed(2));
