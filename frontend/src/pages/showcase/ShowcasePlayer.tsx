import { useState, useEffect } from "react";
import { useParams, Link } from "react-router-dom";
import { Play, Pause, RotateCcw, Sparkles, Bot, Crown, Film, ShieldAlert, Target, Trophy, FlaskConical } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { SiteHeader } from "@/components/site/SiteHeader";
import { SiteFooter } from "@/components/site/SiteFooter";
import { IS_SHOWCASE_ONLY } from "@/config/public-mode";
import { SCORE_ROLE_COPY, seedsLabel } from "@/lib/evidence";
import { MiniMarkdown } from "./MiniMarkdown";
import { BeforeAfter } from "./BeforeAfter";
import { EvidenceBadge } from "./EvidenceBadge";
import { useShowcase } from "./useShowcase";
import {
  DEFAULT_SHOWCASE_SLUG,
  comparisonNote,
  neutralHeadline,
  SHOWCASE_RUNS,
  fmtSigned,
  mediaUrl,
  metricLabel,
  showcaseTitle,
  summarizeResult,
  type ShowcaseCandidate,
} from "./showcase-data";

export type { ShowcaseData } from "./showcase-data";

const fmt = (n?: number | null) => (n == null ? "—" : Number(n).toFixed(2));

const SPEEDS = [1, 2, 5];

function CandidateCard({ slug, c }: { slug: string; c: ShowcaseCandidate }) {
  const flagged = !!c.flags?.length;
  const [failed, setFailed] = useState(false);
  const thumb = c.keyframes?.[2] ?? c.keyframes?.[0];
  const poster = thumb ? mediaUrl(slug, thumb) : undefined;
  return (
    <div
      className={`space-y-2.5 rounded-xl border p-4 text-sm ${
        flagged ? "border-destructive/60 bg-destructive/10" : "border-border bg-card"
      }`}
    >
      <div className="flex items-start justify-between gap-2">
        <span className="flex items-center gap-1.5 font-semibold text-foreground">
          {c.isWinner && <Crown className="size-4 fill-current text-amber-500" aria-label="Winner" />}
          {c.label}
        </span>
        <span className="flex shrink-0 items-center gap-2">
          {c.verdict && (
            <Badge variant={c.verdict === "hacking" ? "destructive" : "outline"} className="text-xs">
              {c.verdict}
            </Badge>
          )}
          {c.score != null && (
            <span className="font-mono text-sm font-bold text-primary" title={SCORE_ROLE_COPY.search.tooltip}>
              {SCORE_ROLE_COPY.search.label} {fmt(c.score)}
            </span>
          )}
        </span>
      </div>
      {c.strategy && <p className="text-muted-foreground">{c.strategy}</p>}
      {c.reason && <p className="text-foreground/80">{c.reason}</p>}
      {c.flags?.map((f, i) => (
        <p key={i} className="font-mono text-xs text-destructive">
          {f.code}: {f.evidence}
        </p>
      ))}
      {c.video && !failed ? (
        <video
          src={mediaUrl(slug, c.video)}
          poster={poster}
          controls
          muted
          loop
          playsInline
          preload="metadata"
          aria-label={`${c.label} rollout`}
          onError={() => setFailed(true)}
          className="aspect-video w-full rounded-lg border border-border bg-black object-contain"
        />
      ) : poster ? (
        <img
          src={poster}
          alt={`${c.label}, mid-episode frame`}
          loading="lazy"
          onError={(e) => ((e.currentTarget as HTMLImageElement).style.display = "none")}
          className="aspect-video w-full rounded-lg border border-border object-cover"
        />
      ) : null}
    </div>
  );
}

type Step = { kind: "goal" | "tried" | "cheating" | "winner"; label: string; gen?: number };

export function ShowcasePlayer({ slug: propSlug }: { slug?: string }) {
  const { slug: paramSlug } = useParams<{ slug: string }>();
  const slug = propSlug || paramSlug || DEFAULT_SHOWCASE_SLUG;
  const { data, loading } = useShowcase(slug);
  const [isPlaying, setIsPlaying] = useState(false);
  const [step, setStep] = useState(0);
  const [speed, setSpeed] = useState(1);

  useEffect(() => setStep(0), [slug]);

  useEffect(() => {
    document.title = data ? `${showcaseTitle(data)} · RL Studio` : "Recorded runs · RL Studio";
  }, [data]);

  const steps: Step[] = data
    ? [
        { kind: "goal", label: "Goal" },
        ...data.generations.map((g, i): Step => ({
          kind: "tried",
          gen: g,
          label: data.generations.length > 1 ? `Rewards tried ${i + 1}` : "Rewards tried",
        })),
        ...(data.candidates.some((c) => c.flags?.length) ? [{ kind: "cheating", label: "Cheating caught" } as Step] : []),
        { kind: "winner", label: "Winner" },
      ]
    : [];
  const lastStep = steps.length - 1;

  useEffect(() => {
    if (!isPlaying || lastStep < 1) return;
    const timer = setInterval(() => {
      setStep((prev) => {
        if (prev >= lastStep) {
          setIsPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, 4500 / speed);
    return () => clearInterval(timer);
  }, [isPlaying, speed, lastStep]);

  if (loading) {
    return (
      <div className="flex min-h-screen flex-col bg-background text-foreground">
        <SiteHeader />
        <main className="mx-auto w-full max-w-[1200px] flex-1 px-4 py-16 text-sm text-muted-foreground sm:px-8">
          <h1 className="sr-only">Loading recorded run</h1>
          Loading recorded run…
        </main>
        <SiteFooter />
      </div>
    );
  }

  if (!data) {
    return (
      <div className="flex min-h-screen flex-col bg-background text-foreground">
        <SiteHeader />
        <main className="mx-auto w-full max-w-[1200px] flex-1 px-4 py-12 sm:px-8">
          <div className="space-y-4 rounded-2xl border border-dashed border-border bg-card/50 p-10 text-center sm:p-12">
            <div className="mx-auto grid size-12 place-items-center rounded-xl bg-primary/10 text-primary">
              <Film className="size-6" aria-hidden />
            </div>
            <div className="mx-auto max-w-md space-y-1.5">
              <h1 className="font-heading text-xl font-semibold">That recorded run isn't here</h1>
              <p className="text-sm text-muted-foreground">Pick one of the recorded runs below.</p>
            </div>
            <div className="flex flex-wrap justify-center gap-2">
              {SHOWCASE_RUNS.map((r) => (
                <Button key={r.slug} asChild variant="outline" size="sm">
                  <Link to={`/showcase/${r.slug}`}>{r.title}</Link>
                </Button>
              ))}
              {!IS_SHOWCASE_ONLY && (
                <Button asChild variant="ghost" size="sm">
                  <Link to="/forge">
                    <Sparkles className="size-3.5" aria-hidden /> Open Reward Forge
                  </Link>
                </Button>
              )}
            </div>
          </div>
        </main>
        <SiteFooter />
      </div>
    );
  }

  const current = steps[Math.min(step, lastStep)];
  const genCandidates = current.kind === "tried" ? data.candidates.filter((c) => c.generation === current.gen) : [];
  const flagged = data.candidates.filter((c) => c.flags?.length);
  const result = summarizeResult(data);
  const metric = metricLabel(data);
  const terms = data.best_candidate?.terms ?? [];
  const fitnessExpr = data.contract?.fitness?.per_step_expression;
  const llm = data.llm_provider === "mcp-agent" || !data.llm_provider ? "an LLM agent" : `an LLM (${data.llm_provider})`;

  return (
    <div className="flex min-h-screen flex-col bg-background text-foreground">
      <SiteHeader />
      <main className="mx-auto w-full max-w-[1200px] flex-1 space-y-12 px-4 py-8 sm:px-8 sm:py-12">
        {SHOWCASE_RUNS.length > 1 && (
          <nav aria-labelledby="runs-label" className="flex flex-col gap-2.5 sm:flex-row sm:items-center sm:gap-4">
            <span id="runs-label" className="text-sm font-medium text-muted-foreground">
              Recorded runs
            </span>
            <div className="flex flex-wrap gap-2">
              {SHOWCASE_RUNS.map((r) => (
                <Link
                  key={r.slug}
                  to={`/showcase/${r.slug}`}
                  aria-current={r.slug === slug ? "page" : undefined}
                  className={`inline-flex min-h-11 items-center rounded-full border px-4 text-sm font-medium transition-colors ${
                    r.slug === slug
                      ? "border-primary bg-primary/10 text-primary"
                      : "border-border text-muted-foreground hover:border-foreground/30 hover:text-foreground"
                  }`}
                >
                  {r.title}
                </Link>
              ))}
            </div>
          </nav>
        )}

        <header className="max-w-3xl space-y-5">
          <h1 className="font-heading text-4xl font-extrabold leading-[1.05] tracking-tight text-balance sm:text-6xl">
            {showcaseTitle(data)}
          </h1>
          <blockquote className="border-l-2 border-primary/50 pl-4 text-base leading-relaxed text-muted-foreground sm:text-lg">
            <p>
              <span className="sr-only">The prompt given to Forge: </span>“{data.goal}”
            </p>
          </blockquote>
        </header>

        {result && (
          <section aria-label="Result" className="space-y-3">
            <p className="font-heading text-5xl font-extrabold tabular-nums tracking-tight sm:text-7xl">
              <span className="text-muted-foreground">{fmtSigned(result.baseline)}</span>
              <span className="mx-3 text-muted-foreground/60 sm:mx-5" aria-label="became">
                →
              </span>
              <span className="text-primary">{fmtSigned(result.winner)}</span>
            </p>
            <p className="max-w-2xl text-base text-foreground">
              {metric ? `${metric}: ` : ""}{result.baselineLabel.toLowerCase()} versus Forge reward, each retrained from scratch.
            </p>
            <p className="flex flex-wrap items-center gap-2 text-sm text-muted-foreground">
              <span className="font-semibold text-foreground" title={SCORE_ROLE_COPY.validated.tooltip}>
                {SCORE_ROLE_COPY.validated.label}
              </span>
              {result.seeds != null && <span>· {seedsLabel(result.seeds)}</span>}
              <EvidenceBadge claimReady={result.claimReady} />
            </p>
            <p className="max-w-2xl rounded-lg border border-border bg-muted/50 p-3 text-xs leading-relaxed text-muted-foreground">
              {comparisonNote(result)}
            </p>
          </section>
        )}

        <BeforeAfter slug={slug} data={data} />

        <section aria-labelledby="story" className="space-y-6">
          <div className="space-y-1.5">
            <h2 id="story" className="font-heading text-2xl font-bold sm:text-3xl">
              How Forge got there
            </h2>
            <p className="text-muted-foreground">Step through it, or let it play.</p>
          </div>

          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <ol className="flex flex-wrap gap-2" aria-label="Steps">
              {steps.map((s, i) => (
                <li key={s.label}>
                  <button
                    type="button"
                    onClick={() => setStep(i)}
                    aria-current={i === step ? "step" : undefined}
                    className={`inline-flex min-h-11 items-center gap-2 rounded-full border px-4 text-sm font-medium transition-colors ${
                      i === step
                        ? "border-primary bg-primary text-primary-foreground"
                        : "border-border text-muted-foreground hover:border-foreground/30 hover:text-foreground"
                    }`}
                  >
                    <span className="font-mono text-xs opacity-80">{i + 1}</span>
                    {s.label}
                  </button>
                </li>
              ))}
            </ol>

            <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Playback">
              <Button
                variant="outline"
                onClick={() => {
                  if (!isPlaying && step >= lastStep) setStep(0);
                  setIsPlaying(!isPlaying);
                }}
                className="min-h-11 gap-2"
                aria-label={isPlaying ? "Pause walkthrough" : "Play walkthrough"}
              >
                {isPlaying ? <Pause className="size-4" /> : <Play className="size-4 fill-current" />}
                {isPlaying ? "Pause" : "Play"}
              </Button>
              <Button variant="ghost" onClick={() => setStep(0)} className="size-11 p-0 text-muted-foreground" aria-label="Back to the first step">
                <RotateCcw className="size-4" />
              </Button>
              <div className="flex items-center gap-2 sm:pl-1">
                <span id="speed-label" className="whitespace-nowrap text-sm text-muted-foreground">
                  Playback speed
                </span>
                <div role="radiogroup" aria-labelledby="speed-label" className="flex overflow-hidden rounded-lg border border-border">
                  {SPEEDS.map((s) => (
                    <button
                      key={s}
                      type="button"
                      role="radio"
                      aria-checked={speed === s}
                      onClick={() => setSpeed(s)}
                      className={`min-h-11 min-w-11 px-3 font-mono text-sm transition-colors ${
                        speed === s ? "bg-primary text-primary-foreground" : "text-muted-foreground hover:bg-muted"
                      }`}
                    >
                      {s}x
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </div>

          <p className="text-sm text-muted-foreground" aria-live="polite">
            Step {Math.min(step, lastStep) + 1} of {steps.length} · {current.label}
          </p>

          {current.kind === "goal" && (
            <div className="space-y-5 rounded-2xl border border-border bg-card p-5 sm:p-7">
              <h3 className="flex items-center gap-2 font-heading text-xl font-bold">
                <Target className="size-5 text-primary" aria-hidden /> Goal
              </h3>
              <div className="grid gap-4 md:grid-cols-2">
                <div className="space-y-2 rounded-xl border border-border bg-muted/30 p-4">
                  <h4 className="text-sm font-semibold text-foreground">What Forge understood</h4>
                  <MiniMarkdown text={data.contract?.interpretation || data.goal} className="text-sm text-foreground" />
                </div>
                <div className="space-y-2 rounded-xl border border-primary/20 bg-primary/5 p-4">
                  <h4 className="text-sm font-semibold text-foreground">How success is scored</h4>
                  <p className="text-sm text-muted-foreground">{metric || data.contract?.fitness?.description}</p>
                  {fitnessExpr && (
                    <details className="group text-sm">
                      <summary className="inline-flex min-h-9 cursor-pointer items-center font-medium text-primary underline-offset-4 hover:underline">
                        Show the maths
                      </summary>
                      <code className="mt-2 block break-all rounded bg-background/80 p-2 font-mono text-xs text-primary">
                        {fitnessExpr} ({data.contract?.fitness?.aggregate})
                      </code>
                    </details>
                  )}
                </div>
              </div>
            </div>
          )}

          {current.kind === "tried" && (
            <div className="grid gap-6 md:grid-cols-2">
              <div className="space-y-3">
                <h3 className="flex items-center gap-2 font-heading text-xl font-bold">
                  <FlaskConical className="size-5 text-primary" aria-hidden /> Rewards tried
                  <span className="sr-only"> (round {(current.gen ?? 0) + 1})</span>
                </h3>
                {genCandidates.length === 0 ? (
                  <p className="text-sm text-muted-foreground">No candidates recorded.</p>
                ) : (
                  genCandidates.map((c) => <CandidateCard key={c.id} slug={slug} c={c} />)
                )}
              </div>
              <div className="space-y-3">
                <h3 className="flex items-center gap-2 font-heading text-xl font-bold">
                  <Bot className="size-5 text-primary" aria-hidden /> What Forge learned
                </h3>
                {data.reflections[current.gen ?? 0] ? (
                  <MiniMarkdown
                    text={data.reflections[current.gen ?? 0]}
                    className="rounded-xl border border-border bg-card p-5 text-sm text-muted-foreground"
                  />
                ) : (
                  <p className="rounded-xl border border-dashed border-border p-6 text-center text-sm text-muted-foreground">
                    No reflection recorded.
                  </p>
                )}
              </div>
            </div>
          )}

          {current.kind === "cheating" && (
            <div className="space-y-4">
              <h3 className="flex items-center gap-2 font-heading text-xl font-bold">
                <ShieldAlert className="size-5 text-destructive" aria-hidden /> Cheating caught
              </h3>
              <p className="max-w-2xl text-muted-foreground">
                These rewards showed signs of exploiting the simulator instead of doing the task. Forge flagged them and ranks them below clean ones.
              </p>
              <div className="grid gap-4 md:grid-cols-2">
                {flagged.map((c) => (
                  <CandidateCard key={c.id} slug={slug} c={c} />
                ))}
              </div>
            </div>
          )}

          {current.kind === "winner" && (
            <div className="space-y-5 rounded-2xl border border-emerald-500/30 bg-card p-5 sm:p-7">
              <h3 className="flex items-center gap-2 font-heading text-xl font-bold">
                <Trophy className="size-5 text-emerald-500" aria-hidden /> Winner
                {data.best_candidate && <span className="font-normal text-muted-foreground">· {data.best_candidate.label}</span>}
              </h3>
              {neutralHeadline(data) && (
                <p className="rounded-xl border border-border bg-muted/60 p-4 text-sm font-semibold leading-relaxed text-foreground">
                  {neutralHeadline(data)}
                </p>
              )}
              {result && (
                <p className="flex flex-wrap items-center gap-2 text-sm text-muted-foreground">
                  {result.seeds != null && <span>{seedsLabel(result.seeds)}</span>}
                  <EvidenceBadge claimReady={result.claimReady} />
                </p>
              )}
              {terms.length > 0 && (
                <div className="space-y-3">
                  <h4 className="font-heading text-base font-semibold text-foreground">
                    Reward terms ({data.best_candidate?.label})
                  </h4>
                  <ul className="space-y-2 text-sm">
                    {terms.map((t, i) => (
                      <li key={i} className="text-muted-foreground">
                        <span className="font-semibold text-foreground">{t.name.replace(/_/g, " ")}</span>
                        {t.intent ? ` — ${t.intent}` : ""}
                      </li>
                    ))}
                  </ul>
                  <details className="text-sm">
                    <summary className="inline-flex min-h-9 cursor-pointer items-center font-medium text-primary underline-offset-4 hover:underline">
                      Show the maths
                    </summary>
                    <div className="mt-2 overflow-x-auto rounded-lg border border-border">
                      <table className="w-full text-left font-mono text-xs">
                        <thead className="bg-muted text-muted-foreground">
                          <tr>
                            <th className="p-3">Term</th>
                            <th className="p-3">Expression</th>
                            <th className="p-3 text-right">Weight</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-border">
                          {terms.map((t, idx) => (
                            <tr key={idx}>
                              <td className="p-3 font-semibold">{t.name}</td>
                              <td className="p-3 text-primary">{t.expression}</td>
                              <td className="p-3 text-right font-bold">{t.weight}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </details>
                </div>
              )}
            </div>
          )}
        </section>

        <p className="border-t border-border/60 pt-5 text-sm text-muted-foreground">
          Reward designed by {llm} · trained with {data.algorithm_id || "PPO"}
          {result?.seeds != null ? ` · ${seedsLabel(result.seeds)}` : ""}
        </p>
      </main>
      <SiteFooter />
    </div>
  );
}

export default ShowcasePlayer;
