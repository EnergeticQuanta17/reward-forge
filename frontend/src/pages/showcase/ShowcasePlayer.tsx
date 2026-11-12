import { useState, useEffect, useMemo } from "react";
import { useParams, Link } from "react-router-dom";
import {
  Play,
  Pause,
  RotateCcw,
  Sparkles,
  Bot,
  Crown,
  AlertTriangle,
  Award,
  Film,
  ArrowRight,
  Target,
  CheckCircle2,
  FastForward,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Slider } from "@/components/ui/slider";

export type ShowcaseData = {
  forge_id: string;
  goal: string;
  environment_id: string;
  algorithm_id: string;
  preset: string;
  recorded_at?: string;
  headline?: string;
  llm_provider?: string;
  llm_model?: string;
  cost_usd?: number | null;
  contract?: {
    interpretation?: string;
    fitness?: {
      description: string;
      per_step_expression: string;
      aggregate: string;
      direction: string;
    };
  };
  best_candidate?: {
    id: string;
    label: string;
    generation: number;
    strategy: string;
    score: number;
    terms: Array<{
      name: string;
      expression: string;
      weight: number;
      intent?: string;
    }>;
  };
  candidates?: Array<{
    id: string;
    label: string;
    generation: number;
    strategy: string;
    score: number | null;
    status: string;
    flags?: Array<{ code: string; severity: string; evidence: string }>;
  }>;
  reflections?: Record<
    string,
    {
      analysis: string;
      per_candidate?: Array<{ candidate_id: string; verdict: string; reason?: string }>;
    }
  >;
  validation?: {
    baseline?: {
      estimate: number;
      confidence_interval?: { lower: number; upper: number };
    };
    treatment?: {
      estimate: number;
      confidence_interval?: { lower: number; upper: number };
    };
    comparison?: {
      estimate: number;
      confidence_interval?: { lower: number; upper: number };
      paired_training_seeds?: number;
    };
  };
};

interface ShowcasePlayerProps {
  slug?: string;
  compact?: boolean;
  autoPlay?: boolean;
}

export function ShowcasePlayer({
  slug: propSlug,
  compact = false,
  autoPlay = true,
}: ShowcasePlayerProps) {
  const { slug: paramSlug } = useParams<{ slug: string }>();
  const slug = propSlug || paramSlug || "hopper-high-jump";
  const [data, setData] = useState<ShowcaseData | null>(null);
  const [isPlaying, setIsPlaying] = useState<boolean>(autoPlay);
  const [step, setStep] = useState<number>(0); // 0: Contract, 1: Gen 0, 2: Gen 1, 3: Final Report
  const [speed, setSpeed] = useState<number>(1);

  // Fetch external report.json if available
  useEffect(() => {
    let active = true;
    fetch(`/showcase/${slug}/report.json`)
      .then((res) => {
        if (!res.ok) throw new Error("No static bundle");
        return res.json();
      })
      .then((json) => {
        if (active) setData(json);
      })
      .catch(() => {
        // No bundle loaded
      });
    return () => {
      active = false;
    };
  }, [slug]);

  // Autoplay progression timer
  useEffect(() => {
    if (!isPlaying) return;
    const maxStep = data ? 3 : 2;
    const intervalTime = (compact ? 3500 : 4500) / speed;
    const timer = setInterval(() => {
      setStep((prev) => {
        if (prev >= maxStep) {
          return compact ? 0 : maxStep;
        }
        return prev + 1;
      });
    }, intervalTime);
    return () => clearInterval(timer);
  }, [isPlaying, speed, compact, data]);

  // Compact Pipeline Explainer Fallback (when no static bundle is loaded)
  if (!data && compact) {
    const pipelineStages = [
      {
        number: "01",
        title: "Goal Contract & Verifiable Fitness",
        subtitle: "Verifiable Fitness Metric Specification",
        description:
          "You specify desired agent behavior in natural language. Forge formalizes a verifiable fitness metric in a sandboxed DSL, establishing an immutable ground truth.",
        formula: "1.0 - abs(obs[2]) / 0.209 (upright stability)",
      },
      {
        number: "02",
        title: "Candidate Search & Hacking Diagnostics",
        subtitle: "Multi-Candidate Parallel Rollouts",
        description:
          "The LLM proposes diverse reward formulations. Stable-Baselines3 agents train in parallel, and automated telemetry catches reward hacking before promotion.",
        formula: "Flags: High-frequency oscillation, action saturation, reward/fitness divergence",
      },
      {
        number: "03",
        title: "Multi-Seed Statistical Validation",
        subtitle: "Paired Seeds & Confidence Intervals",
        description:
          "Winning policies undergo rigorous validation across paired random seeds against default environment rewards, producing verifiable empirical effect sizes.",
        formula: "paired seeds · bootstrap confidence intervals · full run lineage",
      },
    ];

    const currentStage = pipelineStages[Math.min(step, 2)];

    return (
      <div className="overflow-hidden rounded-2xl border border-border bg-card shadow-xl transition-all">
        <div className="flex h-11 items-center justify-between border-b bg-muted/40 px-4">
          <div className="flex items-center gap-2">
            <span className="size-2 rounded-full bg-primary animate-pulse" />
            <span className="font-mono text-xs text-muted-foreground">
              Autonomous Reward Synthesis Pipeline
            </span>
          </div>
          <Badge variant="outline" className="font-mono text-[0.65rem] border-primary/30 text-primary">
            Step {step + 1} of 3: {currentStage.title.split("&")[0]}
          </Badge>
        </div>

        <div className="p-5 space-y-4">
          <div className="space-y-1">
            <span className="font-mono text-[0.68rem] font-bold uppercase tracking-wider text-primary">
              Stage {currentStage.number} · {currentStage.title}
            </span>
            <p className="text-xs text-muted-foreground leading-relaxed">
              {currentStage.description}
            </p>
          </div>

          <div className="rounded-xl border border-primary/20 bg-primary/5 p-3.5 space-y-1 text-xs">
            <span className="text-[0.68rem] text-muted-foreground uppercase font-mono block">
              {currentStage.subtitle}
            </span>
            <code className="block rounded bg-background/80 p-2 font-mono text-[0.72rem] text-primary">
              {currentStage.formula}
            </code>
          </div>

          {/* Scrubber dots */}
          <div className="flex items-center justify-between pt-2 border-t border-border/60">
            <div className="flex gap-1.5">
              {pipelineStages.map((_, i) => (
                <button
                  key={i}
                  type="button"
                  onClick={() => setStep(i)}
                  className={`h-1.5 rounded-full transition-all ${
                    step === i ? "w-6 bg-primary" : "w-2 bg-muted-foreground/30 hover:bg-muted-foreground/50"
                  }`}
                  aria-label={`Go to stage ${i + 1}`}
                />
              ))}
            </div>
            <Button asChild variant="ghost" size="sm" className="h-7 text-xs gap-1 text-primary">
              <Link to="/forge">
                Launch Studio <ArrowRight className="size-3" />
              </Link>
            </Button>
          </div>
        </div>
      </div>
    );
  }

  // Full-page empty state (when no static bundle is loaded)
  if (!data) {
    return (
      <div className="studio-page space-y-8">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 rounded-xl border border-border bg-card p-5">
          <div className="space-y-1">
            <h2 className="font-heading text-lg font-bold text-foreground">
              Recorded Showcase
            </h2>
            <p className="text-xs text-muted-foreground">
              No static showcase bundle found for "{slug}".
            </p>
          </div>
          <Button asChild variant="outline" size="sm">
            <Link to="/forge">
              <Sparkles className="size-3.5" /> Launch Reward Forge
            </Link>
          </Button>
        </div>

        <div className="rounded-2xl border border-dashed border-border bg-card/50 p-12 text-center space-y-4">
          <div className="size-12 rounded-xl bg-primary/10 grid place-items-center text-primary mx-auto">
            <Film className="size-6" />
          </div>
          <div className="space-y-1 max-w-md mx-auto">
            <h3 className="font-heading text-base font-semibold">No Showcase Bundle Found</h3>
            <p className="text-xs text-muted-foreground leading-relaxed">
              Showcase bundles are generated from completed Reward Forge runs. Run a forge locally,
              then export its bundle to review interactive trajectory keyframes and statistical verification.
            </p>
          </div>
          <Button asChild>
            <Link to="/forge">Create New Forge Run</Link>
          </Button>
        </div>
      </div>
    );
  }

  // Render Real Showcase Data (from static bundle or test fixture)
  const candidates = data.candidates || [];
  const currentGen = step === 0 ? -1 : step - 1;
  const visibleCandidates = candidates.filter((c) => c.generation <= currentGen);

  if (compact) {
    return (
      <div className="overflow-hidden rounded-2xl border border-border bg-card shadow-xl transition-all">
        {/* Compact Player Top Bar */}
        <div className="flex h-11 items-center justify-between border-b bg-muted/40 px-4">
          <div className="flex items-center gap-2">
            <span className="size-2 rounded-full bg-emerald-500 animate-pulse" />
            <span className="font-mono text-xs text-muted-foreground">
              Recorded run · {data.environment_id} ({data.algorithm_id})
            </span>
          </div>
          <Badge variant="outline" className="font-mono text-[0.65rem] border-primary/30 text-primary">
            Step {step + 1} of 4: {step === 0 ? "Contract" : step === 3 ? "Validated" : `Gen ${step - 1}`}
          </Badge>
        </div>

        {/* Compact Content Viewport */}
        <div className="p-5 space-y-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <span className="font-heading text-sm font-bold text-foreground">
                "{data.goal}"
              </span>
            </div>
            <p className="text-xs text-muted-foreground line-clamp-2">
              {data.headline || data.contract?.interpretation}
            </p>
          </div>

          {/* Replay Stage Switcher */}
          {step === 0 && (
            <div className="rounded-xl border border-dashed border-primary/40 bg-primary/5 p-4 space-y-2 text-xs">
              <span className="font-mono text-[0.68rem] uppercase text-primary font-bold block">
                01. Contract Specification
              </span>
              <p className="font-medium text-foreground">
                Fitness: {data.contract?.fitness?.description}
              </p>
              <code className="block rounded bg-background/80 p-2 font-mono text-[0.72rem] text-primary">
                {data.contract?.fitness?.per_step_expression} ({data.contract?.fitness?.aggregate})
              </code>
            </div>
          )}

          {(step === 1 || step === 2) && (
            <div className="space-y-3">
              <div className="flex items-center justify-between text-xs">
                <span className="font-mono font-semibold text-foreground">
                  Generation {step - 1} Candidates ({visibleCandidates.length})
                </span>
                <span className="text-[0.68rem] text-muted-foreground">
                  Hacking detector active
                </span>
              </div>
              <div className="grid grid-cols-2 gap-2">
                {visibleCandidates.slice(-2).map((c) => (
                  <div
                    key={c.id}
                    className={`rounded-lg border p-2.5 text-xs space-y-1.5 ${
                      c.flags && c.flags.length > 0
                        ? "border-destructive/60 bg-destructive/10"
                        : "border-border bg-muted/30"
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-semibold truncate">{c.label}</span>
                      {c.flags && c.flags.length > 0 ? (
                        <Badge variant="destructive" className="text-[0.6rem] px-1 py-0">
                          Hacking
                        </Badge>
                      ) : (
                        <span className="font-mono font-bold text-primary">{c.score}</span>
                      )}
                    </div>
                    <p className="text-[0.68rem] text-muted-foreground line-clamp-1 italic">
                      {c.strategy}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {step === 3 && (
            <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/5 p-4 space-y-2 text-xs">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-emerald-400 flex items-center gap-1.5">
                  <Crown className="size-3.5 fill-current" /> Validated Policy Winner
                </span>
                <Badge variant="outline" className="font-mono text-[0.65rem] border-emerald-500/30 text-emerald-400">
                  {data.best_candidate?.label || "Winner"}
                </Badge>
              </div>
              <p className="text-xs text-muted-foreground line-clamp-2">
                {data.headline || data.best_candidate?.strategy}
              </p>
            </div>
          )}

          {/* Stepper Dots & Control Bar */}
          <div className="flex items-center justify-between pt-2 border-t border-border/60">
            <div className="flex gap-1.5">
              {[0, 1, 2, 3].map((s) => (
                <button
                  key={s}
                  type="button"
                  onClick={() => setStep(s)}
                  className={`h-1.5 rounded-full transition-all ${
                    step === s ? "w-6 bg-primary" : "w-2 bg-muted-foreground/30 hover:bg-muted-foreground/50"
                  }`}
                  aria-label={`Jump to step ${s + 1}`}
                />
              ))}
            </div>
            <Button asChild variant="ghost" size="sm" className="h-7 text-xs gap-1 text-primary">
              <Link to={`/showcase/${slug}`}>
                Explore Details <ArrowRight className="size-3" />
              </Link>
            </Button>
          </div>
        </div>
      </div>
    );
  }

  // Full Page Showcase View
  return (
    <div className="studio-page space-y-8">
      {/* Top Provenance Banner (I1) */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 rounded-xl border border-border bg-card p-5">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <span className="font-heading text-lg font-bold text-foreground">
              Recorded Showcase: {data.goal}
            </span>
            <Badge variant="outline" className="font-mono text-xs">
              {data.environment_id}
            </Badge>
          </div>
          <p className="text-xs text-muted-foreground font-mono">
            Recorded run · Forge: {data.forge_id}
            {data.recorded_at ? ` · ${data.recorded_at}` : ""}
            {data.preset ? ` · preset: ${data.preset}` : ""}
          </p>
        </div>

        <div className="flex items-center gap-2">
          <Button asChild variant="outline" size="sm">
            <Link to="/forge">
              <Sparkles className="size-3.5" /> Open Studio
            </Link>
          </Button>
        </div>
      </div>

      {/* Scrub & Playback Control Bar */}
      <div className="rounded-xl border border-border bg-card p-4 space-y-3">
        <div className="flex items-center justify-between gap-4">
          <div className="flex items-center gap-2">
            <Button
              size="sm"
              variant="outline"
              onClick={() => setIsPlaying(!isPlaying)}
              className="size-9 p-0"
              aria-label={isPlaying ? "Pause playback" : "Play playback"}
            >
              {isPlaying ? <Pause className="size-4" /> : <Play className="size-4 fill-current" />}
            </Button>
            <Button
              size="sm"
              variant="ghost"
              onClick={() => setStep(0)}
              className="size-9 p-0 text-muted-foreground"
              aria-label="Reset to start"
            >
              <RotateCcw className="size-4" />
            </Button>
            <Button
              size="sm"
              variant="ghost"
              onClick={() => setSpeed(speed === 1 ? 2 : speed === 2 ? 5 : 1)}
              className="text-xs font-mono"
              aria-label={`Toggle playback speed (${speed}x)`}
            >
              <FastForward className="size-3.5 mr-1" /> {speed}x
            </Button>
          </div>

          <div className="flex-1 max-w-md hidden sm:block">
            <Slider
              value={[step]}
              min={0}
              max={3}
              step={1}
              onValueChange={([v]) => setStep(v)}
            />
          </div>

          <div className="text-xs font-mono text-muted-foreground">
            Phase: {step === 0 ? "Goal Contract" : step === 3 ? "Validation Report" : `Generation ${step - 1}`}
          </div>
        </div>
      </div>

      {/* Showcase Viewport */}
      {step === 0 ? (
        /* Step 0: Goal Contract (U1) */
        <div className="rounded-xl border border-border bg-card p-6 space-y-6">
          <div className="flex items-center justify-between">
            <h3 className="font-heading text-lg font-bold text-foreground flex items-center gap-2">
              <Target className="size-5 text-primary" /> Goal Contract Specification
            </h3>
            <Badge variant="outline" className="font-mono text-xs">
              Phase 0
            </Badge>
          </div>

          <div className="grid gap-4 md:grid-cols-2">
            <div className="space-y-3 rounded-lg border border-border bg-muted/30 p-4">
              <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                Goal Interpretation
              </span>
              <p className="text-sm leading-relaxed text-foreground">
                {data.contract?.interpretation || data.goal}
              </p>
            </div>

            <div className="space-y-3 rounded-lg border border-primary/20 bg-primary/5 p-4">
              <span className="text-xs font-semibold uppercase tracking-wider text-primary">
                Verifiable Fitness Metric
              </span>
              <p className="text-xs text-muted-foreground">
                {data.contract?.fitness?.description || "Fitness evaluated across multi-seed rollouts."}
              </p>
              <code className="block rounded bg-background/80 p-2 font-mono text-xs text-primary">
                {data.contract?.fitness?.per_step_expression} ({data.contract?.fitness?.aggregate})
              </code>
            </div>
          </div>
        </div>
      ) : step === 3 ? (
        /* Step 3: Multi-Seed Statistical Validation */
        <div className="rounded-xl border border-emerald-500/30 bg-card p-6 space-y-6">
          <div className="flex items-center justify-between">
            <h3 className="font-heading text-lg font-bold text-foreground flex items-center gap-2">
              <Award className="size-5 text-emerald-400" /> Multi-Seed Statistical Validation
            </h3>
            <Badge className="bg-emerald-500/20 text-emerald-300 font-mono text-xs">
              {data.validation?.comparison?.paired_training_seeds || 5} Seeds Tested
            </Badge>
          </div>

          <div className="rounded-lg bg-muted/60 p-4 border border-border">
            <p className="text-sm font-semibold text-foreground leading-relaxed">
              {data.headline}
            </p>
          </div>

          {data.best_candidate && (
            <div className="space-y-3">
              <h4 className="font-heading text-sm font-semibold text-foreground">
                Discovered Reward Terms ({data.best_candidate.label})
              </h4>
              <div className="overflow-x-auto rounded-lg border border-border">
                <table className="w-full text-left text-xs font-mono">
                  <thead className="bg-muted text-muted-foreground uppercase text-[0.68rem]">
                    <tr>
                      <th className="p-3">Term</th>
                      <th className="p-3">Expression</th>
                      <th className="p-3 text-right">Weight</th>
                      <th className="p-3">Intent</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border">
                    {data.best_candidate.terms.map((t, idx) => (
                      <tr key={idx}>
                        <td className="p-3 font-semibold">{t.name}</td>
                        <td className="p-3 text-primary">{t.expression}</td>
                        <td className="p-3 text-right font-bold">{t.weight}</td>
                        <td className="p-3 text-muted-foreground font-sans">{t.intent}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      ) : (
        /* Step 1 or 2: Candidates and Reflection */
        <div className="grid gap-6 md:grid-cols-2">
          {/* Generation Candidates */}
          <div className="space-y-4">
            <h3 className="font-heading text-sm font-semibold text-foreground">
              Candidate Pool (Generation {step - 1})
            </h3>
            <div className="space-y-3">
              {visibleCandidates.map((c) => (
                <div
                  key={c.id}
                  className={`rounded-xl border p-4 space-y-2 text-xs transition-all ${
                    c.flags && c.flags.length > 0
                      ? "border-destructive/60 bg-destructive/10"
                      : "border-border bg-card"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-foreground">{c.label}</span>
                    {c.flags && c.flags.length > 0 ? (
                      <Badge variant="destructive" className="font-mono text-[0.65rem]">
                        Hacking Flag
                      </Badge>
                    ) : (
                      <span className="font-mono font-bold text-primary text-sm">
                        Score: {c.score ?? "—"}
                      </span>
                    )}
                  </div>
                  <p className="text-muted-foreground italic">{c.strategy}</p>
                  {c.flags && c.flags.length > 0 && (
                    <p className="text-destructive font-mono text-[0.7rem]">
                      {c.flags[0].evidence}
                    </p>
                  )}
                </div>
              ))}
            </div>
          </div>

          {/* Reflection Feed */}
          <div className="space-y-4">
            <h3 className="font-heading text-sm font-semibold text-foreground flex items-center gap-2">
              <Bot className="size-4 text-primary" /> Automated Reflection
            </h3>
            {data.reflections && data.reflections[String(step - 1)] ? (
              <div className="rounded-xl border border-border bg-card p-5 space-y-3 text-xs">
                <span className="font-mono text-xs text-primary font-bold">
                  Generation {step - 1} Summary
                </span>
                <p className="text-muted-foreground leading-relaxed whitespace-pre-line">
                  {data.reflections[String(step - 1)].analysis}
                </p>
              </div>
            ) : (
              <div className="rounded-xl border border-dashed border-border p-8 text-center text-xs text-muted-foreground">
                Reflection will trigger upon generation evaluation completion.
              </div>
            )}
          </div>
        </div>
      )}

      {/* Showcase Provenance Footer (5.4) */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border/60 pt-4 text-xs text-muted-foreground font-mono">
        <div>
          Reward design: <strong className="text-foreground">{data.llm_provider === "mcp-agent" ? "MCP agent" : (data.llm_provider || "Automated")}</strong> ({data.llm_model || "claude-code"})
        </div>
        <div>
          LLM Cost: <strong className="text-foreground">{data.llm_provider === "mcp-agent" || data.cost_usd == null ? "— (your own plan)" : `$${Number(data.cost_usd).toFixed(3)}`}</strong>
        </div>
      </div>
    </div>
  );
}

export default ShowcasePlayer;
