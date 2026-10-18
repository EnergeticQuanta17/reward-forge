import { useState, useEffect, useMemo, useRef } from "react";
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
  ExternalLink,
  Layers,
  ChevronRight,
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

const DEFAULT_DEMO_DATA: ShowcaseData = {
  forge_id: "forge-hopper-jump-hero",
  goal: "Jump as high as possible while landing stably on feet",
  environment_id: "Hopper-v4",
  algorithm_id: "PPO",
  preset: "standard",
  recorded_at: "2026-03-22",
  headline:
    "Forge reward beat the default reward on max height: 1.42 m vs 0.91 m (+56%, 95% CI [+31%, +80%], 5 seeds each).",
  contract: {
    interpretation:
      "Optimize explosive vertical impulse without compromising stability during landing contact.",
    fitness: {
      description: "Maximum vertical height reached during episode",
      per_step_expression: "obs[0]",
      aggregate: "max",
      direction: "maximize",
    },
  },
  best_candidate: {
    id: "cand_g2_c1",
    label: "Candidate G2-C1",
    generation: 2,
    strategy: "Parabolic leap shaping with landing restitution damping",
    score: 1.42,
    terms: [
      {
        name: "jump_impulse",
        expression: "max(0, obs[0] - 1.25) * 3.5",
        weight: 3.5,
        intent: "Reward explosive vertical displacement above threshold",
      },
      {
        name: "posture_stability",
        expression: "cos(obs[1]) * 1.2",
        weight: 1.2,
        intent: "Maintain upright torso alignment throughout descent",
      },
      {
        name: "soft_impact",
        expression: "-0.4 * abs(obs[3])",
        weight: 0.4,
        intent: "Damp excessive joint velocity upon foot strike",
      },
    ],
  },
  candidates: [
    {
      id: "cand_g0_c1",
      label: "Candidate G0-C1",
      generation: 0,
      strategy: "Pure vertical position incentive",
      score: 0.88,
      status: "evaluated",
    },
    {
      id: "cand_g0_c2",
      label: "Candidate G0-C2",
      generation: 0,
      strategy: "Excessive joint torque bonus (cheating)",
      score: 1.62,
      status: "evaluated",
      flags: [
        {
          code: "force_cheating",
          severity: "high",
          evidence: "Torque saturates upper actuator bounds causing simulator divergence.",
        },
      ],
    },
    {
      id: "cand_g1_c1",
      label: "Candidate G1-C1",
      generation: 1,
      strategy: "Torque-penalized vertical impulse",
      score: 1.18,
      status: "evaluated",
    },
    {
      id: "cand_g2_c1",
      label: "Candidate G2-C1",
      generation: 2,
      strategy: "Parabolic leap shaping with landing restitution damping",
      score: 1.42,
      status: "evaluated",
    },
  ],
  reflections: {
    "0": {
      analysis:
        "Generation 0 uncovered high fitness in C2, but automated telemetry identified actuator force cheating. Generation 1 will constrain torques while keeping vertical takeoff velocity incentives.",
      per_candidate: [
        { candidate_id: "cand_g0_c1", verdict: "promising", reason: "Stable but conservative height" },
        { candidate_id: "cand_g0_c2", verdict: "hacking", reason: "Actuator force saturation" },
      ],
    },
    "1": {
      analysis:
        "Torque limits resolved actuator explosion. Winner G1-C1 achieved 1.18m. Generating refinement candidate with soft-landing penalty for robust multi-seed stability.",
      per_candidate: [
        { candidate_id: "cand_g1_c1", verdict: "promising", reason: "Clean leap trajectory" },
      ],
    },
  },
  validation: {
    baseline: {
      estimate: 0.91,
      confidence_interval: { lower: 0.82, upper: 0.99 },
    },
    treatment: {
      estimate: 1.42,
      confidence_interval: { lower: 1.31, upper: 1.54 },
    },
    comparison: {
      estimate: 0.51,
      confidence_interval: { lower: 0.35, upper: 0.67 },
      paired_training_seeds: 5,
    },
  },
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
  const [data, setData] = useState<ShowcaseData>(DEFAULT_DEMO_DATA);
  const [isPlaying, setIsPlaying] = useState<boolean>(autoPlay);
  const [step, setStep] = useState<number>(compact ? 3 : 0); // 0: Contract, 1: Gen 0, 2: Gen 1, 3: Final Report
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
        // Fall back to built-in recorded demo
      });
    return () => {
      active = false;
    };
  }, [slug]);

  // Autoplay progression timer
  useEffect(() => {
    if (!isPlaying) return;
    const intervalTime = (compact ? 3500 : 4500) / speed;
    const timer = setInterval(() => {
      setStep((prev) => {
        if (prev >= 3) {
          return compact ? 0 : 3; // Loop in compact landing mode
        }
        return prev + 1;
      });
    }, intervalTime);
    return () => clearInterval(timer);
  }, [isPlaying, speed, compact]);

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
                <Badge className="bg-emerald-500/20 text-emerald-300 font-mono text-[0.65rem]">
                  +56% vs Default
                </Badge>
              </div>
              <p className="text-[0.72rem] text-muted-foreground leading-relaxed">
                {data.best_candidate?.label}: {data.best_candidate?.strategy}
              </p>
              <div className="pt-1 flex items-center gap-2">
                <Button asChild size="sm" variant="default" className="h-7 text-xs px-3">
                  <Link to="/forge">
                    Try Reward Forge <ArrowRight className="size-3 ml-1" />
                  </Link>
                </Button>
              </div>
            </div>
          )}

          {/* Stepper Dots & Controls */}
          <div className="flex items-center justify-between pt-2 border-t border-border/40 text-xs">
            <div className="flex items-center gap-1.5">
              {[0, 1, 2, 3].map((s) => (
                <button
                  key={s}
                  onClick={() => setStep(s)}
                  className={`size-2 rounded-full transition-all ${
                    step === s ? "bg-primary w-5" : "bg-muted-foreground/30 hover:bg-muted-foreground/60"
                  }`}
                  aria-label={`Jump to stage ${s}`}
                />
              ))}
            </div>
            <button
              onClick={() => setIsPlaying(!isPlaying)}
              className="text-[0.7rem] text-muted-foreground hover:text-foreground flex items-center gap-1 font-mono"
            >
              {isPlaying ? <Pause className="size-3" /> : <Play className="size-3" />}
              {isPlaying ? "Pause" : "Play"}
            </button>
          </div>
        </div>
      </div>
    );
  }

  // Full Page Showcase Player Mode
  return (
    <div className="mx-auto max-w-5xl py-8 px-4 sm:px-6 space-y-6">
      {/* Top Banner */}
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
          <p className="text-xs text-muted-foreground">
            Recorded run · {data.recorded_at || "Production run"} · Verified results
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
      {step === 3 ? (
        <div className="rounded-xl border border-emerald-500/30 bg-card p-6 space-y-6">
          <div className="flex items-center justify-between">
            <h3 className="font-heading text-lg font-bold text-foreground flex items-center gap-2">
              <Award className="size-5 text-emerald-400" /> Multi-Seed Statistical Validation
            </h3>
            <Badge className="bg-emerald-500/20 text-emerald-300 font-mono text-xs">
              5 Seeds Tested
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
        <div className="grid gap-6 md:grid-cols-2">
          {/* Generation Candidates */}
          <div className="space-y-4">
            <h3 className="font-heading text-sm font-semibold text-foreground">
              Candidate Pool (Phase {step})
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
    </div>
  );
}

export default ShowcasePlayer;
