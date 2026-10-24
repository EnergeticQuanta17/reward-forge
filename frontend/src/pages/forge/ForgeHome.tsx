import { useState, useMemo } from "react";
import { useNavigate, Link } from "react-router-dom";
import {
  Sparkles,
  Bot,
  Play,
  ArrowRight,
  Flame,
  KeyRound,
  Gamepad2,
  Clock,
  Layers,
  Cpu,
  Eye,
} from "lucide-react";
import { PageHeader, EmptyState, StatusBadge, type StudioStatus } from "@/components/studio";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";
import { useForgeCapabilities, useForges, useDraftForge } from "./forge-data";

function toStudioStatus(status: string): StudioStatus {
  switch (status) {
    case "completed":
    case "evaluated":
      return "completed";
    case "running":
    case "training":
    case "validating":
      return "running";
    case "queued":
      return "queued";
    case "paused":
      return "paused";
    case "failed":
    case "rejected":
    case "cancelled":
      return "failed";
    case "draft":
    case "drafting":
    case "awaiting_approval":
    default:
      return "draft";
  }
}

const EXAMPLE_GOALS = [
  {
    env: "Hopper-v5",
    label: "Hopper: High Jump",
    goal: "Jump as high as possible and land without falling.",
  },
  {
    env: "Hopper-v5",
    label: "Hopper: Smooth Forward",
    goal: "Hop forward smoothly while keeping the torso upright.",
  },
  {
    env: "HalfCheetah-v5",
    label: "HalfCheetah: Run Backwards",
    goal: "Run backwards as fast as possible.",
  },
  {
    env: "LunarLander-v3",
    label: "LunarLander: Soft Landing",
    goal: "Land softly between the flags using as little fuel as possible.",
  },
  {
    env: "CartPole-v1",
    label: "CartPole: Centered Balance",
    goal: "Keep the pole balanced while staying near the center of the track.",
  },
];

const ENVIRONMENTS = [
  {
    id: "CartPole-v1",
    name: "CartPole",
    domain: "Classic Control",
    description: "Balance a pole on a cart using discrete left/right forces.",
    obs: "4 obs",
    action: "Discrete(2)",
    defaultAlgo: "PPO",
  },
  {
    id: "LunarLander-v3",
    name: "Lunar Lander",
    domain: "Box2D Simulation",
    description: "Navigate lander safely to landing pad between flags.",
    obs: "8 obs",
    action: "Discrete(4)",
    defaultAlgo: "PPO",
  },
  {
    id: "Hopper-v5",
    name: "Hopper",
    domain: "MuJoCo Physics",
    description: "Single-legged planar robot hopping forward or leaping.",
    obs: "11 obs",
    action: "Box(3,)",
    defaultAlgo: "PPO",
  },
  {
    id: "HalfCheetah-v5",
    name: "HalfCheetah",
    domain: "MuJoCo Physics",
    description: "Two-legged planar cheetah running forward or backwards.",
    obs: "17 obs",
    action: "Box(6,)",
    defaultAlgo: "PPO",
  },
];

const PRESETS = [
  {
    id: "quick",
    name: "Quick",
    estimate: "~1–2 min",
    details: "1 gen · 2 cands · 1 seed",
    description: "Fast smoke test and feasibility check",
  },
  {
    id: "standard",
    name: "Standard",
    estimate: "~5–8 min",
    details: "3 gens · 4 cands · 3 seeds",
    description: "Recommended: thorough exploration and reflection",
  },
  {
    id: "thorough",
    name: "Thorough",
    estimate: "~15–20 min",
    details: "5 gens · 6 cands · 5 seeds",
    description: "Publication-grade evaluation and multi-seed bounds",
  },
];

export default function ForgeHome() {
  const navigate = useNavigate();
  const { data: capabilities, isLoading: capsLoading } = useForgeCapabilities();
  const { data: forges, isLoading: forgesLoading } = useForges();
  const draftMutation = useDraftForge();

  const [goal, setGoal] = useState("");
  const [selectedEnv, setSelectedEnv] = useState("CartPole-v1");
  const [selectedPreset, setSelectedPreset] = useState("quick");

  const currentEnv = useMemo(
    () => ENVIRONMENTS.find((e) => e.id === selectedEnv) || ENVIRONMENTS[0],
    [selectedEnv]
  );

  const handleSelectExample = (eg: (typeof EXAMPLE_GOALS)[0]) => {
    setGoal(eg.goal);
    setSelectedEnv(eg.env);
  };

  const handleDraft = async () => {
    if (!goal.trim() || draftMutation.isPending) return;

    try {
      const record = await draftMutation.mutateAsync({
        goal: goal.trim(),
        environment_id: selectedEnv,
        algorithm_id: currentEnv.defaultAlgo,
        preset: selectedPreset,
      });
      navigate(`/forge/${record.id}`);
    } catch (err) {
      console.error("Drafting failed:", err);
    }
  };

  const providerReady = capabilities?.provider_ready ?? true;

  return (
    <div className="studio-page space-y-10">
      <PageHeader
        eyebrow="Autonomous Reward Design & Policy Synthesis"
        title="Reward Forge"
        description="Describe an agent behavior in natural language. Forge designs candidate reward formulas in a sandboxed DSL, trains policies in parallel, detects reward hacking, and validates improvements."
        actions={
          <Button asChild variant="outline" size="sm">
            <Link to="/showcase/hopper-high-jump">
              <Eye className="size-4" /> Watch recorded forge
            </Link>
          </Button>
        }
      />

      {/* Provider API key alert if not configured */}
      {!capsLoading && !providerReady && (
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-5 text-amber-200">
          <div className="flex items-start gap-3">
            <KeyRound className="mt-0.5 size-5 shrink-0 text-amber-400" />
            <div className="space-y-1">
              <h4 className="font-semibold text-amber-300">Anthropic API Key Not Detected</h4>
              <p className="text-xs text-amber-200/80 leading-relaxed">
                To design rewards using Claude Opus/Sonnet, set{" "}
                <code className="rounded bg-black/40 px-1 py-0.5 font-mono text-[0.7rem]">
                  ANTHROPIC_API_KEY
                </code>{" "}
                in <code className="rounded bg-black/40 px-1 py-0.5 font-mono text-[0.7rem]">backend/.env</code>.
                Alternatively, run in offline demo mode with{" "}
                <code className="rounded bg-black/40 px-1 py-0.5 font-mono text-[0.7rem]">
                  FORGE_LLM_PROVIDER=fake
                </code>.
              </p>
            </div>
          </div>
        </div>
      )}

      {/* Hero Composer Section */}
      <section className="space-y-6 rounded-2xl border border-border bg-card p-6 shadow-sm sm:p-8">
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <label htmlFor="forge-goal" className="flex items-center gap-2 text-sm font-semibold">
              <Sparkles className="size-4 text-primary" /> What should the agent do?
            </label>
            <span className="text-xs text-muted-foreground">Natural language behavior description</span>
          </div>
          <Textarea
            id="forge-goal"
            value={goal}
            onChange={(e) => setGoal(e.target.value)}
            placeholder="e.g. Keep the pole balanced upright while staying centered on the track without oscillating rapidly..."
            className="min-h-[110px] text-base leading-relaxed resize-y"
            disabled={draftMutation.isPending}
          />
        </div>

        {/* Example goal chips */}
        <div className="space-y-2">
          <span className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
            Example Goals
          </span>
          <div className="flex flex-wrap gap-2">
            {EXAMPLE_GOALS.map((eg, idx) => (
              <button
                key={idx}
                type="button"
                onClick={() => handleSelectExample(eg)}
                className="rounded-full border border-border/80 bg-accent/40 px-3 py-1 text-xs text-muted-foreground transition hover:border-primary/40 hover:bg-accent hover:text-foreground"
              >
                {eg.label}
              </button>
            ))}
          </div>
        </div>

        {/* Environment Picker Grid */}
        <div className="space-y-3">
          <span className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
            Target Environment
          </span>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {ENVIRONMENTS.map((env) => {
              const isSelected = selectedEnv === env.id;
              return (
                <button
                  key={env.id}
                  type="button"
                  onClick={() => setSelectedEnv(env.id)}
                  className={cn(
                    "flex flex-col justify-between rounded-xl border p-4 text-left transition-all",
                    isSelected
                      ? "border-primary bg-primary/5 ring-1 ring-primary shadow-sm"
                      : "border-border/80 bg-card hover:border-border hover:bg-accent/40"
                  )}
                >
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between">
                      <span className="font-heading text-sm font-semibold">{env.name}</span>
                      <Gamepad2 className={cn("size-4", isSelected ? "text-primary" : "text-muted-foreground")} />
                    </div>
                    <span className="block font-mono text-[0.65rem] text-muted-foreground">
                      {env.domain}
                    </span>
                    <p className="line-clamp-2 text-xs leading-5 text-muted-foreground">
                      {env.description}
                    </p>
                  </div>
                  <div className="mt-4 flex items-center justify-between pt-2 border-t border-border/50 text-[0.65rem] font-mono text-muted-foreground">
                    <span>{env.obs}</span>
                    <span>{env.action}</span>
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        {/* Preset Selector */}
        <div className="space-y-3">
          <span className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
            Exploration Preset
          </span>
          <div className="grid gap-3 sm:grid-cols-3">
            {PRESETS.map((p) => {
              const isSelected = selectedPreset === p.id;
              return (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => setSelectedPreset(p.id)}
                  className={cn(
                    "rounded-xl border p-4 text-left transition-all",
                    isSelected
                      ? "border-primary bg-primary/5 ring-1 ring-primary shadow-sm"
                      : "border-border/80 bg-card hover:border-border hover:bg-accent/40"
                  )}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-sm font-semibold">{p.name}</span>
                    <span className="flex items-center gap-1 font-mono text-xs text-primary">
                      <Clock className="size-3" /> {p.estimate}
                    </span>
                  </div>
                  <span className="mt-1 block font-mono text-[0.68rem] text-muted-foreground">
                    {p.details}
                  </span>
                  <p className="mt-2 text-xs text-muted-foreground leading-normal">
                    {p.description}
                  </p>
                </button>
              );
            })}
          </div>
        </div>

        {/* Action Button & Error */}
        <div className="flex flex-col sm:flex-row items-center justify-between gap-4 pt-4 border-t border-border/70">
          <div className="text-xs text-muted-foreground">
            Generates a Goal Contract with candidate formulas for review before training begins.
          </div>
          <Button
            size="lg"
            onClick={handleDraft}
            disabled={!goal.trim() || draftMutation.isPending}
            className="w-full sm:w-auto min-w-[200px]"
          >
            {draftMutation.isPending ? (
              <>
                <Sparkles className="size-4 animate-spin" />
                Drafting contract…
              </>
            ) : (
              <>
                <Sparkles className="size-4" />
                Draft reward functions
              </>
            )}
          </Button>
        </div>

        {draftMutation.isError && (
          <p className="text-xs text-destructive">
            Error drafting contract: {(draftMutation.error as Error)?.message}
          </p>
        )}
      </section>

      {/* Recent Forges List */}
      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="font-heading text-lg font-semibold tracking-tight">Recent Forges</h2>
            <p className="text-xs text-muted-foreground">Active, validating, and completed reward evolution runs</p>
          </div>
          <Button asChild variant="outline" size="sm">
            <Link to="/policies">
              Browse Policy Library <ArrowRight className="size-3.5" />
            </Link>
          </Button>
        </div>

        {forgesLoading ? (
          <div className="py-12 text-center text-sm text-muted-foreground">
            Loading recent forges…
          </div>
        ) : !forges || forges.length === 0 ? (
          <EmptyState
            icon={Bot}
            title="No Forges Yet"
            description="Type a goal above and click 'Draft reward functions' to launch your first policy search."
          />
        ) : (
          <div className="divide-y divide-border/60 rounded-xl border border-border bg-card">
            {forges.map((f: any) => {
              const candidates = f.candidates || [];
              const bestScore = f.best_score ?? (
                candidates.length > 0
                  ? candidates
                      .filter((c: any) => c.score != null)
                      .sort((a: any, b: any) => (b.score ?? 0) - (a.score ?? 0))[0]?.score
                  : null
              );
              const candidateCount = f.candidate_count ?? candidates.length;
              const curGen = f.current_generation ?? 0;
              const totalGen = f.total_generations ?? 3;

              return (
                <Link
                  key={f.id}
                  to={`/forge/${f.id}`}
                  className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 p-4.5 transition hover:bg-accent/40"
                >
                  <div className="min-w-0 space-y-1">
                    <div className="flex items-center gap-2">
                      <span className="font-semibold text-sm truncate max-w-md">{f.goal}</span>
                      <StatusBadge status={toStudioStatus(f.status)} label={f.status} />
                    </div>
                    <div className="flex items-center gap-3 text-xs text-muted-foreground font-mono">
                      <span>{f.environment_id}</span>
                      <span>·</span>
                      <span>{f.preset}</span>
                      <span>·</span>
                      <span>
                        Gen {curGen} / {totalGen}
                      </span>
                      <span>·</span>
                      <span>{candidateCount} candidates</span>
                    </div>
                  </div>

                  <div className="flex items-center gap-6 shrink-0">
                    <div className="text-right">
                      <span className="block font-mono text-sm font-semibold">
                        {bestScore != null ? Number(bestScore).toFixed(2) : "—"}
                      </span>
                      <span className="block text-[0.65rem] text-muted-foreground uppercase">
                        Best Fitness
                      </span>
                    </div>
                    <ArrowRight className="size-4 text-muted-foreground" />
                  </div>
                </Link>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
