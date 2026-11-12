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
  Trash2,
  AlertTriangle,
  Copy,
  Check,
} from "lucide-react";
import { PageHeader, EmptyState, StatusBadge, type StudioStatus } from "@/components/studio";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
} from "@/components/ui/dialog";
import { cn } from "@/lib/utils";
import { toast } from "@/hooks/use-toast";
import {
  useForgeCapabilities,
  useForges,
  useDraftForge,
  useDeleteForge,
  type ForgeRecord,
  type RewardCandidate,
} from "./forge-data";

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

function formatRelativeTime(dateString: string): string {
  try {
    const date = new Date(dateString);
    const now = new Date();
    const diffMs = now.getTime() - date.getTime();
    const diffMins = Math.floor(diffMs / (1000 * 60));
    const diffHours = Math.floor(diffMins / 60);
    const diffDays = Math.floor(diffHours / 24);

    if (diffMins < 1) return "just now";
    if (diffMins < 60) return `${diffMins}m ago`;
    if (diffHours < 24) return `${diffHours}h ago`;
    return `${diffDays}d ago`;
  } catch {
    return dateString;
  }
}

const EXAMPLE_GOALS = [
  {
    env: "CartPole-v1",
    label: "CartPole: Centered Balance",
    goal: "Keep the pole balanced while staying near the center of the track.",
  },
  {
    env: "LunarLander-v3",
    label: "LunarLander: Soft Landing",
    goal: "Land softly between the flags using as little fuel as possible.",
  },
  {
    env: "HalfCheetah-v5",
    label: "HalfCheetah: Run Backwards",
    goal: "Run backwards as fast as possible.",
  },
  {
    env: "Hopper-v5",
    label: "Hopper: Smooth Forward",
    goal: "Hop forward smoothly while keeping the torso upright.",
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
    estimate: "≈ 2–3 min",
    details: "2 gens · 3 cands · 3 seeds",
    description: "Fast smoke test and feasibility check",
  },
  {
    id: "standard",
    name: "Standard",
    estimate: "≈ 8–12 min",
    details: "3 gens · 4 cands · 5 seeds",
    description: "Recommended: thorough exploration and reflection",
  },
  {
    id: "thorough",
    name: "Thorough",
    estimate: "≈ 20–30 min",
    details: "4 gens · 6 cands · 5 seeds",
    description: "Publication-grade evaluation and multi-seed bounds",
  },
];

type StatusFilter = "all" | "active" | "completed" | "failed";
type EngineChoice = "agent" | "anthropic" | "fake";

function getInitialEngine(): EngineChoice {
  try {
    const saved = localStorage.getItem("forge_engine_choice");
    if (saved === "agent" || saved === "anthropic" || saved === "fake") {
      return saved;
    }
  } catch {
    /* ignore storage errors */
  }
  return "agent";
}

export default function ForgeHome() {
  const navigate = useNavigate();
  const { data: capabilities, isLoading: capsLoading } = useForgeCapabilities();
  const { data: forges, isLoading: forgesLoading } = useForges();
  const draftMutation = useDraftForge();
  const deleteMutation = useDeleteForge();

  const [goal, setGoal] = useState("");
  const [selectedEnv, setSelectedEnv] = useState("CartPole-v1");
  const [selectedPreset, setSelectedPreset] = useState("quick");
  const [selectedEngine, setSelectedEngine] = useState<EngineChoice>(getInitialEngine);
  const [setupDialogOpen, setSetupDialogOpen] = useState(false);
  const [copiedCmd, setCopiedCmd] = useState<string | null>(null);
  const [statusFilter, setStatusFilter] = useState<StatusFilter>("all");

  const agentConnected = capabilities?.engines?.agent?.connected ?? false;
  const agentClient = capabilities?.engines?.agent?.client || "mcp-client";
  const anthropicReady = capabilities?.engines?.anthropic?.ready ?? false;

  const handleSelectEngine = (eng: EngineChoice) => {
    setSelectedEngine(eng);
    try {
      localStorage.setItem("forge_engine_choice", eng);
    } catch {
      /* ignore storage errors */
    }
  };

  const copyToClipboard = (text: string, id: string) => {
    navigator.clipboard.writeText(text);
    setCopiedCmd(id);
    toast({ title: "Copied to clipboard" });
    setTimeout(() => setCopiedCmd(null), 2000);
  };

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
        engine: selectedEngine,
      });
      navigate(`/forge/${record.id}`);
    } catch (err: unknown) {
      const errorMsg = (err as Error)?.message || "Failed to draft reward functions.";
      toast({
        title: "Reward Drafting Failed",
        description: errorMsg,
        variant: "destructive",
      });
    }
  };

  const handleDeleteForge = (e: React.MouseEvent, forgeId: string) => {
    e.preventDefault();
    e.stopPropagation();
    if (window.confirm("Are you sure you want to delete this forge run?")) {
      deleteMutation.mutate(forgeId, {
        onSuccess: () => {
          toast({
            title: "Forge deleted",
            description: "The forge run and its candidates have been removed.",
          });
        },
        onError: (err) => {
          toast({
            title: "Delete failed",
            description: (err as Error).message,
            variant: "destructive",
          });
        },
      });
    }
  };

  const isFakeProvider = capabilities?.provider === "fake";
  const providerReady = capabilities?.provider_ready ?? true;

  const filteredForges = useMemo(() => {
    if (!forges) return [];
    if (statusFilter === "all") return forges;
    if (statusFilter === "active") {
      return forges.filter((f) =>
        ["running", "training", "validating", "queued", "paused", "draft", "drafting", "awaiting_approval"].includes(
          f.status
        )
      );
    }
    if (statusFilter === "completed") {
      return forges.filter((f) => f.status === "completed");
    }
    if (statusFilter === "failed") {
      return forges.filter((f) => ["failed", "cancelled", "rejected"].includes(f.status));
    }
    return forges;
  }, [forges, statusFilter]);

  return (
    <div className="studio-page space-y-10">
      <PageHeader
        eyebrow="Autonomous Reward Design & Policy Synthesis"
        title="Reward Forge"
        description="Describe an agent behavior in natural language. Forge designs candidate reward formulas in a sandboxed DSL, trains policies in parallel, detects reward hacking, and validates improvements."
        actions={
          <Button asChild variant="outline" size="sm">
            <Link to="/showcase">
              <Eye className="size-4" /> Watch showcase
            </Link>
          </Button>
        }
      />

      {/* Amber alert when fake provider is active (I3) */}
      {!capsLoading && isFakeProvider && (
        <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-4 text-amber-200">
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 size-5 shrink-0 text-amber-400" />
            <div className="space-y-1">
              <h4 className="font-semibold text-amber-300">Offline Demo Mode Active</h4>
              <p className="text-xs text-amber-200/90 leading-relaxed">
                Reward functions come from offline fixtures, not an active LLM. To use live Claude Opus 5.5,
                set <code className="rounded bg-black/40 px-1 py-0.5 font-mono text-[0.7rem]">ANTHROPIC_API_KEY</code> and{" "}
                <code className="rounded bg-black/40 px-1 py-0.5 font-mono text-[0.7rem]">FORGE_LLM_PROVIDER=anthropic</code> in{" "}
                <code className="rounded bg-black/40 px-1 py-0.5 font-mono text-[0.7rem]">backend/.env</code>.
              </p>
            </div>
          </div>
        </div>
      )}

      {/* Provider API key alert if anthropic provider requested but not ready */}
      {!capsLoading && !isFakeProvider && !providerReady && (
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

        {/* Environment Grid */}
        <div className="space-y-3 pt-2">
          <div className="flex items-center justify-between">
            <span className="text-sm font-semibold flex items-center gap-2">
              <Gamepad2 className="size-4 text-primary" /> Target Environment
            </span>
            <span className="font-mono text-xs text-muted-foreground">
              {currentEnv.obs} · {currentEnv.action} · {currentEnv.defaultAlgo}
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            {ENVIRONMENTS.map((env) => {
              const isSelected = selectedEnv === env.id;
              return (
                <button
                  key={env.id}
                  type="button"
                  onClick={() => setSelectedEnv(env.id)}
                  className={cn(
                    "group relative flex flex-col rounded-xl border p-4 text-left transition-all",
                    isSelected
                      ? "border-primary bg-primary/5 ring-1 ring-primary shadow-sm"
                      : "border-border/80 bg-card hover:border-border hover:bg-accent/40"
                  )}
                >
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-sm">{env.name}</span>
                    <span className="font-mono text-[0.68rem] text-muted-foreground">
                      {env.defaultAlgo}
                    </span>
                  </div>
                  <span className="mt-0.5 text-[0.7rem] font-medium text-muted-foreground">
                    {env.domain}
                  </span>
                  <p className="mt-2 line-clamp-2 text-xs text-muted-foreground leading-normal">
                    {env.description}
                  </p>
                </button>
              );
            })}
          </div>
        </div>

        {/* Preset Cards (B5) */}
        <div className="space-y-3 pt-2">
          <div className="flex items-center justify-between">
            <span className="text-sm font-semibold flex items-center gap-2">
              <Layers className="size-4 text-primary" /> Evolution Budget
            </span>
            <span className="text-xs text-muted-foreground">
              Estimated duration based on environment step budget
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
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

        {/* Engine Picker Section (5.1) */}
        <div className="space-y-3 pt-2">
          <div className="flex items-center justify-between">
            <span className="text-sm font-semibold flex items-center gap-2">
              <Cpu className="size-4 text-primary" /> Reward Designer Engine
            </span>
            <span className="text-xs text-muted-foreground">
              Choose who generates and refines candidate reward formulas
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            {/* 1. Your AI Agent (MCP) */}
            <div
              onClick={() => handleSelectEngine("agent")}
              className={cn(
                "cursor-pointer rounded-xl border p-4 text-left transition-all flex flex-col justify-between",
                selectedEngine === "agent"
                  ? "border-primary bg-primary/5 ring-1 ring-primary shadow-sm"
                  : "border-border/80 bg-card hover:border-border hover:bg-accent/40"
              )}
            >
              <div>
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <Bot className="size-4 text-primary" />
                    <span className="text-sm font-semibold">Your AI Agent (MCP)</span>
                  </div>
                  <span className="rounded bg-primary/10 px-1.5 py-0.5 text-[0.65rem] font-semibold text-primary">
                    Recommended
                  </span>
                </div>
                <p className="mt-2 text-xs text-muted-foreground leading-normal">
                  Works with Claude Code and other MCP clients on your existing subscription. No API credits needed.
                </p>
              </div>

              <div className="mt-3 pt-3 border-t border-border/50 flex items-center justify-between text-xs">
                {agentConnected ? (
                  <span className="flex items-center gap-1.5 text-emerald-400 font-mono text-[0.7rem]">
                    <span className="size-2 rounded-full bg-emerald-400 animate-pulse" />
                    Connected · {agentClient}
                  </span>
                ) : (
                  <span className="flex items-center gap-1.5 text-muted-foreground font-mono text-[0.7rem]">
                    <span className="size-2 rounded-full bg-muted-foreground/50" />
                    Not connected
                  </span>
                )}
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    setSetupDialogOpen(true);
                  }}
                  className="text-xs text-primary underline underline-offset-2 hover:text-primary/80"
                >
                  Set up
                </button>
              </div>
            </div>

            {/* 2. Anthropic API Key */}
            <div
              onClick={() => handleSelectEngine("anthropic")}
              className={cn(
                "cursor-pointer rounded-xl border p-4 text-left transition-all flex flex-col justify-between",
                selectedEngine === "anthropic"
                  ? "border-primary bg-primary/5 ring-1 ring-primary shadow-sm"
                  : "border-border/80 bg-card hover:border-border hover:bg-accent/40"
              )}
            >
              <div>
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <KeyRound className="size-4 text-primary" />
                    <span className="text-sm font-semibold">Anthropic API Key</span>
                  </div>
                </div>
                <p className="mt-2 text-xs text-muted-foreground leading-normal">
                  Direct backend calls to Claude 3.5 / 3.7. Requires ANTHROPIC_API_KEY in backend/.env.
                </p>
              </div>

              <div className="mt-3 pt-3 border-t border-border/50 flex items-center justify-between text-xs">
                {anthropicReady ? (
                  <span className="flex items-center gap-1.5 text-emerald-400 font-mono text-[0.7rem]">
                    <span className="size-2 rounded-full bg-emerald-400" />
                    Ready
                  </span>
                ) : (
                  <span className="flex items-center gap-1.5 text-amber-400 font-mono text-[0.7rem]">
                    <span className="size-2 rounded-full bg-amber-400" />
                    Key required
                  </span>
                )}
                <span className="text-[0.7rem] text-muted-foreground font-mono">Direct API</span>
              </div>
            </div>

            {/* 3. Offline Demo */}
            <div
              onClick={() => handleSelectEngine("fake")}
              className={cn(
                "cursor-pointer rounded-xl border p-4 text-left transition-all flex flex-col justify-between",
                selectedEngine === "fake"
                  ? "border-primary bg-primary/5 ring-1 ring-primary shadow-sm"
                  : "border-border/80 bg-card hover:border-border hover:bg-accent/40"
              )}
            >
              <div>
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <Cpu className="size-4 text-primary" />
                    <span className="text-sm font-semibold">Offline Demo</span>
                  </div>
                </div>
                <p className="mt-2 text-xs text-muted-foreground leading-normal">
                  Pre-computed domain fixture responses. Test pipelines without spending any tokens.
                </p>
              </div>

              <div className="mt-3 pt-3 border-t border-border/50 flex items-center justify-between text-xs">
                <span className="flex items-center gap-1.5 text-emerald-400 font-mono text-[0.7rem]">
                  <span className="size-2 rounded-full bg-emerald-400" />
                  Ready
                </span>
                <span className="text-[0.7rem] text-muted-foreground font-mono">No AI</span>
              </div>
            </div>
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

      {/* Recent Forges List (U8) */}
      <section className="space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="font-heading text-lg font-semibold tracking-tight">Recent Forges</h2>
            <p className="text-xs text-muted-foreground">Active, validating, and completed reward evolution runs</p>
          </div>
          <div className="flex items-center gap-2">
            {/* Status filter tabs */}
            <div className="flex rounded-lg border border-border bg-muted/40 p-0.5 text-xs">
              {(["all", "active", "completed", "failed"] as StatusFilter[]).map((tab) => (
                <button
                  key={tab}
                  type="button"
                  onClick={() => setStatusFilter(tab)}
                  className={cn(
                    "rounded-md px-2.5 py-1 font-medium capitalize transition",
                    statusFilter === tab
                      ? "bg-background text-foreground shadow-xs"
                      : "text-muted-foreground hover:text-foreground"
                  )}
                >
                  {tab}
                </button>
              ))}
            </div>
            <Button asChild variant="outline" size="sm">
              <Link to="/policies">
                Policy Library <ArrowRight className="size-3.5" />
              </Link>
            </Button>
          </div>
        </div>

        {forgesLoading ? (
          <div className="py-12 text-center text-sm text-muted-foreground">
            Loading recent forges…
          </div>
        ) : filteredForges.length === 0 ? (
          <EmptyState
            icon={Bot}
            title={statusFilter === "all" ? "No Forges Yet" : `No ${statusFilter} forges`}
            description={
              statusFilter === "all"
                ? "Type a goal above and click 'Draft reward functions' to launch your first policy search."
                : `No forge runs match the '${statusFilter}' filter.`
            }
          />
        ) : (
          <div className="divide-y divide-border/60 rounded-xl border border-border bg-card">
            {filteredForges.map((f: ForgeRecord) => {
              const candidates = f.candidates || [];
              const bestScore = candidates.length > 0
                ? candidates
                    .filter((c: RewardCandidate) => c.score != null)
                    .sort((a: RewardCandidate, b: RewardCandidate) => (b.score ?? 0) - (a.score ?? 0))[0]?.score
                : null;

              const candidateCount = candidates.length;
              const curGen = f.current_generation ?? 0;
              const totalGen = f.total_generations || (f.preset === "thorough" ? 4 : f.preset === "standard" ? 3 : 2);
              const formattedTime = f.created_at ? formatRelativeTime(f.created_at) : "";

              return (
                <div
                  key={f.id}
                  className="group flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 p-4.5 transition hover:bg-accent/40"
                >
                  <Link to={`/forge/${f.id}`} className="min-w-0 flex-1 space-y-1">
                    <div className="flex items-center gap-2">
                      <span className="font-semibold text-sm truncate max-w-md group-hover:text-primary transition-colors">
                        {f.goal}
                      </span>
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
                      <span>{candidateCount} cands</span>
                      {formattedTime && (
                        <>
                          <span>·</span>
                          <span>{formattedTime}</span>
                        </>
                      )}
                    </div>
                  </Link>

                  <div className="flex items-center gap-4 shrink-0">
                    <div className="text-right">
                      <span className="block font-mono text-sm font-semibold">
                        {bestScore != null ? Number(bestScore).toFixed(2) : "—"}
                      </span>
                      <span className="block text-[0.65rem] text-muted-foreground uppercase">
                        Best Fitness
                      </span>
                    </div>

                    {/* Delete action button */}
                    <button
                      type="button"
                      title="Delete forge run"
                      onClick={(e) => handleDeleteForge(e, f.id)}
                      className="rounded-lg p-2 text-muted-foreground/60 transition hover:bg-destructive/10 hover:text-destructive"
                    >
                      <Trash2 className="size-4" />
                    </button>

                    <Link to={`/forge/${f.id}`}>
                      <ArrowRight className="size-4 text-muted-foreground group-hover:text-foreground transition-colors" />
                    </Link>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* Set Up Agent Dialog */}
      <Dialog open={setupDialogOpen} onOpenChange={setSetupDialogOpen}>
        <DialogContent className="max-w-xl">
          <DialogHeader>
            <DialogTitle className="flex items-center gap-2 text-lg">
              <Bot className="size-5 text-primary" /> Connect Your AI Agent via MCP
            </DialogTitle>
            <DialogDescription className="text-xs text-muted-foreground">
              Connect Claude Code or any standard MCP client on your personal subscription to act as Forge's autonomous reward designer.
            </DialogDescription>
          </DialogHeader>

          <div className="space-y-4 pt-2 text-sm">
            <div className="space-y-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                Option 1: Add MCP Server in Claude Code (Recommended)
              </span>
              <div className="relative rounded-lg border border-border bg-black/50 p-3 font-mono text-xs pr-10">
                <code className="break-all">claude mcp add rl-studio -- uv run --directory integrations/mcp rl-studio-mcp</code>
                <Button
                  size="sm"
                  variant="ghost"
                  className="absolute right-2 top-2 size-7 p-0"
                  onClick={() =>
                    copyToClipboard(
                      "claude mcp add rl-studio -- uv run --directory integrations/mcp rl-studio-mcp",
                      "mcp-cmd"
                    )
                  }
                >
                  {copiedCmd === "mcp-cmd" ? <Check className="size-3.5 text-emerald-400" /> : <Copy className="size-3.5" />}
                </Button>
              </div>
            </div>

            <div className="space-y-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                Option 2: Install as Claude Code Plugin
              </span>
              <div className="relative rounded-lg border border-border bg-black/50 p-3 font-mono text-xs pr-10">
                <code className="break-all">claude plugin add ./integrations/claude-code</code>
                <Button
                  size="sm"
                  variant="ghost"
                  className="absolute right-2 top-2 size-7 p-0"
                  onClick={() => copyToClipboard("claude plugin add ./integrations/claude-code", "plugin-cmd")}
                >
                  {copiedCmd === "plugin-cmd" ? <Check className="size-3.5 text-emerald-400" /> : <Copy className="size-3.5" />}
                </Button>
              </div>
            </div>

            <div className="rounded-lg bg-accent/40 p-3 text-xs text-muted-foreground leading-relaxed">
              Once added, Claude Code will automatically detect Forge tasks and design rewards live. No Anthropic API credits are required.
            </div>
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}
