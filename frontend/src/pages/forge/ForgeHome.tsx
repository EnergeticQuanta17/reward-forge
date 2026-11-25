import { useState, useMemo, useRef } from "react";
import { formatFitness } from "./format";
import { IS_PUBLIC_MODE, REPO_URL } from "@/config/public-mode";
import { SCORE_ROLE_COPY, seedsLabel } from "@/lib/evidence";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { estimateForgeSeconds, formatEstimate } from "./forge-estimate";
import { useNavigate, Link, useSearchParams } from "react-router-dom";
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
import { useDocumentTitle } from "@/hooks/use-document-title";
import {
  useForgeCapabilities,
  useForges,
  useDraftForge,
  useDeleteForge,
  type ForgeSummary,
} from "./forge-data";
import { GpuEnvBadge } from "@/components/GpuEnvBadge";
import { GpuEnvPicker } from "@/components/GpuEnvPicker";
import { GPU_ALGORITHM, isGpuEnvId, useGpuEnv } from "@/lib/gpuEnvs";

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
    env: "HalfCheetah-v5",
    label: "Cheetah: backflips",
    goal: "Do as many full backflips as possible in one episode, landing each one instead of lying on its back.",
  },
  {
    env: "Hopper-v5",
    label: "Hopper: hop backwards",
    goal: "Hop backwards as far as possible while staying upright, without falling or sliding.",
  },
  {
    env: "HalfCheetah-v5",
    label: "Cheetah: wheelie",
    goal: "Lift the front leg as high as possible and keep it up while staying upright, without flipping over.",
  },
  {
    env: "LunarLander-v3",
    label: "Lander: hover in place",
    goal: "Hover at a fixed height above the pad for the whole episode without touching the ground or drifting sideways.",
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
    details: "2 gens · 3 cands · 3 seeds",
    description: "Fast smoke test and feasibility check",
  },
  {
    id: "standard",
    name: "Standard",
    details: "3 gens · 4 cands · 5 seeds",
    description: "Recommended: thorough exploration and reflection",
  },
  {
    id: "thorough",
    name: "Thorough",
    details: "4 gens · 6 cands · 5 seeds",
    description: "Publication-grade evaluation and multi-seed bounds",
  },
];

type StatusFilter = "all" | "active" | "completed" | "failed";
type EngineChoice = "agent" | "anthropic";

const GOAL_MIN = 10;
const GOAL_MAX = 600;

function getSavedEngine(): EngineChoice | null {
  try {
    const saved = localStorage.getItem("forge_engine_choice");
    if (saved === "agent" || saved === "anthropic") {
      return saved;
    }
  } catch {
    /* ignore storage errors */
  }
  return null;
}

export default function ForgeHome() {
  const navigate = useNavigate();
  useDocumentTitle("Reward Forge");
  const { data: capabilities, isLoading: capsLoading } = useForgeCapabilities();
  const { data: forges, isLoading: forgesLoading, error: forgesError, refetch: refetchForges } = useForges();
  const draftMutation = useDraftForge();
  const deleteMutation = useDeleteForge();

  // ?goal=&env=&preset= prefill (used by "Switch engine" on the agent waiting card).
  const [searchParams] = useSearchParams();
  const [goal, setGoal] = useState(() => searchParams.get("goal") ?? "");
  const [selectedEnv, setSelectedEnv] = useState(() => {
    const env = searchParams.get("env");
    return env && (ENVIRONMENTS.some((e) => e.id === env) || isGpuEnvId(env)) ? env : "Hopper-v5";
  });
  const [selectedPreset, setSelectedPreset] = useState(() => {
    const preset = searchParams.get("preset");
    return preset && PRESETS.some((p) => p.id === preset) ? preset : "quick";
  });
  // Explicit choice (remembered per browser); otherwise we default to the first engine that works.
  const [chosenEngine, setChosenEngine] = useState<EngineChoice | null>(getSavedEngine);
  const [autoStart, setAutoStart] = useState(true);
  const [setupDialogOpen, setSetupDialogOpen] = useState(false);
  const [copiedCmd, setCopiedCmd] = useState<string | null>(null);
  const [statusFilter, setStatusFilter] = useState<StatusFilter>("all");
  const isSubmittingRef = useRef(false);

  const agentConnected = capabilities?.engines?.agent?.connected ?? false;
  const agentClient = capabilities?.engines?.agent?.client || "unknown client";
  const anthropicReady = capabilities?.engines?.anthropic?.ready ?? false;
  // Always a real engine: a connected agent first, then a configured API key, else agent setup.
  const defaultEngine: EngineChoice = agentConnected ? "agent" : anthropicReady ? "anthropic" : "agent";
  const selectedEngine: EngineChoice = chosenEngine ?? defaultEngine;
  const mcpDir = capabilities?.mcp_server_dir ?? "/ABSOLUTE/PATH/TO/rl-studio/integrations/mcp";
  const mcpCommand = `claude mcp add rl-studio -- uv run --directory ${mcpDir} rl-studio-mcp`;
  const pluginDir = mcpDir.replace(/integrations\/mcp$/, "integrations/claude-code");
  const pluginCommand = `claude --plugin-dir ${pluginDir}`;
  const trimmedGoal = goal.trim();
  const goalTooShort = trimmedGoal.length > 0 && trimmedGoal.length < GOAL_MIN;
  const goalTooLong = trimmedGoal.length > GOAL_MAX;
  const goalValid = trimmedGoal.length >= GOAL_MIN && !goalTooLong;
  const [confirmAgentDraft, setConfirmAgentDraft] = useState(false);

  const handleSelectEngine = (eng: EngineChoice) => {
    setChosenEngine(eng);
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

  const gpuEnv = useGpuEnv(selectedEnv);
  const currentEnv = useMemo(() => {
    const builtin = ENVIRONMENTS.find((e) => e.id === selectedEnv);
    if (builtin) return builtin;
    if (gpuEnv) {
      const shape = (v?: number[]) => (v?.length ? `(${v.join(", ")})` : "");
      return {
        id: gpuEnv.id,
        name: gpuEnv.name,
        domain: "GPU · MJX",
        description: gpuEnv.description,
        obs: `${gpuEnv.observation_space?.shape?.[0] ?? gpuEnv.observation_space?.dict_shapes?.state?.[0] ?? "?"} obs`,
        action: `Box${shape(gpuEnv.action_space?.shape)}`,
        defaultAlgo: GPU_ALGORITHM,
      };
    }
    return ENVIRONMENTS[0];
  }, [selectedEnv, gpuEnv]);

  const handleSelectExample = (eg: (typeof EXAMPLE_GOALS)[0]) => {
    setGoal(eg.goal);
    setSelectedEnv(eg.env);
  };

  const handleDraft = async (opts?: { force?: boolean }) => {
    if (!goalValid || draftMutation.isPending || isSubmittingRef.current) return;
    if (gpuEnv && !gpuEnv.forge?.supported) {
      toast({ title: "Not available for Reward Forge", description: gpuEnv.forge?.reason ?? "This GPU environment has no forge support.", variant: "destructive" });
      return;
    }
    if (selectedEngine === "agent" && !agentConnected && !opts?.force) {
      // No agent connected yet: show setup instructions first instead of a draft that waits 30 min.
      setConfirmAgentDraft(true);
      setSetupDialogOpen(true);
      return;
    }
    if (selectedEngine === "anthropic" && !anthropicReady) {
      toast({
        title: "Anthropic API key missing",
        description: "Set ANTHROPIC_API_KEY in backend/.env, or pick another engine.",
        variant: "destructive",
      });
      return;
    }
    isSubmittingRef.current = true;
    setSetupDialogOpen(false);
    setConfirmAgentDraft(false);

    try {
      const record = await draftMutation.mutateAsync({
        goal: trimmedGoal,
        environment_id: selectedEnv,
        algorithm_id: currentEnv.defaultAlgo,
        preset: selectedPreset,
        engine: selectedEngine,
        auto_start: autoStart,
      });
      navigate(`/forge/${record.id}`);
    } catch (err: unknown) {
      const errorMsg = (err as Error)?.message || "Failed to draft reward functions.";
      toast({
        title: "Reward Drafting Failed",
        description: errorMsg,
        variant: "destructive",
      });
    } finally {
      isSubmittingRef.current = false;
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

  const filteredForges = useMemo(() => {
    if (!forges) return [];
    if (IS_PUBLIC_MODE) {
      // Curated: completed runs only, newest per goal.
      const seen = new Set<string>();
      return [...forges]
        .filter((f) => f.status === "completed")
        .sort((a, b) => (b.created_at ?? "").localeCompare(a.created_at ?? ""))
        .filter((f) => {
          const key = f.goal.trim().toLowerCase();
          if (seen.has(key)) return false;
          seen.add(key);
          return true;
        });
    }
    if (statusFilter === "all") return forges;
    if (statusFilter === "active") {
      return forges.filter((f) =>
        ["running", "validating", "paused", "draft", "drafting", "awaiting_approval"].includes(
          f.status
        )
      );
    }
    if (statusFilter === "completed") {
      return forges.filter((f) => f.status === "completed");
    }
    if (statusFilter === "failed") {
      return forges.filter((f) => ["failed", "cancelled"].includes(f.status));
    }
    return forges;
  }, [forges, statusFilter]);

  return (
    <div className="studio-page space-y-10">
      <PageHeader
        title="Reward Forge"
        description="Describe what the agent should do. Forge writes the rewards, trains them, and keeps the best one."
        actions={
          <Button asChild variant="outline" size="sm">
            <Link to="/showcase">
              <Eye className="size-4" /> Watch showcase
            </Link>
          </Button>
        }
      />


      {/* Hero Composer Section */}
      <section className="space-y-6 rounded-2xl border border-border bg-card p-6 shadow-sm sm:p-8">
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <label htmlFor="forge-goal" className="flex items-center gap-2 text-sm font-semibold">
              <Sparkles className="size-4 text-primary" /> What should the agent do?
            </label>
          </div>
          <Textarea
            id="forge-goal"
            value={goal}
            onChange={(e) => setGoal(e.target.value)}
            placeholder="e.g. Teach the hopper to hop backwards as far as possible while staying upright, without falling or sliding..."
            className="min-h-[110px] text-base leading-relaxed resize-y"
            disabled={draftMutation.isPending || IS_PUBLIC_MODE}
            aria-invalid={goalTooShort || goalTooLong}
            aria-describedby="forge-goal-hint"
          />
          <div id="forge-goal-hint" className="flex justify-between text-xs">
            <span className={goalTooShort || goalTooLong ? "text-destructive" : "text-muted-foreground"}>
              {goalTooShort
                ? `Describe the behaviour in at least ${GOAL_MIN} characters.`
                : goalTooLong
                ? `Keep the goal under ${GOAL_MAX} characters.`
                : "What should the agent do, and what should it avoid?"}
            </span>
            <span className={cn("font-mono", goalTooLong ? "text-destructive" : "text-muted-foreground")}>
              {trimmedGoal.length}/{GOAL_MAX}
            </span>
          </div>
        </div>

        {/* Example goal chips */}
        <div className="space-y-2">
          <span className="text-xs font-medium text-muted-foreground">
            Example goals
          </span>
          <div className="flex flex-wrap gap-2">
            {EXAMPLE_GOALS.map((eg, idx) => (
              <button
                key={idx}
                type="button"
                onClick={() => handleSelectExample(eg)}
                disabled={IS_PUBLIC_MODE}
                className="rounded-full border border-border/80 bg-accent/40 px-3 py-1 text-xs text-muted-foreground transition disabled:cursor-not-allowed disabled:opacity-60 hover:border-primary/40 hover:bg-accent hover:text-foreground"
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
                  aria-pressed={isSelected}
                  className={cn(
                    "group relative flex flex-col rounded-xl border p-4 text-left transition-all",
                    isSelected
                      ? "border-primary bg-primary/5 ring-1 ring-primary shadow-sm"
                      : "border-border/80 bg-card hover:border-border hover:bg-accent/40"
                  )}
                >
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-sm">{env.name}</span>
                  </div>
                  <span className="mt-0.5 text-[0.6875rem] font-medium text-muted-foreground">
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

        {/* GPU (MJX) environments: only those with forge support are selectable */}
        <details className="rounded-xl border border-border/70 bg-card/40 px-4 py-3" open={isGpuEnvId(selectedEnv) || undefined}>
          <summary className="flex cursor-pointer list-none items-center justify-between text-sm font-medium">
            <span className="flex items-center gap-2">GPU environments <GpuEnvBadge /></span>
            <span className="text-xs text-muted-foreground">PPO only · Reward Forge needs a registered state schema</span>
          </summary>
          <div className="pt-4">
            <GpuEnvPicker compact forgeMode selectedId={selectedEnv} onSelect={(env) => setSelectedEnv(env.id)} />
          </div>
        </details>

        {/* Advanced options: collapsed so the default flow is just goal -> go */}
        {!IS_PUBLIC_MODE && (
        <details className="group rounded-xl border border-border/70 bg-card/40 px-4 py-3 [&_summary::-webkit-details-marker]:hidden">
          <summary className="flex cursor-pointer list-none items-center justify-between text-sm font-medium">
            <span>Advanced options</span>
            <span className="text-xs text-muted-foreground">
              {selectedPreset} budget · {selectedEngine === "agent" ? "your agent" : "API key"} ·{" "}
              {autoStart ? "autopilot" : "manual review"}
            </span>
          </summary>
          <div className="space-y-6 pt-4">
            <label className="flex cursor-pointer items-start gap-3 text-sm">
              <input
                type="checkbox"
                checked={autoStart}
                onChange={(e) => setAutoStart(e.target.checked)}
                className="mt-1 size-4 accent-[hsl(var(--primary))]"
              />
              <span>
                <span className="font-medium">Autopilot</span>
                <span className="block text-xs text-muted-foreground">
                  Start training right after drafting. Turn off to review the contract first.
                </span>
              </span>
            </label>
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
                  aria-pressed={isSelected}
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
                      <Clock className="size-3" />{" "}
                      {capabilities?.presets?.[p.id] && capabilities.search_timesteps?.[selectedEnv]
                        ? formatEstimate(
                            estimateForgeSeconds(
                              capabilities.presets[p.id],
                              capabilities.search_timesteps[selectedEnv],
                              capabilities.workers || 1,
                              undefined,
                              capabilities.validation_timesteps?.[selectedEnv],
                            ),
                          )
                        : "—"}
                    </span>
                  </div>
                  <span className="mt-1 block font-mono text-[0.6875rem] text-muted-foreground">
                    {capabilities?.presets?.[p.id]
                      ? `${capabilities.presets[p.id].generations} gens · ${capabilities.presets[p.id].candidates} cands · ${capabilities.presets[p.id].validation_seeds} seeds`
                      : p.details}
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

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {/* 1. Your AI Agent (MCP) */}
            <div
              role="button"
              tabIndex={0}
              aria-pressed={selectedEngine === "agent"}
              onClick={() => handleSelectEngine("agent")}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  handleSelectEngine("agent");
                }
              }}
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
                  <span className="rounded bg-primary/10 px-1.5 py-0.5 text-[0.6875rem] font-semibold text-primary">
                    Recommended
                  </span>
                </div>
                <p className="mt-2 text-xs text-muted-foreground leading-normal">
                  Works with Claude Code and other MCP clients on your existing subscription. No API credits needed.
                </p>
              </div>

              <div className="mt-3 pt-3 border-t border-border/50 flex items-center justify-between text-xs">
                {agentConnected ? (
                  <span className="flex items-center gap-1.5 text-emerald-700 dark:text-emerald-400 font-mono text-[0.6875rem]">
                    <span className="size-2 rounded-full bg-emerald-500 animate-pulse" />
                    Connected · {agentClient}
                  </span>
                ) : (
                  <span className="flex items-center gap-1.5 text-muted-foreground font-mono text-[0.6875rem]">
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
              role="button"
              tabIndex={0}
              aria-pressed={selectedEngine === "anthropic"}
              onClick={() => handleSelectEngine("anthropic")}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  handleSelectEngine("anthropic");
                }
              }}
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
                  Direct backend calls to {capabilities?.anthropic_model ?? "Claude"}. Requires ANTHROPIC_API_KEY in backend/.env.
                </p>
              </div>

              <div className="mt-3 pt-3 border-t border-border/50 flex items-center justify-between text-xs">
                {anthropicReady ? (
                  <span className="flex items-center gap-1.5 text-emerald-700 dark:text-emerald-400 font-mono text-[0.6875rem]">
                    <span className="size-2 rounded-full bg-emerald-500" />
                    Ready
                  </span>
                ) : (
                  <span className="flex items-center gap-1.5 text-amber-700 dark:text-amber-400 font-mono text-[0.6875rem]">
                    <span className="size-2 rounded-full bg-amber-400" />
                    Key required
                  </span>
                )}
                <span className="text-[0.6875rem] text-muted-foreground font-mono">Direct API</span>
              </div>
            </div>
          </div>
        </div>

          </div>
        </details>
        )}

        {/* Action Button & Error */}
        <div className="flex flex-col sm:flex-row items-center justify-between gap-4 pt-4 border-t border-border/70">
          <div className="text-xs text-muted-foreground">
            {IS_PUBLIC_MODE ? (
              <>
                Run it locally to start your own forge.
                {REPO_URL && (
                  <>
                    {" "}
                    <a
                      href={REPO_URL}
                      target="_blank"
                      rel="noreferrer"
                      className="text-primary underline underline-offset-2 hover:text-primary/80"
                    >
                      Get the code
                    </a>
                  </>
                )}
              </>
            ) : autoStart
              ? "Forge designs rewards, trains, and keeps iterating on its own."
              : "You'll review the drafted contract before training begins."}
          </div>
          <Button
            size="lg"
            onClick={() => handleDraft()}
            disabled={IS_PUBLIC_MODE || !goalValid || draftMutation.isPending || isSubmittingRef.current}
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
                {autoStart ? "Start forging" : "Draft reward functions"}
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
            <h2 className="font-heading text-lg font-semibold tracking-tight">
              {IS_PUBLIC_MODE ? "Forge runs" : "Recent Forges"}
            </h2>
            <p className="text-xs text-muted-foreground">
              {IS_PUBLIC_MODE ? "Finished runs with their winning reward" : "Running and finished runs"}
            </p>
          </div>
          <div className={cn("flex items-center gap-2", IS_PUBLIC_MODE && "hidden")}>
            {/* Status filter tabs */}
            <div className="flex rounded-lg border border-border bg-muted/40 p-0.5 text-xs">
              {(["all", "active", "completed", "failed"] as StatusFilter[]).map((tab) => (
                <button
                  key={tab}
                  type="button"
                  onClick={() => setStatusFilter(tab)}
                  className={cn(
                    "min-h-6 rounded-md px-2.5 py-1 font-medium capitalize transition",
                    statusFilter === tab
                      ? "bg-background text-foreground shadow-xs"
                      : "text-muted-foreground hover:text-foreground"
                  )}
                >
                  {tab}
                </button>
              ))}
            </div>
          </div>
        </div>

        {forgesLoading ? (
          <div className="py-12 text-center text-sm text-muted-foreground">
            Loading recent forges…
          </div>
        ) : forgesError && !forges ? (
          <EmptyState
            icon={Bot}
            title="Backend unreachable"
            description={`${(forgesError as Error).message} Start the backend, then retry.`}
            action={
              <Button variant="outline" size="sm" onClick={() => refetchForges()}>
                Retry
              </Button>
            }
          />
        ) : filteredForges.length === 0 ? (
          <EmptyState
            icon={Bot}
            title={statusFilter === "all" ? "No Forges Yet" : `No ${statusFilter} forges`}
            description={
              statusFilter === "all"
                ? "Type a goal above and hit Start to launch your first policy search."
                : `No forge runs match the '${statusFilter}' filter.`
            }
          />
        ) : (
          <div className="divide-y divide-border/60 rounded-xl border border-border bg-card">
            {filteredForges.map((f: ForgeSummary) => {
              const hasValidated = f.validated_score != null;
              const shownScore = hasValidated ? f.validated_score : f.best_score;
              const scoreRole = hasValidated ? SCORE_ROLE_COPY.validated : SCORE_ROLE_COPY.search;
              const candidateCount = f.candidate_count ?? 0;
              const totalGen = f.total_generations || 1;
              const genText =
                f.status === "completed"
                  ? "Done"
                  : ["drafting", "awaiting_approval", "draft"].includes(f.status)
                  ? "Not started"
                  : `Gen ${Math.min((f.current_generation ?? 0) + 1, totalGen)} of ${totalGen}`;
              const formattedTime = f.created_at ? formatRelativeTime(f.created_at) : "";

              return (
                <div
                  key={f.id}
                  className="group flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 p-4 transition hover:bg-accent/40"
                >
                  <Link to={`/forge/${f.id}`} className="min-w-0 flex-1 space-y-1">
                    <div className="flex items-center gap-2">
                      <span className="font-semibold text-sm truncate max-w-md group-hover:text-primary transition-colors">
                        {f.goal}
                      </span>
                      <StatusBadge status={toStudioStatus(f.status)} label={f.status} />
                    </div>
                    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground font-mono">
                      <span>{f.environment_id}</span>
                      <span>·</span>
                      <span>{f.preset}</span>
                      <span>·</span>
                      <span>{genText}</span>
                      <span>·</span>
                      <span>
                        {candidateCount} {candidateCount === 1 ? "candidate" : "candidates"}
                      </span>
                      {formattedTime && (
                        <>
                          <span>·</span>
                          <span>{formattedTime}</span>
                        </>
                      )}
                    </div>
                  </Link>

                  <div className="flex items-center gap-4 shrink-0">
                    <Tooltip>
                      <TooltipTrigger asChild>
                        <div className="cursor-help text-right">
                          <span className="block font-mono text-sm font-semibold">
                            {shownScore != null ? formatFitness(Number(shownScore)) : "—"}
                          </span>
                          <span className="block text-[0.6875rem] text-muted-foreground">
                            {hasValidated && f.validation_seeds ? `${scoreRole.label} · ${seedsLabel(f.validation_seeds)}` : scoreRole.label}
                          </span>
                        </div>
                      </TooltipTrigger>
                      <TooltipContent className="max-w-64">
                        {scoreRole.tooltip}
                        {hasValidated && f.baseline_score != null ? ` Default reward scored ${formatFitness(Number(f.baseline_score))}.` : ""}
                      </TooltipContent>
                    </Tooltip>

                    {!IS_PUBLIC_MODE && (
                      <button
                        type="button"
                        title="Delete forge run"
                        aria-label={`Delete forge run: ${f.goal}`}
                        onClick={(e) => handleDeleteForge(e, f.id)}
                        className="grid size-8 place-items-center rounded-lg text-muted-foreground transition hover:bg-destructive/10 hover:text-destructive"
                      >
                        <Trash2 className="size-4" />
                      </button>
                    )}

                    <Link to={`/forge/${f.id}`} aria-label={`Open forge: ${f.goal}`}>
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
              <span className="text-xs font-semibold text-muted-foreground">
                Option 1: Add MCP Server in Claude Code (Recommended)
              </span>
              <div className="relative rounded-lg border border-border bg-black/50 p-3 font-mono text-xs pr-10">
                <code className="break-all">{mcpCommand}</code>
                <Button
                  size="sm"
                  variant="ghost"
                  aria-label="Copy MCP command"
                  className="absolute right-2 top-2 size-7 p-0"
                  onClick={() =>
                    copyToClipboard(mcpCommand, "mcp-cmd")
                  }
                >
                  {copiedCmd === "mcp-cmd" ? <Check className="size-3.5 text-emerald-400" /> : <Copy className="size-3.5" />}
                </Button>
              </div>
            </div>

            <div className="space-y-2">
              <span className="text-xs font-semibold text-muted-foreground">
                Option 2: Load the Claude Code plugin from this repo
              </span>
              <div className="relative rounded-lg border border-border bg-black/50 p-3 font-mono text-xs pr-10">
                <code className="break-all">{pluginCommand}</code>
                <Button
                  size="sm"
                  variant="ghost"
                  aria-label="Copy plugin command"
                  className="absolute right-2 top-2 size-7 p-0"
                  onClick={() => copyToClipboard(pluginCommand, "plugin-cmd")}
                >
                  {copiedCmd === "plugin-cmd" ? <Check className="size-3.5 text-emerald-400" /> : <Copy className="size-3.5" />}
                </Button>
              </div>
            </div>

            <div className="rounded-lg bg-accent/40 p-3 text-xs text-muted-foreground leading-relaxed">
              Once added, Claude Code will automatically detect Forge tasks and design rewards live. No Anthropic API credits are required.
            </div>

            {confirmAgentDraft && (
              <div className="flex flex-col sm:flex-row gap-2 justify-end border-t border-border pt-3">
                {anthropicReady && (
                  <Button variant="outline" size="sm" onClick={() => { setConfirmAgentDraft(false); handleSelectEngine("anthropic"); setSetupDialogOpen(false); }}>
                    Use Anthropic API instead
                  </Button>
                )}
                <Button size="sm" onClick={() => handleDraft({ force: true })} disabled={draftMutation.isPending}>
                  Draft anyway and wait for my agent
                </Button>
              </div>
            )}
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}
