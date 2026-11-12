import { useState, useEffect } from "react";
import { Link, useNavigate } from "react-router-dom";
import { Bot, Clock, Copy, Check, Sparkles, AlertCircle, ArrowLeft } from "lucide-react";
import { Button } from "@/components/ui/button";
import { toast } from "@/hooks/use-toast";
import {
  type ForgeRecord,
  useForgeCapabilities,
  useAgentTasks,
  useCancelForge,
} from "./forge-data";

export function WaitingForAgentCard({
  forge,
  context = "contract",
}: {
  forge: ForgeRecord;
  context?: "contract" | "run";
}) {
  const navigate = useNavigate();
  const { data: capabilities } = useForgeCapabilities();
  const { data: tasks } = useAgentTasks(forge.id);
  const cancelMutation = useCancelForge(forge.id);

  const [copiedPrompt, setCopiedPrompt] = useState(false);
  const [copiedCmd, setCopiedCmd] = useState(false);
  const [elapsedSecs, setElapsedSecs] = useState(0);

  const agentConnected = capabilities?.engines?.agent?.connected ?? false;
  const agentClient = capabilities?.engines?.agent?.client || "claude-code";

  // Active task for this forge
  const activeTask =
    tasks?.find((t) => t.status === "claimed") ||
    tasks?.find((t) => t.status === "pending") ||
    tasks?.[0];

  const isClaimed = activeTask?.status === "claimed";
  const claimedBy = activeTask?.claimed_by || agentClient;

  // Live elapsed time timer
  useEffect(() => {
    const startTs = new Date(forge.created_at || Date.now()).getTime();
    const updateElapsed = () => {
      const now = Date.now();
      setElapsedSecs(Math.max(0, Math.floor((now - startTs) / 1000)));
    };
    updateElapsed();
    const interval = setInterval(updateElapsed, 1000);
    return () => clearInterval(interval);
  }, [forge.created_at]);

  const formatElapsed = (seconds: number) => {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins}:${secs.toString().padStart(2, "0")}`;
  };

  const agentPrompt = `Work on RL Studio forge ${forge.id}`;
  const mcpCommand = `claude mcp add rl-studio -- uv run --directory integrations/mcp rl-studio-mcp`;

  const copyPrompt = () => {
    navigator.clipboard.writeText(agentPrompt);
    setCopiedPrompt(true);
    toast({ title: "Copied agent instruction to clipboard" });
    setTimeout(() => setCopiedPrompt(false), 2000);
  };

  const copyMcpCommand = () => {
    navigator.clipboard.writeText(mcpCommand);
    setCopiedCmd(true);
    toast({ title: "Copied MCP setup command to clipboard" });
    setTimeout(() => setCopiedCmd(false), 2000);
  };

  const handleSwitchEngine = () => {
    if (confirm("Cancel this draft and return to Forge Home to select another engine?")) {
      cancelMutation.mutate(undefined, {
        onSuccess: () => navigate("/forge"),
      });
    }
  };

  const taskTitle =
    activeTask?.kind === "reflection"
      ? "evaluate generation reflection…"
      : activeTask?.kind === "judge"
      ? "evaluate visual alignment keyframes…"
      : activeTask?.kind === "repair"
      ? "repair candidate reward formula…"
      : "design reward functions…";

  return (
    <div className="rounded-2xl border border-primary/30 bg-primary/5 p-6 shadow-sm">
      <div className="flex flex-col md:flex-row md:items-start justify-between gap-5">
        <div className="space-y-3">
          <div className="flex items-center gap-2.5">
            <div className="relative flex size-8 items-center justify-center rounded-lg bg-primary/20 text-primary">
              <Bot className="size-5" />
              <span className="absolute -right-0.5 -top-0.5 size-2.5 rounded-full bg-emerald-400 ring-2 ring-background animate-ping" />
            </div>
            <div>
              <h3 className="font-heading text-base font-bold text-foreground">
                {isClaimed
                  ? `${claimedBy} is working on it…`
                  : `Waiting for your agent to ${taskTitle}`}
              </h3>
              <p className="text-xs text-muted-foreground">
                Reward Forge delegates reward reasoning to your external AI agent via MCP.
              </p>
            </div>
          </div>

          {/* Connected Agent info & Prompt */}
          {agentConnected ? (
            <div className="space-y-2 rounded-xl border border-border/80 bg-background/60 p-3.5">
              <div className="flex items-center gap-2 text-xs text-muted-foreground">
                <span className="size-2 rounded-full bg-emerald-400 animate-pulse" />
                <span>
                  Agent connected: <strong className="text-foreground font-mono">{agentClient}</strong>
                </span>
              </div>
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 rounded-lg bg-muted/40 px-3 py-2 text-xs">
                <span className="text-muted-foreground">
                  In Claude Code, tell your agent:{" "}
                  <code className="rounded bg-black/40 px-1.5 py-0.5 font-mono text-foreground font-semibold">
                    {agentPrompt}
                  </code>
                </span>
                <Button
                  size="sm"
                  variant="outline"
                  className="h-7 gap-1 text-xs shrink-0"
                  onClick={copyPrompt}
                >
                  {copiedPrompt ? <Check className="size-3 text-emerald-400" /> : <Copy className="size-3" />}
                  {copiedPrompt ? "Copied" : "Copy prompt"}
                </Button>
              </div>
            </div>
          ) : (
            <div className="space-y-3 rounded-xl border border-amber-500/30 bg-amber-500/10 p-3.5 text-xs text-amber-200">
              <div className="flex items-center gap-2 font-semibold text-amber-300">
                <AlertCircle className="size-4" />
                No agent connected yet
              </div>
              <p className="text-amber-200/90 leading-relaxed">
                Connect Claude Code to this RL Studio instance to let it design rewards on your existing plan:
              </p>
              <div className="relative rounded-lg border border-amber-500/30 bg-black/60 p-2.5 font-mono text-[0.7rem] text-amber-100 pr-10 break-all">
                <code>{mcpCommand}</code>
                <Button
                  size="sm"
                  variant="ghost"
                  className="absolute right-1.5 top-1.5 size-6 p-0 text-amber-200 hover:text-white"
                  onClick={copyMcpCommand}
                >
                  {copiedCmd ? <Check className="size-3 text-emerald-400" /> : <Copy className="size-3" />}
                </Button>
              </div>
            </div>
          )}
        </div>

        {/* Right side: Elapsed time & Switch engine */}
        <div className="flex flex-row md:flex-col items-center md:items-end justify-between gap-3 shrink-0 pt-2 md:pt-0 border-t md:border-t-0 border-border/60">
          <div className="flex items-center gap-1.5 font-mono text-xs text-muted-foreground">
            <Clock className="size-3.5 text-primary" />
            <span>Elapsed: {formatElapsed(elapsedSecs)}</span>
          </div>

          <Button
            variant="ghost"
            size="sm"
            onClick={handleSwitchEngine}
            className="text-xs text-muted-foreground hover:text-foreground"
          >
            <ArrowLeft className="size-3 mr-1" /> Switch engine
          </Button>
        </div>
      </div>
    </div>
  );
}
