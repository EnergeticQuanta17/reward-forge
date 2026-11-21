import { useState, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import { Clock, Copy, Check, AlertCircle, ArrowLeft } from "lucide-react";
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
}: {
  forge: ForgeRecord;
  /** Where the banner is shown; layout is the same in both places. */
  context?: "contract" | "run";
}) {
  const navigate = useNavigate();
  const { data: capabilities } = useForgeCapabilities();
  const { data: tasks } = useAgentTasks(forge.id);
  const mcpDir = capabilities?.mcp_server_dir ?? "/ABSOLUTE/PATH/TO/rl-studio/integrations/mcp";
  const cancelMutation = useCancelForge(forge.id);

  const [copiedPrompt, setCopiedPrompt] = useState(false);
  const [copiedCmd, setCopiedCmd] = useState(false);
  const [elapsedSecs, setElapsedSecs] = useState(0);

  const agentConnected = capabilities?.engines?.agent?.connected ?? false;
  const agentClient = capabilities?.engines?.agent?.client || "your agent";

  // Active task for this forge
  const activeTask =
    tasks?.find((t) => t.status === "claimed") ||
    tasks?.find((t) => t.status === "pending") ||
    tasks?.[0];

  const isClaimed = activeTask?.status === "claimed";
  const claimedBy = activeTask?.claimed_by || agentClient;

  // Elapsed time for the open task (falls back to the forge's creation time).
  const openTask = activeTask && (activeTask.status === "pending" || activeTask.status === "claimed") ? activeTask : undefined;
  const startedAt = openTask?.created_at || forge.created_at;
  useEffect(() => {
    const startTs = new Date(startedAt || Date.now()).getTime();
    const updateElapsed = () => {
      const now = Date.now();
      setElapsedSecs(Math.max(0, Math.floor((now - startTs) / 1000)));
    };
    updateElapsed();
    const interval = setInterval(updateElapsed, 1000);
    return () => clearInterval(interval);
  }, [startedAt]);

  const formatElapsed = (seconds: number) => {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins}:${secs.toString().padStart(2, "0")}`;
  };

  const agentPrompt = `Work on RL Studio forge ${forge.id}`;
  const mcpCommand = `claude mcp add rl-studio -- uv run --directory ${mcpDir} rl-studio-mcp`;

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
    if (confirm("Cancel this draft and pick another engine? Your goal and environment are kept.")) {
      cancelMutation.mutate(undefined, {
        onSuccess: () => {
          const params = new URLSearchParams({ goal: forge.goal, env: forge.environment_id, preset: forge.preset });
          navigate(`/forge?${params.toString()}`);
        },
      });
    }
  };

  const taskTitle =
    activeTask?.kind === "reflection"
      ? "write the generation reflection"
      : activeTask?.kind === "judge"
      ? "judge visual alignment from keyframes"
      : activeTask?.kind === "repair"
      ? "repair a candidate reward formula"
      : "design reward functions";

  return (
    <div
      className="rounded-lg border border-primary/30 bg-primary/5 px-3 py-2 text-xs"
      role="status"
      aria-live="polite"
    >
      {/* Line 1: status + timing/actions */}
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <span
          className={`size-2 shrink-0 rounded-full ${agentConnected ? "bg-emerald-500 animate-pulse" : "bg-amber-500"}`}
          aria-hidden
        />
        <span className="min-w-0 flex-1 font-medium text-foreground">
          {isClaimed ? (
            <>
              <span className="font-mono">{claimedBy}</span> is working on it ({taskTitle})
            </>
          ) : (
            <>Waiting for your agent to {taskTitle}</>
          )}
          <span className="ml-2 font-normal text-muted-foreground">
            {agentConnected ? (
              <>
                · connected: <span className="font-mono text-foreground/80">{agentClient}</span>
              </>
            ) : (
              <span className="inline-flex items-center gap-1 text-amber-700 dark:text-amber-300">
                <AlertCircle className="size-3" /> no agent connected
              </span>
            )}
          </span>
        </span>
        <div className="flex shrink-0 items-center gap-1">
          <span className="flex items-center gap-1 px-1 font-mono text-muted-foreground" title="Time since this task was queued">
            <Clock className="size-3 text-primary" />
            Elapsed: {formatElapsed(elapsedSecs)}
          </span>
          <Button
            variant="ghost"
            size="sm"
            onClick={handleSwitchEngine}
            className="h-6 px-2 text-xs text-muted-foreground hover:text-foreground"
          >
            <ArrowLeft className="size-3" /> Switch engine
          </Button>
        </div>
      </div>

      {/* Line 2: what to tell the agent */}
      <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 pl-5 text-muted-foreground">
        <span>Tell your agent:</span>
        <code className="rounded bg-muted px-1.5 py-0.5 font-mono text-foreground">{agentPrompt}</code>
        <Button size="sm" variant="outline" className="h-6 gap-1 px-2 text-xs" onClick={copyPrompt}>
          {copiedPrompt ? <Check className="size-3 text-emerald-500" /> : <Copy className="size-3" />}
          {copiedPrompt ? "Copied" : "Copy prompt"}
        </Button>
      </div>

      {/* Only when no agent is connected: the one-time MCP setup command */}
      {!agentConnected && (
        <div className="mt-1.5 space-y-1 pl-5">
          <p className="text-amber-800 dark:text-amber-200">Connect Claude Code to this RL Studio instance first:</p>
          <div className="relative rounded border border-border bg-background py-1.5 pl-2 pr-9 font-mono text-[0.6875rem] text-foreground break-all">
            <code>{mcpCommand}</code>
            <Button
              size="sm"
              variant="ghost"
              aria-label="Copy MCP setup command"
              className="absolute right-1 top-1 size-6 p-0 text-muted-foreground hover:text-foreground"
              onClick={copyMcpCommand}
            >
              {copiedCmd ? <Check className="size-3 text-emerald-500" /> : <Copy className="size-3" />}
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}
