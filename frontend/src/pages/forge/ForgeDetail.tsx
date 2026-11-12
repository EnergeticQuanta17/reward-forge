import { useParams, Link } from "react-router-dom";
import { RefreshCw, ArrowLeft, Bot, WifiOff } from "lucide-react";
import { EmptyState, PageHeader } from "@/components/studio";
import { Button } from "@/components/ui/button";
import { useDocumentTitle } from "@/hooks/use-document-title";
import { ForgeApiError, useForge } from "./forge-data";
import ForgeContract from "./ForgeContract";
import ForgeRun from "./ForgeRun";
import { WaitingForAgentCard } from "./WaitingForAgentCard";

function shortGoal(goal: string) {
  return goal.length > 48 ? `${goal.slice(0, 47)}…` : goal;
}

export default function ForgeDetail() {
  const { id } = useParams<{ id: string }>();
  const { data: forge, isLoading, error, refetch, isFetching } = useForge(id);
  useDocumentTitle(forge ? `Forge · ${shortGoal(forge.goal)}` : "Forge");

  if (isLoading) {
    return (
      <div className="studio-page py-20 flex flex-col items-center justify-center gap-3 text-muted-foreground">
        <RefreshCw className="size-6 animate-spin text-primary" />
        <span className="text-sm">Loading Forge session {id}…</span>
      </div>
    );
  }

  if (error || !forge) {
    const notFound = error instanceof ForgeApiError && error.status === 404;
    return (
      <div className="studio-page py-16">
        <EmptyState
          icon={notFound ? Bot : WifiOff}
          title={notFound ? "Forge not found" : "Backend unreachable"}
          description={
            notFound
              ? `Could not load Forge session "${id}". It may have been deleted or does not exist.`
              : `${(error as Error | null)?.message ?? "The Forge service did not respond."} Start the backend and retry.`
          }
          action={
            <div className="flex gap-2">
              {!notFound && (
                <Button variant="default" onClick={() => refetch()} disabled={isFetching}>
                  <RefreshCw className={`size-4 ${isFetching ? "animate-spin" : ""}`} /> Retry
                </Button>
              )}
              <Button asChild variant="outline">
                <Link to="/forge">
                  <ArrowLeft className="size-4" /> Return to Forge
                </Link>
              </Button>
            </div>
          }
        />
      </div>
    );
  }

  if (forge.status === "drafting" || (forge.status === "awaiting_approval" && !forge.contract)) {
    return <DraftingView forge={forge} />;
  }

  if (forge.status === "awaiting_approval") {
    // Remount the editor whenever the server contract changes so local edit state can never go stale.
    return <ForgeContract key={`${forge.id}:${JSON.stringify(forge.contract)}`} forge={forge} />;
  }

  return <ForgeRun forge={forge} />;
}

function DraftingView({ forge }: { forge: NonNullable<ReturnType<typeof useForge>["data"]> }) {
  const isAgent = (forge.engine ?? "agent") === "agent" || forge.llm_provider === "mcp-agent";
  return (
    <div className="studio-page space-y-6">
      <PageHeader
        eyebrow="Goal contract"
        title="Drafting reward functions"
        description={`"${forge.goal}"`}
      />
      {isAgent ? (
        <WaitingForAgentCard forge={forge} context="contract" />
      ) : (
        <div className="rounded-2xl border border-border bg-card p-6 flex items-center gap-3 text-sm text-muted-foreground">
          <RefreshCw className="size-5 animate-spin text-primary shrink-0" />
          <span>
            {forge.engine === "fake"
              ? "Loading the offline demo contract…"
              : "Claude is drafting a fitness metric and candidate reward functions…"}{" "}
            This page updates automatically.
          </span>
        </div>
      )}
    </div>
  );
}
