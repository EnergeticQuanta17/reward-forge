import { useParams, Link } from "react-router-dom";
import { RefreshCw, ArrowLeft, Bot } from "lucide-react";
import { EmptyState } from "@/components/studio";
import { Button } from "@/components/ui/button";
import { useForge } from "./forge-data";
import ForgeContract from "./ForgeContract";
import ForgeRun from "./ForgeRun";

export default function ForgeDetail() {
  const { id } = useParams<{ id: string }>();
  const { data: forge, isLoading, error } = useForge(id);

  if (isLoading) {
    return (
      <div className="studio-page py-20 flex flex-col items-center justify-center gap-3 text-muted-foreground">
        <RefreshCw className="size-6 animate-spin text-primary" />
        <span className="text-sm">Loading Forge session {id}…</span>
      </div>
    );
  }

  if (error || !forge) {
    return (
      <div className="studio-page py-16">
        <EmptyState
          icon={Bot}
          title="Forge Not Found"
          description={`Could not load Forge session "${id}". It may have been deleted or does not exist.`}
          action={
            <Button asChild variant="outline">
              <Link to="/forge">
                <ArrowLeft className="size-4" /> Return to Forge
              </Link>
            </Button>
          }
        />
      </div>
    );
  }

  if (forge.status === "awaiting_approval" || forge.status === "drafting") {
    return <ForgeContract forge={forge} />;
  }

  return <ForgeRun forge={forge} />;
}
