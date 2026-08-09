import { ArrowRight, BrainCircuit, Gamepad2 } from "lucide-react";
import { Link } from "react-router-dom";
import { useTrainingState } from "@/context/TrainingContext";

export function ExperimentSummary() {
  const { state } = useTrainingState();
  return (
    <div className="flex flex-col gap-3 rounded-xl border border-primary/15 bg-primary/[0.035] p-3.5 sm:flex-row sm:items-center">
      <div className="flex items-center gap-2 text-xs font-medium text-primary">
        <span className="grid size-7 place-items-center rounded-md bg-primary/10"><Gamepad2 className="size-3.5" /></span>
        <span className="font-mono">{state.selectedEnvironment}</span>
      </div>
      <ArrowRight className="hidden size-3.5 text-muted-foreground sm:block" />
      <div className="flex items-center gap-2 text-xs font-medium text-info">
        <span className="grid size-7 place-items-center rounded-md bg-info/10"><BrainCircuit className="size-3.5" /></span>
        <span className="font-mono">{state.selectedAlgorithm}</span>
      </div>
      <div className="sm:ml-auto">
        <Link to="/dashboard" className="inline-flex items-center gap-1.5 text-xs font-medium text-primary hover:underline">
          Review experiment <ArrowRight className="size-3.5" />
        </Link>
      </div>
    </div>
  );
}
