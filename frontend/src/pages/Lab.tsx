import { useDocumentTitle } from "@/hooks/use-document-title";
import {
  Activity,
  BrainCircuit,
  Gamepad2,
  GitCompareArrows,
  ListOrdered,
  SearchCode,
  Sparkles,
} from "lucide-react";
import { PageHeader, QuickAction } from "@/components/studio";

export default function Lab() {
  useDocumentTitle("Lab");
  return (
    <div className="studio-page space-y-8">
      <PageHeader
        eyebrow="Manual Tools Hub"
        title="Lab"
        description="Direct controls for individual learners, custom reward DSL functions, environments, and post-hoc diagnostics."
      />
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        <QuickAction
          title="Training Studio"
          description="Control one live learner in detail with real-time telemetry."
          to="/dashboard"
          icon={Activity}
        />
        <QuickAction
          title="Reward Library"
          description="Design, test, and version behavioral reward functions in DSL."
          to="/reward-policy"
          icon={Sparkles}
        />
        <QuickAction
          title="Environments"
          description="Inspect Gymnasium and MuJoCo simulation environments."
          to="/environments"
          icon={Gamepad2}
        />
        <QuickAction
          title="Algorithms"
          description="Explore and benchmark supported learning algorithms."
          to="/algorithms"
          icon={BrainCircuit}
        />
        <QuickAction
          title="Explainability"
          description="Inspect decision traces, action saliency, and pivotal transitions."
          to="/explainable-rl"
          icon={SearchCode}
        />
        <QuickAction
          title="Run Queue"
          description="Monitor active and queued worker training jobs."
          to="/experiments?tab=runs"
          icon={ListOrdered}
        />
        <QuickAction
          title="Compare"
          description="Benchmark past runs across seeds and learning curves."
          to="/experiments?tab=compare"
          icon={GitCompareArrows}
        />
      </div>
    </div>
  );
}
