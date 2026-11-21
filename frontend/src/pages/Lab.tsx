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
        title="Lab"
        description="Hands-on tools for training one agent at a time, writing your own reward rules, browsing environments, and checking why an agent acted the way it did."
      />
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        <QuickAction
          title="Training Studio"
          description="Train one agent and watch its progress live."
          to="/dashboard"
          icon={Activity}
        />
        <QuickAction
          title="Reward Library"
          description="Write, test, and save reward rules that say what counts as good behavior."
          to="/reward-policy"
          icon={Sparkles}
        />
        <QuickAction
          title="Environments"
          description="Browse the simulated worlds an agent can practice in."
          to="/environments"
          icon={Gamepad2}
        />
        <QuickAction
          title="Algorithms"
          description="See the learning methods available and how they compare."
          to="/algorithms"
          icon={BrainCircuit}
        />
        <QuickAction
          title="Explainability"
          description="Step through a trained agent's choices and see what drove each one."
          to="/explainable-rl"
          icon={SearchCode}
        />
        <QuickAction
          title="Run Queue"
          description="See which training jobs are running or waiting."
          to="/experiments?tab=runs"
          icon={ListOrdered}
        />
        <QuickAction
          title="Compare"
          description="Line up past runs and compare how they learned."
          to="/experiments?tab=compare"
          icon={GitCompareArrows}
        />
      </div>
    </div>
  );
}
