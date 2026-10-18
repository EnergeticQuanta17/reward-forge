import { Toaster } from "@/components/ui/toaster";
import { Toaster as Sonner } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Routes, Route } from "react-router-dom";
import { TrainingProvider } from "@/context/TrainingContext";
import { WebSocketProvider } from "@/context/WebSocketContext";
import Landing from "./pages/Landing";
import Dashboard from "./pages/Dashboard";
import ResearchWorkspace from "./pages/ResearchWorkspace";
import ProjectsPage from "./pages/ProjectsPage";
import ExperimentsPage from "./pages/ExperimentsPage";
import ExperimentDetail from "./pages/ExperimentDetail";
import EnvironmentSelection from "./pages/EnvironmentSelection";
import AlgorithmSelection from "./pages/AlgorithmSelection";
import RewardPolicyEditor from "./pages/RewardPolicyEditor";
import ExplainableRL from "./pages/ExplainableRL";
import EnvironmentCustomization from "./pages/EnvironmentCustomization";
import ExperimentQueue from "./pages/ExperimentQueue";
import CustomAlgorithmUpload from "./pages/CustomAlgorithmUpload";
import HyperparameterOptimization from "./pages/HyperparameterOptimization";
import Playground from "./pages/Playground";
import PlaygroundSandbox from "./pages/PlaygroundSandbox";
import PastExperiments from "./pages/PastExperiments";
import PolicyLibrary from "./pages/PolicyLibrary";
import PolicyDetail from "./pages/PolicyDetail";
import ExperimentLineage from "./pages/ExperimentLineage";
import NotFound from "./pages/NotFound";
import { StudioShell } from "./components/studio/StudioShell";

const queryClient = new QueryClient();

const App = () => (
  <QueryClientProvider client={queryClient}>
    <TooltipProvider>
      <WebSocketProvider>
        <TrainingProvider>
          <Toaster />
          <Sonner />
          <BrowserRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
            <Routes>
              <Route path="/" element={<Landing />} />
              <Route element={<StudioShell />}>
                <Route path="/overview" element={<ProjectsPage />} />
                <Route path="/experiments" element={<ExperimentsPage />} />
                <Route path="/experiments/lineage" element={<ExperimentLineage />} />
                <Route path="/experiments/:nodeId" element={<ExperimentDetail />} />
                <Route path="/research-workspace-preview" element={<ResearchWorkspace />} />
                <Route path="/dashboard" element={<Dashboard />} />
                <Route path="/environments" element={<EnvironmentSelection />} />
                <Route path="/algorithms" element={<AlgorithmSelection />} />
                <Route path="/reward-policy" element={<RewardPolicyEditor />} />
                <Route path="/explainable-rl" element={<ExplainableRL />} />
                <Route path="/environment-customization" element={<EnvironmentCustomization />} />
                <Route path="/experiment-queue" element={<ExperimentQueue />} />
                <Route path="/past-experiments" element={<PastExperiments />} />
                <Route path="/past-experiments/:sessionId" element={<PastExperiments />} />
                <Route path="/policies" element={<PolicyLibrary />} />
                <Route path="/policies/:policyId" element={<PolicyDetail />} />
                <Route path="/custom-algorithm-upload" element={<CustomAlgorithmUpload />} />
                <Route path="/hyperparameter-optimization" element={<HyperparameterOptimization />} />
                <Route path="/playground" element={<Playground />} />
                <Route path="/playground/sandbox/:agentId" element={<PlaygroundSandbox />} />
                <Route path="*" element={<NotFound />} />
              </Route>
            </Routes>
          </BrowserRouter>
        </TrainingProvider>
      </WebSocketProvider>
    </TooltipProvider>
  </QueryClientProvider>
);

export default App;
