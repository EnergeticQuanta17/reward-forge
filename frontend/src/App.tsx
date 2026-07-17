import { Toaster } from "@/components/ui/toaster";
import { Toaster as Sonner } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Routes, Route } from "react-router-dom";
import { TrainingProvider } from "@/context/TrainingContext";
import { WebSocketProvider } from "@/context/WebSocketContext";
import Landing from "./pages/Landing";
import Dashboard from "./pages/Dashboard";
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
import ChallengeBuilder from "./pages/ChallengeBuilder";
import ChallengeLeaderboard from "./pages/ChallengeLeaderboard";
import PastExperiments from "./pages/PastExperiments";
import NotFound from "./pages/NotFound";

const queryClient = new QueryClient();

const App = () => (
  <QueryClientProvider client={queryClient}>
    <TooltipProvider>
      <WebSocketProvider>
        <TrainingProvider>
          <Toaster />
          <Sonner />
          <BrowserRouter>
            <Routes>
              <Route path="/" element={<Landing />} />
              <Route path="/dashboard" element={<Dashboard />} />
              <Route path="/environments" element={<EnvironmentSelection />} />
              <Route path="/algorithms" element={<AlgorithmSelection />} />
              <Route path="/reward-policy" element={<RewardPolicyEditor />} />
              <Route path="/explainable-rl" element={<ExplainableRL />} />
              <Route path="/environment-customization" element={<EnvironmentCustomization />} />
              <Route path="/experiment-queue" element={<ExperimentQueue />} />
              <Route path="/past-experiments" element={<PastExperiments />} />
              <Route path="/past-experiments/:sessionId" element={<PastExperiments />} />
              <Route path="/custom-algorithm-upload" element={<CustomAlgorithmUpload />} />
              <Route path="/hyperparameter-optimization" element={<HyperparameterOptimization />} />
              <Route path="/playground" element={<Playground />} />
              <Route path="/playground/sandbox/:agentId" element={<PlaygroundSandbox />} />
              <Route path="/playground/challenge/create" element={<ChallengeBuilder />} />
              <Route path="/playground/challenge/:challengeId" element={<ChallengeLeaderboard />} />
              {/* ADD ALL CUSTOM ROUTES ABOVE THE CATCH-ALL "*" ROUTE */}
              <Route path="*" element={<NotFound />} />
            </Routes>
          </BrowserRouter>
        </TrainingProvider>
      </WebSocketProvider>
    </TooltipProvider>
  </QueryClientProvider>
);

export default App;
