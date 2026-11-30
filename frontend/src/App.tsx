import { Toaster } from "@/components/ui/toaster";
import { Toaster as Sonner } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import { TrainingProvider } from "@/context/TrainingContext";
import { WebSocketProvider } from "@/context/WebSocketContext";
import Landing from "./pages/Landing";
import Dashboard from "./pages/Dashboard";
import ExperimentsPage from "./pages/ExperimentsPage";
import ExperimentDetail from "./pages/ExperimentDetail";
import EnvironmentSelection from "./pages/EnvironmentSelection";
import AlgorithmSelection from "./pages/AlgorithmSelection";
import RewardPolicyEditor from "./pages/RewardPolicyEditor";
import ExplainableRL from "./pages/ExplainableRL";
import PastExperiments from "./pages/PastExperiments";
import PolicyLibrary from "./pages/PolicyLibrary";
import PolicyDetail from "./pages/PolicyDetail";
import Lab from "./pages/Lab";
import ForgeHome from "./pages/forge/ForgeHome";
import ForgeDetail from "./pages/forge/ForgeDetail";
import { ShowcasePlayer } from "./pages/showcase/ShowcasePlayer";
import { Sparkles } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Link } from "react-router-dom";
import NotFound from "./pages/NotFound";
import About from "./pages/About";
import Results from "./pages/Results";
import { BackendStatusProvider } from "@/context/BackendStatus";
import { IS_PUBLIC_MODE, IS_SHOWCASE_ONLY, REPO_URL } from "@/config/public-mode";
import { StudioShell } from "./components/studio/StudioShell";
import { RouteErrorBoundary } from "./components/studio/ErrorBoundary";

const queryClient = new QueryClient();

function ShowcaseOnlyNotice() {
  return (
    <div className="min-h-screen bg-background text-foreground flex flex-col items-center justify-center p-6 text-center space-y-6">
      <div className="size-16 rounded-2xl bg-primary/10 grid place-items-center text-primary mx-auto">
        <Sparkles className="size-8" />
      </div>
      <div className="space-y-2 max-w-lg">
        <h1 className="font-heading text-2xl font-bold">Not part of the static site</h1>
        <p className="text-sm text-muted-foreground leading-relaxed">
          This page is not available on the static site, which shows recorded experiments and the results table.
          Full interactive reward design, local Gymnasium/MuJoCo training, and Redis/RQ execution run locally on your machine.
        </p>
      </div>
      <div className="flex flex-wrap items-center justify-center gap-3">
        <Button asChild>
          <Link to="/showcase">Watch a recorded run</Link>
        </Button>
        <Button asChild variant="outline">
          <Link to="/">Home</Link>
        </Button>
        {REPO_URL && (
          <Button asChild variant="outline">
            <a href={REPO_URL} target="_blank" rel="noreferrer">
              Clone on GitHub
            </a>
          </Button>
        )}
      </div>
    </div>
  );
}

/** Operator-only routes: in public mode they redirect to /forge. */
const OPERATOR_ROUTES = [
  "/lab",
  "/dashboard",
  "/experiments",
  "/experiments/*",
  "/environments",
  "/algorithms",
  "/reward-policy",
  "/explainable-rl",
  "/past-experiments",
  "/past-experiments/*",
  "/overview",
  "/experiment-queue",
];

// Vite BASE_URL is "/" or "/sub/"; the router wants no trailing slash.
const ROUTER_BASENAME = (import.meta.env.BASE_URL || "/").replace(/\/+$/, "") || undefined;

const App = () => {
  if (IS_SHOWCASE_ONLY) {
    return (
      <QueryClientProvider client={queryClient}>
        <TooltipProvider>
          <Toaster />
          <Sonner />
          <BrowserRouter basename={ROUTER_BASENAME} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
            <Routes>
              <Route path="/" element={<Landing />} />
              <Route path="/showcase" element={<ShowcasePlayer />} />
              <Route path="/showcase/:slug" element={<ShowcasePlayer />} />
              <Route path="/results" element={<Results />} />
              <Route path="/about" element={<About standalone />} />
              <Route path="*" element={<ShowcaseOnlyNotice />} />
            </Routes>
          </BrowserRouter>
        </TooltipProvider>
      </QueryClientProvider>
    );
  }

  return (
    <QueryClientProvider client={queryClient}>
      <TooltipProvider>
        <BackendStatusProvider>
        <WebSocketProvider>
          <TrainingProvider>
            <Toaster />
            <Sonner />
            <BrowserRouter basename={ROUTER_BASENAME} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
              <RouteErrorBoundary>
                <Routes>
                  <Route path="/" element={<Landing />} />
                  <Route path="/showcase" element={<ShowcasePlayer />} />
                  <Route path="/showcase/:slug" element={<ShowcasePlayer />} />
                  <Route path="/results" element={<Results />} />
                  <Route element={<StudioShell />}>
                    {/* Reward Forge Core Routes */}
                    <Route path="/forge" element={<ForgeHome />} />
                    <Route path="/forge/:id" element={<ForgeDetail />} />

                    {IS_PUBLIC_MODE ? (
                      OPERATOR_ROUTES.map((path) => (
                        <Route key={path} path={path} element={<Navigate to="/forge" replace />} />
                      ))
                    ) : (
                      <>
                    {/* Unified Experiments & Backwards-Compatible Redirects */}
                    <Route path="/experiments" element={<ExperimentsPage />} />
                    <Route path="/experiments/:nodeId" element={<ExperimentDetail />} />
                    <Route path="/overview" element={<Navigate to="/experiments?tab=projects" replace />} />
                    <Route path="/experiments/lineage" element={<Navigate to="/experiments?tab=lineage" replace />} />
                    <Route path="/experiment-queue" element={<Navigate to="/experiments?tab=runs" replace />} />
                    <Route path="/past-experiments" element={<Navigate to="/experiments?tab=compare" replace />} />
                    <Route path="/past-experiments/:sessionId" element={<PastExperiments />} />
                      </>
                    )}

                    {/* Policy Library */}
                    <Route path="/policies" element={<PolicyLibrary />} />
                    <Route path="/policies/:policyId" element={<PolicyDetail />} />
                    <Route path="/policy-library" element={<Navigate to="/policies" replace />} />

                    {!IS_PUBLIC_MODE && (
                      <>
                    {/* Lab Hub & Manual Operations */}
                    <Route path="/lab" element={<Lab />} />
                    <Route path="/dashboard" element={<Dashboard />} />
                    <Route path="/environments" element={<EnvironmentSelection />} />
                    <Route path="/algorithms" element={<AlgorithmSelection />} />
                    <Route path="/reward-policy" element={<RewardPolicyEditor />} />
                    <Route path="/explainable-rl" element={<ExplainableRL />} />
                      </>
                    )}

                    <Route path="/about" element={<About />} />

                    {/* Fallback 404 */}
                    <Route path="*" element={<NotFound />} />
                  </Route>
                </Routes>
              </RouteErrorBoundary>
            </BrowserRouter>
          </TrainingProvider>
      </WebSocketProvider>
        </BackendStatusProvider>
    </TooltipProvider>
      </QueryClientProvider>
    );
};

export default App;
