import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { PlaygroundControls } from "@/components/PlaygroundControls";
import { PlaygroundViewport } from "@/components/PlaygroundViewport";
import { EnvironmentConfiguration, SimulationState } from "@/types/playground";
import { ArrowLeft, Play, Pause, RotateCcw, Save, Share2 } from "lucide-react";
import { useNavigate, useParams } from "react-router-dom";
import { Progress } from "@/components/ui/progress";
import { PageHeader, StatusBadge } from "@/components/studio";

const defaultConfig: EnvironmentConfiguration = {
  baseEnvironmentXML: "",
  physics: {
    gravity: -9.81,
    friction: 1.0,
    wind: { x: 0, y: 0, z: 0 },
    simulationSpeed: 1.0
  },
  perturbations: {
    randomForce: {
      enabled: false,
      frequency: 5,
      magnitude: 20,
      direction: 'random'
    },
    sensorNoise: {
      enabled: false,
      level: 10,
      type: 'gaussian'
    }
  },
  obstacles: [],
  terrain: {
    mode: 'flat'
  }
};

export default function PlaygroundSandbox() {
  const navigate = useNavigate();
  const { agentId } = useParams();
  
  const [config, setConfig] = useState<EnvironmentConfiguration>(defaultConfig);
  const [simulationState, setSimulationState] = useState<SimulationState>({
    isRunning: false,
    currentEpisode: 1,
    currentStep: 0,
    currentReward: 0,
    episodeHistory: [],
    robustnessScore: 7.5
  });
  const [showDashboard, setShowDashboard] = useState(true);

  const handleStartPause = () => {
    setSimulationState(prev => ({
      ...prev,
      isRunning: !prev.isRunning
    }));
  };

  const handleReset = () => {
    setSimulationState({
      isRunning: false,
      currentEpisode: 1,
      currentStep: 0,
      currentReward: 0,
      episodeHistory: [],
      robustnessScore: 7.5
    });
  };

  const handleResetConfig = () => {
    setConfig(defaultConfig);
  };

  // Mock performance data
  const successRate = 68;
  const avgEpisodeLength = 145;
  const recentEpisodes = [423, 387, 512, 456, 398, 467, 534, 489, 401, 456];

  return (
    <div className="studio-page space-y-6">
      <PageHeader
        eyebrow="Compete / Sandbox"
        title="Robustness sandbox"
        description="Perturb an environment and observe how a trained policy behaves outside its nominal conditions."
        meta={<><StatusBadge status={simulationState.isRunning ? "running" : "paused"} /><Badge variant="outline" className="font-mono">Agent {agentId || "local"}</Badge></>}
        actions={<>
            <Button variant="outline" onClick={() => navigate("/playground")}><ArrowLeft /> Playground</Button>
            <Button variant="outline" size="sm">
              <Save className="h-4 w-4" /> Save config
            </Button>
            <Button variant="outline" size="sm">
              <Share2 className="h-4 w-4" /> Share
            </Button>
        </>}
      />

      {/* Main Content */}
      <div className="grid min-h-[44rem] overflow-hidden rounded-lg border bg-card lg:grid-cols-[19rem_minmax(0,1fr)]">
        {/* Left Sidebar - Control Panel */}
        <aside className="overflow-y-auto border-r bg-muted/15">
          <PlaygroundControls
            config={config}
            onConfigChange={setConfig}
            onReset={handleResetConfig}
          />
        </aside>

        {/* Main Viewport */}
        <main className="flex min-w-0 flex-col">
          {/* 3D Viewport */}
          <div className="flex-1 p-4">
            <PlaygroundViewport simulationState={simulationState} />
          </div>

          {/* Control Buttons */}
          <div className="border-t p-4 bg-card/30">
            <div className="flex items-center justify-center gap-4">
              <Button
                size="lg"
                onClick={handleStartPause}
                variant={simulationState.isRunning ? "secondary" : "default"}
              >
                {simulationState.isRunning ? (
                  <>
                    <Pause className="h-5 w-5 mr-2" />
                    Pause
                  </>
                ) : (
                  <>
                    <Play className="h-5 w-5 mr-2" />
                    Start
                  </>
                )}
              </Button>
              <Button
                size="lg"
                variant="outline"
                onClick={handleReset}
              >
                <RotateCcw className="h-5 w-5 mr-2" />
                Reset Episode
              </Button>
            </div>
          </div>

          {/* Performance Dashboard */}
          {showDashboard && (
            <div className="border-t bg-card/50">
              <div className="p-4">
                <div className="flex items-center justify-between mb-4">
                  <h3 className="font-semibold">Performance Dashboard</h3>
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() => setShowDashboard(false)}
                  >
                    Collapse
                  </Button>
                </div>

                <div className="grid grid-cols-4 gap-4">
                  {/* Success Rate */}
                  <Card>
                    <CardContent className="pt-6">
                      <div className="text-center">
                        <p className="text-sm text-muted-foreground mb-2">Success Rate</p>
                        <p className="font-mono text-3xl font-semibold text-success">{successRate}%</p>
                        <Progress value={successRate} className="mt-2" />
                      </div>
                    </CardContent>
                  </Card>

                  {/* Avg Episode Length */}
                  <Card>
                    <CardContent className="pt-6">
                      <div className="text-center">
                        <p className="text-sm text-muted-foreground mb-2">Avg Episode Length</p>
                        <p className="text-3xl font-bold">{avgEpisodeLength}</p>
                        <p className="text-xs text-muted-foreground mt-2">steps</p>
                      </div>
                    </CardContent>
                  </Card>

                  {/* Robustness Score */}
                  <Card>
                    <CardContent className="pt-6">
                      <div className="text-center">
                        <p className="text-sm text-muted-foreground mb-2">Robustness Score</p>
                        <div className="flex items-baseline justify-center gap-1">
                          <p className="font-mono text-3xl font-semibold">{simulationState.robustnessScore.toFixed(1)}</p>
                          <p className="text-sm text-muted-foreground">/10</p>
                        </div>
                        <Progress value={simulationState.robustnessScore * 10} className="mt-2" />
                      </div>
                    </CardContent>
                  </Card>

                  {/* Live Chart Placeholder */}
                  <Card>
                    <CardContent className="pt-6">
                      <div className="text-center">
                        <p className="text-sm text-muted-foreground mb-2">Recent Episodes</p>
                        <div className="h-16 flex items-end justify-center gap-1">
                          {recentEpisodes.map((reward, i) => (
                            <div
                              key={i}
                              className="w-4 bg-primary/40 rounded-t"
                              style={{ height: `${(reward / 600) * 100}%` }}
                            />
                          ))}
                        </div>
                        <p className="text-xs text-muted-foreground mt-2">Last 10 rewards</p>
                      </div>
                    </CardContent>
                  </Card>
                </div>

                <div className="mt-4 flex justify-center gap-2">
                  <Button variant="outline" size="sm">
                    Download Report
                  </Button>
                  <Button variant="outline" size="sm">
                    Compare to Baseline
                  </Button>
                </div>
              </div>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
