import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { PlaygroundControls } from "@/components/PlaygroundControls";
import { PlaygroundViewport } from "@/components/PlaygroundViewport";
import { EnvironmentConfiguration, SimulationState } from "@/types/playground";
import { ArrowLeft, Play, Pause, RotateCcw, Save, Share2, Settings } from "lucide-react";
import { useNavigate, useParams } from "react-router-dom";
import { Separator } from "@/components/ui/separator";
import { Progress } from "@/components/ui/progress";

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
    <div className="h-screen flex flex-col bg-background">
      {/* Top Bar */}
      <header className="border-b bg-card/50 backdrop-blur-sm">
        <div className="px-4 py-3 flex items-center justify-between">
          <div className="flex items-center gap-4">
            <Button
              variant="ghost"
              size="sm"
              onClick={() => navigate("/playground")}
            >
              <ArrowLeft className="h-4 w-4 mr-2" />
              Back
            </Button>
            <Separator orientation="vertical" className="h-6" />
            <div>
              <h1 className="text-lg font-semibold flex items-center gap-2">
                🎮 Agent Playground: Humanoid PPO v3
              </h1>
              <p className="text-xs text-muted-foreground">
                Testing robustness in modified environment
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <Button variant="outline" size="sm">
              <Save className="h-4 w-4 mr-2" />
              Save Config
            </Button>
            <Button variant="outline" size="sm">
              <Share2 className="h-4 w-4 mr-2" />
              Share
            </Button>
            <Button variant="outline" size="sm" onClick={handleReset}>
              <RotateCcw className="h-4 w-4 mr-2" />
              Reset
            </Button>
            <Button variant="ghost" size="sm">
              <Settings className="h-4 w-4" />
            </Button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <div className="flex-1 flex overflow-hidden">
        {/* Left Sidebar - Control Panel */}
        <aside className="border-r bg-card/30 overflow-y-auto">
          <PlaygroundControls
            config={config}
            onConfigChange={setConfig}
            onReset={handleResetConfig}
          />
        </aside>

        {/* Main Viewport */}
        <main className="flex-1 flex flex-col">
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
                        <p className="text-3xl font-bold text-green-500">{successRate}%</p>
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
                          <p className="text-3xl font-bold">{simulationState.robustnessScore.toFixed(1)}</p>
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
