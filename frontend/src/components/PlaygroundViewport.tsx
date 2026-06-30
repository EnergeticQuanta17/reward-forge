import { Card } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { SimulationState } from "@/types/playground";
import { Activity, Zap, Timer } from "lucide-react";

interface PlaygroundViewportProps {
  simulationState: SimulationState;
}

export const PlaygroundViewport = ({ simulationState }: PlaygroundViewportProps) => {
  return (
    <div className="relative w-full h-full bg-gradient-to-br from-background to-muted/20 rounded-lg overflow-hidden">
      {/* HUD Overlays */}
      <div className="absolute top-4 right-4 flex gap-2 z-10">
        <Badge variant="secondary" className="text-xs">
          <Activity className="h-3 w-3 mr-1" />
          60 FPS
        </Badge>
        <Badge variant="secondary" className="text-xs">
          <Zap className="h-3 w-3 mr-1" />
          1.0x Speed
        </Badge>
      </div>

      <div className="absolute top-4 left-4 space-y-2 z-10">
        <Badge variant="outline" className="text-xs">
          Episode {simulationState.currentEpisode}
        </Badge>
        <Badge variant="outline" className="text-xs">
          <Timer className="h-3 w-3 mr-1" />
          Step {simulationState.currentStep}
        </Badge>
      </div>

      <div className="absolute bottom-4 left-4 z-10">
        <Card className="p-3">
          <p className="text-xs text-muted-foreground">Current Reward</p>
          <p className="text-2xl font-bold">{simulationState.currentReward.toFixed(1)}</p>
        </Card>
      </div>

      {/* 3D Viewport Placeholder */}
      <div className="flex items-center justify-center h-full">
        <div className="text-center space-y-4">
          <div className="w-64 h-64 mx-auto bg-gradient-to-br from-primary/20 to-primary/5 rounded-lg flex items-center justify-center border-2 border-dashed border-primary/20">
            <div className="text-center space-y-2">
              <Activity className="h-12 w-12 mx-auto text-primary/40 animate-pulse" />
              <p className="text-sm text-muted-foreground">3D MuJoCo Viewport</p>
              <p className="text-xs text-muted-foreground">
                Agent simulation will render here
              </p>
            </div>
          </div>
          <div className="space-y-1">
            <p className="text-xs text-muted-foreground">Camera Controls:</p>
            <p className="text-xs text-muted-foreground">Drag to rotate • Scroll to zoom • Right-click to pan</p>
          </div>
        </div>
      </div>

      {/* Status indicator */}
      {simulationState.isRunning && (
        <div className="absolute top-1/2 right-4 transform -translate-y-1/2">
          <Badge variant="default" className="animate-pulse">
            Running
          </Badge>
        </div>
      )}
    </div>
  );
};
