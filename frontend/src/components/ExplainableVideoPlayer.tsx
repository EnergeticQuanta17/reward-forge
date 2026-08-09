import React from 'react';
import { Card, CardContent } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Progress } from '@/components/ui/progress';
import { Gamepad2, TrendingUp, TrendingDown } from 'lucide-react';

interface ExplainableVideoPlayerProps {
  currentStep: number;
  totalSteps: number;
  currentScore: number;
  episodeNumber: number;
  currentReward?: number;
  canvasRef: React.RefObject<HTMLCanvasElement>;
  hasCanvasContent?: boolean;
}

const ExplainableVideoPlayer: React.FC<ExplainableVideoPlayerProps> = ({
  currentStep,
  totalSteps,
  currentScore,
  episodeNumber,
  currentReward = 0,
  canvasRef,
  hasCanvasContent = false
}) => {
  const progress = totalSteps > 0 ? (currentStep / totalSteps) * 100 : 0;

  return (
    <Card className="overflow-hidden">
      <CardContent className="p-4">
        {/* Episode Visualization Area */}
        <div className="relative mb-4 flex min-h-[440px] items-center justify-center overflow-hidden rounded-md border border-studio-sidebar-muted bg-studio-sidebar shadow-inner">
          {/* Canvas for rendering environment */}
          <canvas
            ref={canvasRef}
            className="object-contain"
            style={{
              maxWidth: '100%',
              maxHeight: '400px',
              width: 'auto',
              height: 'auto',
              objectFit: 'contain',
              display: hasCanvasContent ? 'block' : 'none'
            }}
          />

          {/* Fallback when no canvas content - Center Icon */}
          {!hasCanvasContent && (
            <div className="absolute inset-0 flex items-center justify-center p-8">
              <div className="text-center">
                <div className="mb-4 inline-flex h-20 w-20 items-center justify-center rounded-2xl border border-primary/25 bg-primary/15">
                  <Gamepad2 className="h-10 w-10 text-primary" />
                </div>
                <h3 className="mb-2 text-2xl font-semibold text-white">
                  Episode {episodeNumber}
                </h3>
                <p className="mb-4 font-mono text-xs text-studio-sidebar-foreground/60">
                  Step {currentStep} of {totalSteps}
                </p>

                {/* Current Reward Badge */}
                <Badge
                  variant={currentReward >= 0 ? "default" : "destructive"}
                  className="text-lg px-4 py-2"
                >
                  {currentReward >= 0 ? (
                    <TrendingUp className="w-4 h-4 mr-2" />
                  ) : (
                    <TrendingDown className="w-4 h-4 mr-2" />
                  )}
                  Reward: {currentReward >= 0 ? '+' : ''}{currentReward}
                </Badge>
              </div>
            </div>
          )}

          {/* Episode Badge in Top Right */}
          <div className="absolute top-4 right-4">
            <Badge variant="outline" className="border-white/15 bg-black/40 font-mono text-xs text-white">
              Episode #{episodeNumber}
            </Badge>
          </div>

          {/* Reward Badge Overlay (shows when canvas has content) */}
          {hasCanvasContent && (
            <div className="absolute bottom-4 left-4">
              <Badge
                variant={currentReward >= 0 ? "default" : "destructive"}
                className="text-sm px-3 py-1 bg-black/70"
              >
                {currentReward >= 0 ? (
                  <TrendingUp className="w-3 h-3 mr-1" />
                ) : (
                  <TrendingDown className="w-3 h-3 mr-1" />
                )}
                Reward: {currentReward >= 0 ? '+' : ''}{currentReward}
              </Badge>
            </div>
          )}
        </div>

        {/* Progress Bar */}
        <div className="space-y-2">
          <div className="flex items-center justify-between text-sm">
            <span className="text-muted-foreground">Episode Progress</span>
            <span className="font-mono text-xs font-medium">{progress.toFixed(1)}%</span>
          </div>
          <Progress value={progress} className="h-3" />
        </div>

        {/* Stats Grid */}
        <div className="grid grid-cols-2 gap-4 mt-4">
          <div className="rounded-md border bg-muted/25 p-3 text-center">
            <p className="text-xs text-muted-foreground mb-1">Current Step</p>
            <p className="font-mono text-2xl font-semibold text-primary">{currentStep}</p>
          </div>
          <div className="rounded-md border bg-muted/25 p-3 text-center">
            <p className="text-xs text-muted-foreground mb-1">Total Score</p>
            <p className="font-mono text-2xl font-semibold text-info">{currentScore}</p>
          </div>
        </div>

        {/* Note about video rendering */}
        <div className="mt-4 rounded-md border border-info/20 bg-info/5 p-3">
          <p className="text-xs text-info">
            💡 <strong>Note:</strong> Visual rendering of the environment will be available when WebSocket connection sends frame data.
          </p>
        </div>
      </CardContent>
    </Card>
  );
};

export default ExplainableVideoPlayer;
