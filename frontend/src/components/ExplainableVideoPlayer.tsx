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
    <Card className="bg-gradient-to-br from-violet-50 to-blue-50 dark:from-violet-950/20 dark:to-blue-950/20">
      <CardContent className="p-6">
        {/* Episode Visualization Area */}
        <div className="relative bg-white dark:bg-slate-900 rounded-lg border-2 border-violet-200 dark:border-violet-800 min-h-[400px] flex items-center justify-center mb-4 overflow-hidden">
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
                <div className="inline-flex items-center justify-center w-24 h-24 rounded-full bg-violet-100 dark:bg-violet-900/50 mb-4">
                  <Gamepad2 className="w-12 h-12 text-violet-600 dark:text-violet-400" />
                </div>
                <h3 className="text-2xl font-bold text-violet-900 dark:text-violet-100 mb-2">
                  Episode {episodeNumber}
                </h3>
                <p className="text-sm text-muted-foreground mb-4">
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
            <Badge variant="outline" className="text-xs">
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
            <span className="font-medium">{progress.toFixed(1)}%</span>
          </div>
          <Progress value={progress} className="h-3" />
        </div>

        {/* Stats Grid */}
        <div className="grid grid-cols-2 gap-4 mt-4">
          <div className="text-center p-3 bg-white dark:bg-slate-900 rounded-lg border">
            <p className="text-xs text-muted-foreground mb-1">Current Step</p>
            <p className="text-2xl font-bold text-violet-600">{currentStep}</p>
          </div>
          <div className="text-center p-3 bg-white dark:bg-slate-900 rounded-lg border">
            <p className="text-xs text-muted-foreground mb-1">Total Score</p>
            <p className="text-2xl font-bold text-blue-600">{currentScore}</p>
          </div>
        </div>

        {/* Note about video rendering */}
        <div className="mt-4 p-3 bg-blue-50 dark:bg-blue-950/30 border border-blue-200 dark:border-blue-800 rounded-lg">
          <p className="text-xs text-blue-700 dark:text-blue-300">
            💡 <strong>Note:</strong> Visual rendering of the environment will be available when WebSocket connection sends frame data.
          </p>
        </div>
      </CardContent>
    </Card>
  );
};

export default ExplainableVideoPlayer;
