import { useRef, useState, useEffect, useCallback } from "react";
import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";
import {
  Play,
  Pause,
  Maximize,
  Minimize,
  SkipBack,
  SkipForward,
  Loader2,
  Gamepad2,
  Bot
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Progress } from "@/components/ui/progress";
import { backendAsset } from "@/lib/backend";

interface DemoFrameMessage {
  type: string;
  timestamp?: string;
  data: {
    frame?: string;
    step?: number;
    episode?: number;
    reward?: number;
    total_reward?: number;
    [key: string]: any;
  };
  [key: string]: any;
}

interface VideoPlayerProps {
  canvasRef: React.RefObject<HTMLCanvasElement>;
  isTraining: boolean;
  isDemoActive: boolean;
  isDemoPaused: boolean;
  isBuffering: boolean;
  currentEpisode: number;
  currentStep: number;
  totalSteps: number;
  progress: number;
  currentStepReward: number;
  currentTotalReward: number;
  hasContent: boolean;
  selectedEnvironment: string;
  selectedAlgorithm: string;
  currentReward?: number;
  onSeek?: (step: number) => void;
  canSeek?: boolean;
  onPauseResume?: () => void;
  hasCompletedPlayback?: boolean;
  videoReplay?: { video_path: string } | DemoFrameMessage[] | string[];
}

const VideoPlayer = ({
  canvasRef,
  isTraining,
  isDemoActive,
  isDemoPaused,
  isBuffering,
  currentEpisode,
  currentStep,
  totalSteps,
  progress,
  currentStepReward,
  currentTotalReward,
  hasContent,
  selectedEnvironment,
  selectedAlgorithm,
  currentReward,
  onSeek,
  canSeek = false,
  onPauseResume,
  hasCompletedPlayback = false,
  videoReplay
}) => {
  const [isFullscreen, setIsFullscreen] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasInitialized = useRef(false);
  const [isHovering, setIsHovering] = useState(false);

  useEffect(() => {
    if (!videoReplay || !Array.isArray(videoReplay) || videoReplay.length === 0) return;

    let frameIndex = 0;
    let rafId: number;
    const fps = 20; // Match backend fps
    const frameInterval = 1000 / fps; // milliseconds per frame
    let lastFrameTime = 0;

    const playFrame = (timestamp: number) => {
      // Throttle to target FPS
      if (timestamp - lastFrameTime >= frameInterval) {
        const frameMsg = videoReplay[frameIndex];

        // Handle both parsed objects and string formats for backwards compatibility
        let frameData;
        if (typeof frameMsg === 'string') {
          try {
            const parsed = JSON.parse(frameMsg);
            frameData = parsed.data || parsed;
          } catch {
            console.warn('Failed to parse video replay frame:', frameMsg);
            frameIndex++;
            if (frameIndex < videoReplay.length) {
              rafId = requestAnimationFrame(playFrame);
            }
            return;
          }
        } else if (frameMsg && typeof frameMsg === 'object') {
          // Already an object, extract data
          frameData = frameMsg.data || frameMsg;
        } else {
          console.warn('Invalid frame format:', frameMsg);
          frameIndex++;
          if (frameIndex < videoReplay.length) {
            rafId = requestAnimationFrame(playFrame);
          }
          return;
        }

        // Get the actual frame image data
        const frameImageData = frameData.frame;

        if (frameImageData) {
          const canvas = canvasRef.current;
          if (canvas) {
            const ctx = canvas.getContext('2d');
            if (ctx) {
              const img = new Image();
              img.onload = () => {
                // First frame: resize canvas to match actual frame dimensions
                if (!canvasInitialized.current) {
                  canvas.width = img.naturalWidth;
                  canvas.height = img.naturalHeight;
                  canvasInitialized.current = true;
                }
                ctx.clearRect(0, 0, canvas.width, canvas.height);
                ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
              };
              img.onerror = () => {
                console.warn('Failed to load frame image');
              };
              img.src = frameImageData;
            }
          }
        }

        frameIndex++;
        lastFrameTime = timestamp;
      }

      if (frameIndex < videoReplay.length) {
        rafId = requestAnimationFrame(playFrame);
      }
    };

    rafId = requestAnimationFrame(playFrame);

    return () => {
      if (rafId) {
        cancelAnimationFrame(rafId);
      }
    };
  }, [videoReplay, canvasRef]);

  // Handle fullscreen change events
  useEffect(() => {
    const handleFullscreenChange = () => {
      setIsFullscreen(!!document.fullscreenElement);
    };

    document.addEventListener('fullscreenchange', handleFullscreenChange);
    return () => {
      document.removeEventListener('fullscreenchange', handleFullscreenChange);
    };
  }, []);

  const toggleFullscreen = useCallback(() => {
    if (!containerRef.current) return;

    if (!document.fullscreenElement) {
      containerRef.current.requestFullscreen().catch((err) => {
        console.error(`Error attempting to enable fullscreen: ${err.message}`);
      });
    } else {
      document.exitFullscreen();
    }
  }, []);

  const handleTimelineSeek = useCallback((value: number[]) => {
    if (onSeek && canSeek) {
      const targetStep = Math.floor((value[0] / 100) * totalSteps);
      onSeek(targetStep);
    }
  }, [onSeek, canSeek, totalSteps]);

  const formatReward = (reward: number | undefined): string => {
    return typeof reward === 'number' ? reward.toFixed(2) : "0.00";
  };

  return (
    <div
      ref={containerRef}
      className={`relative bg-gradient-to-br from-primary/5 to-success/5 rounded-lg flex flex-col ${
        isFullscreen ? 'w-screen h-screen' : 'w-full min-h-[300px]'
      }`}
      onMouseEnter={() => setIsHovering(true)}
      onMouseLeave={() => setIsHovering(false)}
    >
      {/* Video Player Container */}
      <div className="flex-1 flex items-center justify-center relative overflow-hidden">
        {videoReplay && !Array.isArray(videoReplay) && videoReplay.video_path ? (
          <video
            key={videoReplay.video_path}
            ref={videoRef}
            src={backendAsset(`videos/${videoReplay.video_path.replace(/^\.\//, '')}`)}
            controls
            autoPlay
            className="object-contain"
            style={isFullscreen ? {
              width: '100%',
              height: '100%',
              objectFit: 'contain'
            } : {
              maxWidth: '100%',
              maxHeight: '60vh',
              objectFit: 'contain'
            }}
          />
        ) : (
          <canvas
            ref={canvasRef}
            className="object-contain"
            style={isFullscreen ? {
              width: '100%',
              height: '100%',
              objectFit: 'contain'
            } : {
              maxWidth: '100%',
              maxHeight: '60vh',
              objectFit: 'contain'
            }}
          />
        )}

        {/* Default state - not training, not demo, no content */}
        {!isTraining && !isDemoActive && !hasContent && !videoReplay && (
          <div className="absolute inset-0 flex items-center justify-center">
            <div className="text-center">
              <Gamepad2 className="h-16 w-16 text-muted-foreground mx-auto mb-4" />
              <p className="text-lg font-semibold">Ready to Train</p>
              <p className="text-sm text-muted-foreground">
                {selectedEnvironment} • {selectedAlgorithm}
              </p>
            </div>
          </div>
        )}

        {/* Training state - training but not demo and no content */}
        {isTraining && !isDemoActive && !hasContent && (
          <div className="absolute inset-0 flex items-center justify-center">
            <div className="text-center">
              <Bot className="h-16 w-16 text-primary mx-auto mb-4 animate-pulse" />
              <p className="text-lg font-semibold text-primary">Agent Training...</p>
              <p className="text-sm text-muted-foreground">
                Current Reward: {formatReward(currentReward)}
              </p>
            </div>
          </div>
        )}

        
        {/* Fullscreen Button - Always visible in bottom right */}
        <div
          className={`absolute bottom-4 right-4 z-10 transition-opacity duration-200 ${
            isHovering || isFullscreen ? 'opacity-100' : 'opacity-50'
          }`}
        >
          <Button
            variant="outline"
            size="sm"
            onClick={toggleFullscreen}
            className="bg-black/70 text-white border-white/20 hover:bg-black/90 hover:text-white"
            aria-label={isFullscreen ? "Exit fullscreen" : "Enter fullscreen"}
            title={isFullscreen ? "Exit fullscreen" : "Enter fullscreen"}
          >
            {isFullscreen ? (
              <Minimize className="h-4 w-4" />
            ) : (
              <Maximize className="h-4 w-4" />
            )}
          </Button>
        </div>
      </div>

      {/* Demo Info Bar - below canvas, non-occluding */}
      {isDemoActive && (
        <div className="px-4 py-2 bg-muted/30 border-t border-border flex items-center justify-between text-sm">
          <div className="flex items-center space-x-4">
            <span className="flex items-center gap-1">
              {isBuffering ? (
                <Loader2 className="h-3 w-3 animate-spin" />
              ) : isDemoPaused ? (
                <Pause className="h-3 w-3" />
              ) : (
                <Play className="h-3 w-3" />
              )}
              <span className="font-medium">
                Demo {isDemoPaused ? 'Paused' : isBuffering ? 'Loading...' : 'Playing'}
              </span>
            </span>
            <span className="text-muted-foreground">
              Demo run {currentEpisode} • Step {totalSteps > 0 ? `${currentStep}/${totalSteps}` : currentStep}
            </span>
          </div>
          <div className="flex items-center space-x-4">
            <span>Step: <span className="font-mono text-green-400">{currentStepReward.toFixed(2)}</span></span>
            <span>Total: <span className="font-mono text-blue-400">{currentTotalReward.toFixed(2)}</span></span>
          </div>
        </div>
      )}

      {/* Timeline Controls - Show during demo OR after playback completed */}
      {(isDemoActive || hasCompletedPlayback) && (
        <div className="px-4 py-3 bg-muted/30 space-y-2">
          {/* Timeline Slider */}
          <div className="flex items-center space-x-3">
            <span className="text-xs text-muted-foreground min-w-[60px]">
              {totalSteps > 0 ? `${currentStep}/${totalSteps}` : currentStep}
            </span>
            <Slider
              value={[progress]}
              onValueChange={handleTimelineSeek}
              max={100}
              step={0.1}
              className="flex-1"
              disabled={!canSeek}
            />
          </div>

          {/* Playback controls */}
          <div className="flex items-center justify-center space-x-2">
            {/* Pause/Resume button */}
            {onPauseResume && isDemoActive && (
              <Button
                variant="ghost"
                size="sm"
                onClick={onPauseResume}
                className="h-7 text-xs"
                aria-label={isDemoPaused ? "Resume replay" : "Pause replay"}
                title={isDemoPaused ? "Resume" : "Pause"}
              >
                {isDemoPaused ? (
                  <Play className="h-3 w-3" />
                ) : (
                  <Pause className="h-3 w-3" />
                )}
              </Button>
            )}

            {/* Step-by-step controls */}
            {canSeek && (
              <>
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => onSeek && onSeek(Math.max(0, currentStep - 10))}
                  disabled={currentStep <= 0}
                  className="h-7 text-xs"
                  aria-label="Seek back 10 steps"
                >
                  <SkipBack className="h-3 w-3 mr-1" />
                  -10
                </Button>
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => onSeek && onSeek(Math.max(0, currentStep - 1))}
                  disabled={currentStep <= 0}
                  className="h-7 text-xs"
                  aria-label="Seek back 1 step"
                >
                  -1
                </Button>
                <Badge variant="outline" className="mx-2">
                  Step {currentStep}
                </Badge>
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => onSeek && onSeek(Math.min(totalSteps, currentStep + 1))}
                  disabled={currentStep >= totalSteps}
                  className="h-7 text-xs"
                  aria-label="Seek forward 1 step"
                >
                  +1
                </Button>
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => onSeek && onSeek(Math.min(totalSteps, currentStep + 10))}
                  disabled={currentStep >= totalSteps}
                  className="h-7 text-xs"
                  aria-label="Seek forward 10 steps"
                >
                  +10
                  <SkipForward className="h-3 w-3 ml-1" />
                </Button>
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
};

export default VideoPlayer;
