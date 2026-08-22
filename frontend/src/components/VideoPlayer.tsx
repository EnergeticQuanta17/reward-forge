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
      className={`group relative flex flex-col overflow-hidden rounded-xl border border-border/80 bg-zinc-950 text-zinc-100 shadow-xl transition-all duration-200 ${
        isFullscreen ? 'h-screen w-screen' : 'min-h-[380px] w-full md:min-h-[440px]'
      }`}
      onMouseEnter={() => setIsHovering(true)}
      onMouseLeave={() => setIsHovering(false)}
    >
      {/* Background dot grid pattern */}
      <div
        className="pointer-events-none absolute inset-0 bg-[radial-gradient(#3f3f46_1px,transparent_1px)] opacity-20 [background-size:20px_20px]"
        aria-hidden="true"
      />

      {/* Floating Top-Left HUD (Env & Algo & Live Status) */}
      <div className="absolute left-3.5 top-3.5 z-20 flex items-center gap-2 pointer-events-auto">
        <div className="flex items-center gap-2 rounded-lg border border-zinc-700/60 bg-zinc-900/90 px-3 py-1.5 text-xs font-mono shadow-lg backdrop-blur-md">
          <span
            className={`size-2 rounded-full ${
              isTraining && !isDemoPaused
                ? 'bg-emerald-400 animate-pulse'
                : isDemoActive
                ? 'bg-sky-400 animate-pulse'
                : 'bg-zinc-500'
            }`}
          />
          <span className="font-semibold text-zinc-200">{selectedEnvironment || 'Environment'}</span>
          <span className="text-zinc-600">/</span>
          <span className="text-zinc-400">{selectedAlgorithm || 'Agent'}</span>
        </div>
      </div>

      {/* Floating Top-Right HUD (Simulation metrics) */}
      <div className="absolute right-3.5 top-3.5 z-20 flex items-center gap-2 pointer-events-auto">
        {isDemoActive ? (
          <div className="flex items-center gap-2 rounded-lg border border-amber-500/30 bg-zinc-900/90 px-3 py-1.5 text-xs font-mono text-amber-300 shadow-lg backdrop-blur-md">
            <span className="size-1.5 rounded-full bg-amber-400 animate-pulse" />
            <span className="font-medium">Demo Run {currentEpisode}</span>
            <span className="text-zinc-600">|</span>
            <span className="text-zinc-300">Step {totalSteps > 0 ? `${currentStep}/${totalSteps}` : currentStep}</span>
          </div>
        ) : isTraining ? (
          <div className="flex items-center gap-2 rounded-lg border border-emerald-500/30 bg-zinc-900/90 px-3 py-1.5 text-xs font-mono text-emerald-300 shadow-lg backdrop-blur-md">
            <Bot className="size-3.5 text-emerald-400 animate-pulse" />
            <span className="font-medium">Live Ep {currentEpisode}</span>
            <span className="text-zinc-600">|</span>
            <span>Reward: {formatReward(currentReward)}</span>
          </div>
        ) : (
          <div className="hidden sm:flex items-center gap-1.5 rounded-lg border border-zinc-800 bg-zinc-900/80 px-2.5 py-1 text-[11px] font-mono text-zinc-400 shadow-md backdrop-blur-md">
            <span className="size-1.5 rounded-full bg-emerald-500/80" />
            <span>Viewport Standby</span>
          </div>
        )}
      </div>

      {/* Main Canvas / Video Stage */}
      <div className="relative flex flex-1 items-center justify-center overflow-hidden p-2">
        {videoReplay && !Array.isArray(videoReplay) && videoReplay.video_path ? (
          <video
            key={videoReplay.video_path}
            ref={videoRef}
            src={backendAsset(`videos/${videoReplay.video_path.replace(/^\.\//, '')}`)}
            controls
            autoPlay
            className="z-10 rounded-lg object-contain shadow-2xl"
            style={
              isFullscreen
                ? { width: '100%', height: '100%', objectFit: 'contain' }
                : { maxWidth: '100%', maxHeight: '58vh', objectFit: 'contain' }
            }
          />
        ) : (
          <canvas
            ref={canvasRef}
            className="z-10 rounded-lg object-contain shadow-2xl"
            style={
              isFullscreen
                ? { width: '100%', height: '100%', objectFit: 'contain' }
                : { maxWidth: '100%', maxHeight: '58vh', objectFit: 'contain' }
            }
          />
        )}

        {/* Empty State Overlay */}
        {!isTraining && !isDemoActive && !hasContent && !videoReplay && (
          <div className="absolute inset-0 z-0 flex flex-col items-center justify-center p-6 select-none pointer-events-none">
            <div className="relative mb-4 flex items-center justify-center">
              <div className="absolute -inset-3 rounded-2xl bg-gradient-to-r from-primary/30 via-sky-500/20 to-emerald-500/30 opacity-70 blur-xl" />
              <div className="relative flex size-16 items-center justify-center rounded-2xl border border-zinc-700/80 bg-zinc-900 shadow-2xl">
                <Gamepad2 className="size-8 text-primary" />
              </div>
            </div>
            <p className="text-base font-semibold tracking-tight text-zinc-100">Ready to Train</p>
            <p className="mt-1 text-xs text-zinc-400">
              {selectedEnvironment} • {selectedAlgorithm}
            </p>
            <div className="mt-4 flex items-center gap-2">
              <span className="inline-flex items-center gap-1.5 rounded-full border border-zinc-800 bg-zinc-900/80 px-2.5 py-0.5 text-[11px] font-mono text-zinc-400">
                <span className="size-1.5 rounded-full bg-emerald-400" />
                Canvas Ready
              </span>
              <span className="inline-flex items-center rounded-full border border-zinc-800 bg-zinc-900/80 px-2.5 py-0.5 text-[11px] font-mono text-zinc-400">
                60 FPS Engine
              </span>
            </div>
          </div>
        )}

        {/* Training Loading Overlay */}
        {isTraining && !isDemoActive && !hasContent && (
          <div className="absolute inset-0 z-0 flex flex-col items-center justify-center p-6 select-none">
            <div className="relative mb-4 flex items-center justify-center">
              <div className="absolute -inset-3 rounded-2xl bg-primary/40 blur-xl animate-pulse" />
              <div className="relative flex size-16 items-center justify-center rounded-2xl border border-primary/50 bg-zinc-900 shadow-2xl">
                <Bot className="size-8 text-primary animate-pulse" />
              </div>
            </div>
            <p className="text-base font-semibold text-zinc-100">Agent Training in Progress</p>
            <p className="mt-1 text-xs font-mono text-zinc-400">
              Live Reward: <span className="font-semibold text-emerald-400">{formatReward(currentReward)}</span>
            </p>
          </div>
        )}

        {/* Fullscreen Button */}
        <div
          className={`absolute bottom-3.5 right-3.5 z-20 transition-opacity duration-200 ${
            isHovering || isFullscreen ? 'opacity-100' : 'opacity-60'
          }`}
        >
          <Button
            variant="ghost"
            size="icon"
            onClick={toggleFullscreen}
            className="size-8 rounded-lg border border-zinc-700/60 bg-zinc-900/90 text-zinc-300 shadow-lg backdrop-blur-md hover:bg-zinc-800 hover:text-white"
            aria-label={isFullscreen ? "Exit fullscreen" : "Enter fullscreen"}
            title={isFullscreen ? "Exit fullscreen" : "Enter fullscreen"}
          >
            {isFullscreen ? <Minimize className="size-4" /> : <Maximize className="size-4" />}
          </Button>
        </div>
      </div>

      {/* Integrated Demo / Playback Status & Scrubbing Strip */}
      {isDemoActive && (
        <div className="border-t border-zinc-800 bg-zinc-900/95 px-4 py-2.5 text-xs text-zinc-300 backdrop-blur-md">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center space-x-3">
              <span className="inline-flex items-center gap-1.5 font-medium text-zinc-200">
                {isBuffering ? (
                  <Loader2 className="size-3.5 animate-spin text-primary" />
                ) : isDemoPaused ? (
                  <Pause className="size-3.5 text-amber-400" />
                ) : (
                  <Play className="size-3.5 text-sky-400 fill-current" />
                )}
                <span>Demo {isDemoPaused ? 'Paused' : isBuffering ? 'Loading...' : 'Playing'}</span>
              </span>
              <span className="font-mono text-zinc-400">
                Demo run {currentEpisode} • Step {totalSteps > 0 ? `${currentStep}/${totalSteps}` : currentStep}
              </span>
            </div>
            <div className="flex items-center space-x-4 font-mono text-xs">
              <span>Step: <span className="font-semibold text-emerald-400">{currentStepReward.toFixed(2)}</span></span>
              <span className="text-zinc-600">|</span>
              <span>Total: <span className="font-semibold text-sky-400">{currentTotalReward.toFixed(2)}</span></span>
            </div>
          </div>
        </div>
      )}

      {/* Timeline Controls (Show during demo OR after playback completed) */}
      {(isDemoActive || hasCompletedPlayback) && (
        <div className="border-t border-zinc-800/80 bg-zinc-950/90 px-4 py-3 space-y-2 backdrop-blur-md">
          {/* Timeline Slider */}
          <div className="flex items-center space-x-3">
            <span className="min-w-[60px] font-mono text-xs text-zinc-400">
              {totalSteps > 0 ? `${currentStep}/${totalSteps}` : currentStep}
            </span>
            <Slider
              value={[progress]}
              onValueChange={handleTimelineSeek}
              max={100}
              step={0.1}
              className="flex-1 cursor-pointer"
              disabled={!canSeek}
            />
          </div>

          {/* Playback step controls */}
          <div className="flex items-center justify-center space-x-2 pt-1">
            {onPauseResume && isDemoActive && (
              <Button
                variant="ghost"
                size="sm"
                onClick={onPauseResume}
                className="h-7 text-xs text-zinc-300 hover:bg-zinc-800 hover:text-white"
                aria-label={isDemoPaused ? "Resume replay" : "Pause replay"}
                title={isDemoPaused ? "Resume" : "Pause"}
              >
                {isDemoPaused ? (
                  <Play className="size-3.5 mr-1 fill-current" />
                ) : (
                  <Pause className="size-3.5 mr-1" />
                )}
                {isDemoPaused ? "Resume" : "Pause"}
              </Button>
            )}

            {canSeek && (
              <>
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => onSeek && onSeek(Math.max(0, currentStep - 10))}
                  disabled={currentStep <= 0}
                  className="h-7 text-xs text-zinc-300 hover:bg-zinc-800 hover:text-white"
                  aria-label="Seek back 10 steps"
                >
                  <SkipBack className="size-3 mr-1" />
                  -10
                </Button>
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => onSeek && onSeek(Math.max(0, currentStep - 1))}
                  disabled={currentStep <= 0}
                  className="h-7 text-xs text-zinc-300 hover:bg-zinc-800 hover:text-white"
                  aria-label="Seek back 1 step"
                >
                  -1
                </Button>
                <Badge variant="outline" className="mx-2 border-zinc-700 bg-zinc-900 font-mono text-xs text-zinc-200">
                  Step {currentStep}
                </Badge>
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => onSeek && onSeek(Math.min(totalSteps, currentStep + 1))}
                  disabled={currentStep >= totalSteps}
                  className="h-7 text-xs text-zinc-300 hover:bg-zinc-800 hover:text-white"
                  aria-label="Seek forward 1 step"
                >
                  +1
                </Button>
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => onSeek && onSeek(Math.min(totalSteps, currentStep + 10))}
                  disabled={currentStep >= totalSteps}
                  className="h-7 text-xs text-zinc-300 hover:bg-zinc-800 hover:text-white"
                  aria-label="Seek forward 10 steps"
                >
                  +10
                  <SkipForward className="size-3 ml-1" />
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

