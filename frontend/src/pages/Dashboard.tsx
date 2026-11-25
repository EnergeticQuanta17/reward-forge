import type { RunArtifacts } from "./training-studio/run-artifacts";
import { useState, useEffect, useRef, useCallback, lazy, Suspense } from "react";
import { useNavigate, useLocation } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Progress } from "@/components/ui/progress";
import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { Slider } from "@/components/ui/slider";
import { useTrainingState } from "@/context/TrainingContext";
import { useWebSocket } from "@/context/WebSocketContext";
import { useToast } from "@/hooks/use-toast";
import { WebSocketMessage } from "@/types/websocket";
import PerformanceCharts from "@/components/PerformanceCharts";
import {
  getAllDefaultHyperparameters,
  getHyperparameters,
  validateHyperparameter,
  type AlgorithmId
} from "@/utils/algorithmConfig";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import {
  Bot,
  Play,
  Pause,
  Square,
  RotateCcw,
  Settings,
  TrendingUp,
  Target,
  Brain,
  Gamepad2,
  BarChart3,
  Clock,
  Award,
  Activity,
  Trophy,
  Download,
  Upload,
  FastForward,
  Rewind,
  StepForward,
  StepBack,
  Loader2,
  Lightbulb,
  ListOrdered,
  Plus,
  X,
  MoreVertical,
  Trash2
} from "lucide-react";
import CreateJobModal from '@/components/CreateJobModal';
import { CreateJobRequest } from '@/types/job';
import { IS_PUBLIC_MODE } from "@/config/public-mode";
import { PageHeader, StatusBadge, TrainingWorkspace, EnvironmentPluginModal } from "@/components/studio";
import { Sparkles } from "lucide-react";
import { API_BASE } from "@/lib/backend";
import { GpuTelemetryWidget } from "@/components/GpuTelemetry";
import { GpuEnvBadge } from "@/components/GpuEnvBadge";
import { formatInt, formatVram, formatWallClock, useGpuEnv } from "@/lib/gpuEnvs";
import { RunSetup } from "@/pages/training-studio/RunSetup";
import { RunProgress } from "@/pages/training-studio/RunProgress";
import { RunResults } from "@/pages/training-studio/RunResults";
import { EvaluationPlayer } from "@/pages/training-studio/EvaluationPlayer";
import { initialStudioState, isCurrentRunEvent, reduceStudioEvent, selectRunSummary } from "@/pages/training-studio/studio-state";

import { useSetupMode } from "@/pages/training-studio/setup-mode";

const RLCycleGraph = lazy(() => import("@/pages/training-studio/RLCycleGraph").then((module) => ({ default: module.RLCycleGraph })));

const Dashboard = () => {
  const [setupMode] = useSetupMode();
  const navigate = useNavigate();
  const {
    state: trainingState,
    startTraining,
    pauseTraining,
    resumeTraining,
    stopTraining,
    resetTraining,
    updateMetrics,
    resetMetrics,
    selectEnvironment,
    selectAlgorithm,
    setSessionId,
    // Demo controls
    startDemo,
    pauseDemo,
    resumeDemo,
    stopDemo,
    setDemoSpeed,
    updateDemoProgress,
    setSelectedEpisode,
    initializeFromHistory
  } = useTrainingState();

  // Local state for episode controls and settings
  const [numEpisodes, setNumEpisodes] = useState(100);
  const [successThreshold, setSuccessThreshold] = useState<number | null>(null);
  const [studio, setStudio] = useState(initialStudioState);
  const [studioError, setStudioError] = useState<string | null>(null);
  const [runArtifacts, setRunArtifacts] = useState<RunArtifacts | null>(null);
  const [restorableSessionId, setRestorableSessionId] = useState<string | null>(null);
  const [recordedVideo, setRecordedVideo] = useState<string | null>(null);
  const [rolloutOutcome, setRolloutOutcome] = useState<string | undefined>();
  const [rolloutReturn, setRolloutReturn] = useState<number | undefined>();
  const [rolloutRequested, setRolloutRequested] = useState(false);
  const [checkpointId, setCheckpointId] = useState<string | null>(null);
  const [policyCandidateId, setPolicyCandidateId] = useState<string | null>(null);
  const [checkpointStatus, setCheckpointStatus] = useState<"not_saved" | "saving" | "saved" | "failed">("not_saved");
  const [evaluationStatus, setEvaluationStatus] = useState("Not evaluated");
  const completionHandledRef = useRef(false);
  const newRunRequestedRef = useRef(false);
  const [isCreateJobOpen, setIsCreateJobOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [hasCanvasContent, setHasCanvasContent] = useState(false);
  const [currentStepReward, setCurrentStepReward] = useState<number>(0);
  const [currentTotalReward, setCurrentTotalReward] = useState<number>(0);
  const [hasCompletedPlayback, setHasCompletedPlayback] = useState(false);
  const [isLoadingJob, setIsLoadingJob] = useState(false);
  const [jobLoadError, setJobLoadError] = useState<string | null>(null);
  const [performanceTab, setPerformanceTab] = useState("charts");
  const demoTimeoutRef = useRef<NodeJS.Timeout | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Reward policy state
  const [selectedRewardPolicyId, setSelectedRewardPolicyId] = useState<string | null>(null);
  const [selectedRewardPolicyName, setSelectedRewardPolicyName] = useState<string | null>(null);

  // Initialize hyperparameters from config
  const [hyperparameters, setHyperparameters] = useState<Record<string, Record<string, number>>>(
    getAllDefaultHyperparameters()
  );

  const { toast } = useToast();
  const gpuEnv = useGpuEnv(trainingState.selectedEnvironment);
  const [mjxLive, setMjxLive] = useState<{ stepsPerS?: number; step?: number; total?: number } | null>(null);
  // num_envs override for GPU (mjx) runs; null = the env's catalog default.
  const [gpuNumEnvs, setGpuNumEnvs] = useState<number | null>(null);

  const canvasRef = useRef<HTMLCanvasElement>(null);
  const canvasInitializedRef = useRef(false);
  const totalStepsRef = useRef(0);
  // This is updated synchronously while handling demo_started so a first
  // frame sent in the same WebSocket turn is never mistaken for a stale run.
  const activeDemoRunIdRef = useRef<string | null>(null);
  const trainingStateRef = useRef(trainingState);
  const activeTrainingSessionRef = useRef<string | null>(trainingState.sessionId);
  const activeTrainingRunRef = useRef<string | null>(null);
  useEffect(() => {
    trainingStateRef.current = trainingState;
  }, [trainingState]);

  // Helper function to handle demo frames
  const handleDemoFrame = useCallback((data: any) => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Handle base64 encoded image data
    if (data.frame && typeof data.frame === 'string' && data.frame.startsWith('data:image/')) {
      const img = new Image();
      img.onload = () => {
        // First frame: resize canvas to match actual frame dimensions
        if (!canvasInitializedRef.current) {
          canvas.width = img.naturalWidth;
          canvas.height = img.naturalHeight;
          canvasInitializedRef.current = true;
        }

        // Clear canvas and draw the image at full canvas size
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

        // Mark that canvas has content
        setHasCanvasContent(true);
      };
      img.src = data.frame;
    } else {
      // Handle text-based frame data
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      // Draw background
      ctx.fillStyle = '#1a1a1a';
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      // Mark that canvas has content
      setHasCanvasContent(true);

      // Draw text info
      ctx.fillStyle = 'white';
      ctx.font = '16px Arial';
      ctx.textAlign = 'center';

      const centerX = canvas.width / 2;
      const centerY = canvas.height / 2;

      ctx.fillText(`Episode: ${data.episode || 0}`, centerX, centerY - 40);
      ctx.fillText(`Step: ${data.step || 0}`, centerX, centerY - 20);
      ctx.fillText(`Reward: ${(data.reward || 0).toFixed(2)}`, centerX, centerY);
      ctx.fillText(`Total Reward: ${(data.total_reward || 0).toFixed(2)}`, centerX, centerY + 20);

      if (data.done) {
        ctx.fillStyle = 'yellow';
        ctx.fillText('Episode Complete!', centerX, centerY + 50);
      }
    }
  }, []);

  // Function to display outcome on canvas
  const showOutcomeOnCanvas = useCallback((outcome: string, reason: string) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Overlay a semi-transparent background
    ctx.fillStyle = 'rgba(0, 0, 0, 0.6)';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Draw outcome text
    ctx.fillStyle = outcome.toUpperCase().includes('SUCCESS') || outcome.toUpperCase().includes('GOAL') ? '#4ade80' : '#f87171'; // green or red
    ctx.font = 'bold 24px Arial';
    ctx.textAlign = 'center';
    ctx.fillText(outcome, canvas.width / 2, canvas.height / 2 - 20);

    // Draw reason text
    ctx.fillStyle = 'white';
    ctx.font = '16px Arial';
    ctx.fillText(reason, canvas.width / 2, canvas.height / 2 + 20);
  }, []);

  // Function to clear canvas content
  const clearCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    if (canvas) {
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        setHasCanvasContent(false);
      }
    }
    canvasInitializedRef.current = false;
  }, []);

  // Handle WebSocket messages
  const handleWebSocketMessage = useCallback((message: WebSocketMessage) => {

    switch (message.type) {
      case 'session_initialized':
        // --- Reload / reconnect UX -------------------------------------------------
        if (message.data.success) {
          const { session_exists, session_id } = message.data;
          const status = typeof message.data.status === "string" ? message.data.status : message.data.status?.state;
          setRestorableSessionId(session_exists && status !== "inactive" ? session_id : null);
          const activeStatuses = ['training', 'paused', 'initializing'];
          if (session_exists && activeStatuses.includes(status)) {
            // Session is still active — reattach and restore the training view.
            console.log('[Dashboard] Reattaching to active session:', session_id, status);
            setSessionId(session_id);
            activeTrainingSessionRef.current = session_id;
            activeTrainingRunRef.current = message.data.run_id || null;
            if (status === 'training') {
              startTraining();
            } else if (status === 'paused') {
              startTraining();
              pauseTraining();
            }
            setStudio((state) => {
              const reconciled = state.phase === "reconnecting"
                ? reduceStudioEvent(state, { type: "RECONNECTED", reconciled: true })
                : reduceStudioEvent(state, { type: "START_ACCEPTED", sessionId: session_id });
              return status === "paused" ? reduceStudioEvent(reconciled, { type: "PAUSED" }) : reconciled;
            });
            toast({
              title: "Training Session Restored",
              description: `Reconnected to ${status} session.`,
              variant: "default",
            });
          } else {
            if (newRunRequestedRef.current) break;
            // REST recovery restores terminal metrics and artifacts. A reconnect
            // must not masquerade as an explicit request for a new run.
            // Ensure training flags are reset.
            if (trainingState.isTraining) stopTraining();
            if (status === "completed") setStudio((state) => reduceStudioEvent(state, { type: "COMPLETED", sessionId: session_id }));
            else if (status === "failed") setStudio((state) => reduceStudioEvent(state, { type: "FAILED", message: "The restored run failed." }));
            else if (status === "stopped") setStudio((state) => reduceStudioEvent(state, { type: "STOPPED" }));
            else setStudio((state) => state.phase === "reconnecting" ? reduceStudioEvent(state, { type: "STOPPED" }) : state);
          }
        }
        break;

      case 'training_start_success':
        if (!isCurrentRunEvent(activeTrainingSessionRef.current, activeTrainingRunRef.current, message.data)) break;
        activeTrainingSessionRef.current = message.data.session_id || activeTrainingSessionRef.current;
        setRestorableSessionId(message.data.session_id || activeTrainingSessionRef.current);
        activeTrainingRunRef.current = message.data.run_id || activeTrainingRunRef.current;
        setStudio((state) => reduceStudioEvent(state, { type: 'START_ACCEPTED', sessionId: message.data.session_id }));
        if (newRunRequestedRef.current && !completionHandledRef.current) {
          resetMetrics();
          newRunRequestedRef.current = false;
          setRecordedVideo(null);
          setRolloutOutcome(undefined);
          setRolloutReturn(undefined);
          setHasCompletedPlayback(false);
          setCheckpointId(null);
          setCheckpointStatus("not_saved");
          setEvaluationStatus("Not evaluated");
        }
        if (message.data.session_id) {
          setSessionId(message.data.session_id);
        }
        break;

      case 'training_update':
        if (!isCurrentRunEvent(activeTrainingSessionRef.current, activeTrainingRunRef.current, message.data)) break;
        activeTrainingRunRef.current = message.data.run_id || activeTrainingRunRef.current;
        if (newRunRequestedRef.current) {
          resetMetrics();
          newRunRequestedRef.current = false;
          setRecordedVideo(null);
          setRolloutOutcome(undefined);
          setRolloutReturn(undefined);
          setHasCompletedPlayback(false);
          setCheckpointId(null);
          setCheckpointStatus("not_saved");
          setEvaluationStatus("Not evaluated");
        }
        setStudio((state) => state.phase === "starting"
          ? reduceStudioEvent(state, { type: "START_ACCEPTED", sessionId: state.sessionId })
          : state);
        if (message.data.backend === "mjx") {
          setMjxLive({
            stepsPerS: message.data.steps_per_second ?? undefined,
            step: message.data.current_timestep,
            total: message.data.total_timesteps,
          });
        }
        updateMetrics({
          // A training update is also emitted while an episode is running.
          // Only completed episodes belong in the reward series.
          ...(message.data.is_episode_complete ? {
            episode: message.data.episode,
            reward: message.data.current_reward,
          } : {}),
          successRate: (message.data.success_rate || 0),
          loss: message.data.loss,
          trainingTime: message.data.elapsed_time_seconds,
          episodesPerSecondCurrent: message.data.episodes_per_second_current || 0,
          episodesPerSecondAverage: message.data.episodes_per_second_average || 0,
          estimatedTimeRemaining: message.data.estimated_time_remaining_seconds || 0
        });
        break;

      case 'run_artifacts_ready':
        if (!isCurrentRunEvent(activeTrainingSessionRef.current, null, message.data)) break;
        setRunArtifacts(message.data.artifacts);
        if (message.data.artifacts?.video_url) setRecordedVideo(message.data.artifacts.video_url);
        break;

      case 'training_complete':
      case 'training_completed':
        if (!isCurrentRunEvent(activeTrainingSessionRef.current, activeTrainingRunRef.current, message.data)) break;
        if (newRunRequestedRef.current) {
          resetMetrics();
          newRunRequestedRef.current = false;
          setRecordedVideo(null);
          setRolloutOutcome(undefined);
          setRolloutReturn(undefined);
          setHasCompletedPlayback(false);
          setCheckpointId(null);
          setCheckpointStatus("not_saved");
          setEvaluationStatus("Not evaluated");
        }
        if (message.data.artifacts) {
          setRunArtifacts(message.data.artifacts);
          if (message.data.artifacts.video_url) setRecordedVideo(message.data.artifacts.video_url);
        }
        if (completionHandledRef.current) break;
        completionHandledRef.current = true;
        newRunRequestedRef.current = false;
        setStudio((state) => reduceStudioEvent(state, { type: 'COMPLETED', sessionId: message.data.session_id }));
        const finalMetrics = message.data.final_metrics || message.data;
        // NOTE: we intentionally do NOT pass `reward` here.  The completion
        // payload only carries an *average* reward (final_average_reward),
        // not the last episode's actual reward.  Writing it into updateMetrics
        // would overwrite the real last-episode reward and — worse — make the
        // cumulative-reward chart recompute the final point from that average,
        // producing a visible dip at the end of training (the CartPole chart
        // bug).  The per-episode series is already populated by the
        // is_episode_complete training_update messages, so leave it alone.
        updateMetrics({
          episode: finalMetrics.episodes_completed || message.data.total_episodes,
          trainingTime: message.data.total_time || message.data.total_training_time_seconds,
          isComplete: true
        });
        stopTraining();
        break;

      case 'training_paused':
        if (!isCurrentRunEvent(activeTrainingSessionRef.current, activeTrainingRunRef.current, message.data)) break;
        setStudio((state) => reduceStudioEvent(state, { type: 'PAUSED' }));
        // Training state is already updated by button click
        toast({
          title: "Training Paused",
          description: "Training has been successfully paused",
          variant: "default"
        });
        break;

      case 'training_resumed':
        if (!isCurrentRunEvent(activeTrainingSessionRef.current, activeTrainingRunRef.current, message.data)) break;
        setStudio((state) => reduceStudioEvent(state, { type: 'RESUMED' }));
        // Training state is already updated by button click
        toast({
          title: "Training Resumed",
          description: "Training has been successfully resumed",
          variant: "default"
        });
        break;

      case 'training_pause_success':
        if (!isCurrentRunEvent(activeTrainingSessionRef.current, activeTrainingRunRef.current, message.data)) break;
        setStudio((state) => reduceStudioEvent(state, { type: "PAUSED" }));
        break;

      case 'training_resume_success':
        if (!isCurrentRunEvent(activeTrainingSessionRef.current, activeTrainingRunRef.current, message.data)) break;
        setStudio((state) => reduceStudioEvent(state, { type: "RESUMED" }));
        break;
      case 'training_stopped':
        if (!isCurrentRunEvent(activeTrainingSessionRef.current, activeTrainingRunRef.current, message.data)) break;
        setStudio((state) => reduceStudioEvent(state, { type: 'STOPPED' }));
        stopTraining();
        toast({
          title: "Training Stopped",
          description: message.data.reason === 'user_requested'
            ? "Training was stopped"
            : `Training was stopped: ${message.data.reason || 'unknown reason'}`,
          variant: "default"
        });
        break;


      case 'demo_frame':
        // A cancelled replay can finish after the next replay begins.  Its
        // frame must not replace the active run's counters or canvas.
        if (message.data.run_id && message.data.run_id !== activeDemoRunIdRef.current) {
          break;
        }

        const frameStep = message.data.step || 0;

        // The backend only reports a total on the terminal frame of this
        // fresh rollout.  Historical training metadata is provenance, not a
        // valid denominator for the live playback timeline.
        if (typeof message.data.total_steps === 'number' && message.data.total_steps > 0) {
          totalStepsRef.current = message.data.total_steps;
        }

        // Update demo progress
        updateDemoProgress(
          frameStep,
          totalStepsRef.current,
          message.data.run_index || 1
        );

        // Update current reward information from the demo frame
        setCurrentStepReward(message.data.reward || 0);
        setCurrentTotalReward(message.data.total_reward || message.data.cumulative_reward || 0);

        // Reset timeout on each frame
        if (demoTimeoutRef.current) {
          clearTimeout(demoTimeoutRef.current);
          demoTimeoutRef.current = null;
        }

        // Set timeout to reset demo state if no frames for 5 seconds (only when not paused)
        if (!trainingStateRef.current?.demo?.isPaused) {
          demoTimeoutRef.current = setTimeout(() => {
            activeDemoRunIdRef.current = null;
            stopDemo();
          }, 5000); // 5 seconds timeout
        }

        handleDemoFrame(message.data);

        break;

      case 'demo_started':
      case 'demo_start_success':
        setRolloutRequested(true);
        canvasInitializedRef.current = false;
        totalStepsRef.current = 0;
        activeDemoRunIdRef.current = message.data.run_id || null;
        startDemo(
          message.data.selected_episode || 'latest',
          message.data.total_runs || message.data.total_episodes || message.data.episodes || 0,
          0,
          message.data.run_id,
          message.data.source_training_episode,
        );
        setHasCompletedPlayback(false);
        toast({
          title: "Demo Started",
          description: "Replaying trained agent",
          variant: "default"
        });
        break;

      case 'demo_completed':
        if (demoTimeoutRef.current) {
          clearTimeout(demoTimeoutRef.current);
          demoTimeoutRef.current = null;
        }
        // Do not let a late completion from a cancelled demo stop the newer
        // active run.
        if (message.data.run_id && message.data.run_id !== activeDemoRunIdRef.current) {
          break;
        }
        stopDemo(message.data.run_id);
        activeDemoRunIdRef.current = null;
        setHasCompletedPlayback(true);

        // Keep reward display showing final values
        // Don't reset: setCurrentStepReward(0); setCurrentTotalReward(0);

        // Show enhanced completion message with statistics
        const completionData = message.data;
        setRecordedVideo(typeof completionData.video_path === 'string' ? completionData.video_path : null);
        setRolloutOutcome(completionData.outcome || 'Rollout completed');
        setRolloutReturn(typeof completionData.total_reward === 'number' ? completionData.total_reward : undefined);
        let toastTitle = "Demo Completed";
        let toastDescription = `Final reward: ${completionData.total_reward?.toFixed(2) || 'N/A'}`;

        // Local variables for display to allow for overrides
        const displayOutcome = completionData.outcome || 'Demo Finished';
        const displayReason = completionData.outcome_reason || `Final reward: ${completionData.total_reward?.toFixed(2) || 'N/A'}`;

        // Handle outcome for a more descriptive message
        if (displayOutcome) {
          // Trust backend's outcome determination
          if (displayOutcome.toUpperCase().includes('SUCCESS') || displayOutcome.toUpperCase().includes('GOAL')) {
            toastTitle = `✅ Goal Achieved!`;
            toastDescription = displayReason;
          } else {
            toastTitle = `❌ Episode Failed`;
            toastDescription = displayReason;
          }
        }

        if (completionData.training_comparison) {
          const comparison = completionData.training_comparison;
          if (comparison.demo_vs_training_avg !== undefined) {
            const vsTraining = comparison.demo_vs_training_avg > 0 ? 'better' : 'worse';
            toastDescription += ` (${Math.abs(comparison.demo_vs_training_avg).toFixed(1)}% ${vsTraining} than training avg).`;
          }
        }

        toast({
          title: toastTitle,
          description: toastDescription,
          variant: "default"
        });

        // Also display the outcome on the canvas
        showOutcomeOnCanvas(displayOutcome, displayReason);
        break;

      case 'demo_paused':
        if (demoTimeoutRef.current) {
          clearTimeout(demoTimeoutRef.current);
          demoTimeoutRef.current = null;
        }
        pauseDemo();
        toast({
          title: "Demo Paused",
          description: "Demo playback has been paused",
          variant: "default"
        });
        break;

      case 'demo_resumed':
        resumeDemo();
        toast({
          title: "Demo Resumed",
          description: "Demo playback has been resumed",
          variant: "default"
        });
        break;

      case 'demo_stopped':
        if (demoTimeoutRef.current) {
          clearTimeout(demoTimeoutRef.current);
          demoTimeoutRef.current = null;
        }
        activeDemoRunIdRef.current = null;
        stopDemo();
        setRolloutRequested(false);
        setHasCompletedPlayback(false);

        // Reset reward display
        setCurrentStepReward(0);
        setCurrentTotalReward(0);

        toast({
          title: "Demo Stopped",
          description: "Demo playback has been stopped",
          variant: "default"
        });
        break;

      case 'demo_speed_changed':
        setDemoSpeed(message.data.new_speed);
        toast({
          title: "Speed Changed",
          description: `Demo speed set to ${message.data.new_speed}x`,
          variant: "default"
        });
        break;

      case 'model_package_saved':
        // Download the ZIP file
        try {
          const zipData = message.data.zip_data;
          const zipFilename = message.data.zip_filename;

          // Convert base64 to blob
          const byteCharacters = atob(zipData);
          const byteNumbers = new Array(byteCharacters.length);
          for (let i = 0; i < byteCharacters.length; i++) {
            byteNumbers[i] = byteCharacters.charCodeAt(i);
          }
          const byteArray = new Uint8Array(byteNumbers);
          const blob = new Blob([byteArray], { type: 'application/zip' });

          // Create download link
          const url = URL.createObjectURL(blob);
          const a = document.createElement('a');
          a.href = url;
          a.download = zipFilename;
          a.click();
          URL.revokeObjectURL(url);

          toast({
            title: "Model Package Downloaded",
            description: `Complete model package saved as ${zipFilename}`,
            variant: "default"
          });
        } catch (error) {
          toast({
            title: "Download Error",
            description: "Failed to download model package",
            variant: "destructive"
          });
        }
        break;

      case 'model_saved':
        if (message.data.session_id && message.data.session_id !== trainingStateRef.current.sessionId) break;
        if (message.data.checkpoint_id) {
          setCheckpointId(message.data.checkpoint_id);
          setCheckpointStatus("saved");
        } else {
          setCheckpointStatus("failed");
          setStudioError("The backend saved a model file but could not verify a durable checkpoint identity.");
        }
        break;

      case 'model_package_loaded':
        try {
          // Set environment and algorithm from loaded model
          if (message.data.environment) {
            selectEnvironment(message.data.environment);
          }
          if (message.data.algorithm) {
            selectAlgorithm(message.data.algorithm);
          }

          toast({
            title: "Model Package Loaded",
            description: `Successfully loaded ${message.data.model_name || 'model'} for ${message.data.environment || 'environment'}`,
            variant: "default"
          });
        } catch (error) {
          toast({
            title: "Model Load Warning",
            description: "Model loaded but some configuration could not be applied",
            variant: "destructive"
          });
        }
        break;

      case 'model_loaded':
        // Apply loaded model configuration to the UI
        try {
          const config = message.data.config;
          if (config) {
            // Update algorithm and environment selection
            if (config.algorithm) {
              selectAlgorithm(config.algorithm);
            }
            if (config.environment_name) {
              selectEnvironment(config.environment_name);
            }

            // Update hyperparameters if available
            if (config.hyperparameters && config.algorithm) {
              setHyperparameters(prev => ({
                ...prev,
                [config.algorithm]: config.hyperparameters
              }));
            }

            // Update training state with loaded model info
            if (message.data.session_id) {
              setSessionId(message.data.session_id);
              // Set demo episode selection to "demo" for uploaded models
              setSelectedEpisode("demo");
            }

            toast({
              title: "Model Loaded Successfully",
              description: `Loaded ${config.algorithm} model for ${config.environment_name || 'environment'}. You can now click "Replay" to see the model in action!`,
              variant: "default"
            });
          }
        } catch (error) {
          toast({
            title: "Model Load Warning",
            description: "Model loaded but some configuration could not be applied",
            variant: "destructive"
          });
        }
        break;

      case 'training_failed':
        if (!isCurrentRunEvent(activeTrainingSessionRef.current, activeTrainingRunRef.current, message.data)) break;
        // Extract error message and provide better user guidance
        const errorMessage = message.data.error || message.data.message || "Training failed due to a backend error";
        let errorTitle = "Training Failed";
        let errorDescription = errorMessage;

        // Provide specific guidance for common backend errors
        if (errorMessage.includes('Box2D is not installed')) {
          errorTitle = "Backend Dependencies Missing";
          errorDescription = "Box2D is required but not installed on the backend. " +
            "Please contact the administrator to install the missing dependency: " +
            "`pip install swig` followed by `pip install \"gymnasium[box2d]\"`";
        } else if (errorMessage.includes('environment') && errorMessage.includes('not found')) {
          errorTitle = "Environment Not Available";
          errorDescription = "The selected environment is not available on the backend. " +
            "Please try a different environment or contact the administrator.";
        } else if (errorMessage.includes('CUDA') || errorMessage.includes('GPU')) {
          errorTitle = "GPU/CUDA Error";
          errorDescription = "There's an issue with GPU/CUDA setup on the backend. " +
            "Training may still work with CPU. Error: " + errorMessage;
        } else if (errorMessage.includes('memory') || errorMessage.includes('Memory')) {
          errorTitle = "Memory Error";
          errorDescription = "The backend has insufficient memory to run this training. " +
            "Try reducing the batch size or number of episodes. Error: " + errorMessage;
        }

        toast({
          title: errorTitle,
          description: errorDescription,
          variant: "destructive",
          duration: 15000, // Show for 15 seconds for important backend errors
        });
        setStudio((state) => state.phase === "starting"
          ? reduceStudioEvent(state, { type: "START_REJECTED", message: errorDescription })
          : reduceStudioEvent(state, { type: 'FAILED', message: errorDescription }));
        setStudioError(errorDescription);
        stopTraining();
        break;

      case 'error':
        if (message.data.session_id && !isCurrentRunEvent(activeTrainingSessionRef.current, activeTrainingRunRef.current, message.data)) break;
        const errorText = message.data.message || 'An error occurred during training';
        if (errorText.startsWith("Failed to save model:")) {
          setCheckpointStatus("failed");
          setStudioError(errorText);
          toast({ title: "Checkpoint save failed", description: errorText, variant: "destructive" });
          break;
        }
        setStudio((state) => state.phase === "starting"
          ? reduceStudioEvent(state, { type: "START_REJECTED", message: errorText })
          : reduceStudioEvent(state, { type: 'FAILED', message: errorText }));
        setStudioError(errorText);
        toast({
          title: "Training Error",
          description: errorText,
          variant: "destructive"
        });
        break;
    }
  }, [stopDemo, startDemo, pauseDemo, resumeDemo, setDemoSpeed, updateDemoProgress, setSelectedEpisode, updateMetrics, resetMetrics, setSessionId, stopTraining, toast, handleDemoFrame, showOutcomeOnCanvas]);

  const { connectionState, sendMessage, onMessage, offMessage, rotateSessionId } = useWebSocket();

  const location = useLocation();
  const routeParams = new URLSearchParams(location.search);
  const requestedSessionId = routeParams.get("session_id");
  const requestedJobId = routeParams.get("job_id");

  useEffect(() => {
    if (requestedJobId || newRunRequestedRef.current) return;
    // A new WebSocket session has no saved run. Restore only an explicit
    // deep link or a run acknowledged by the backend.
    const sessionId = requestedSessionId || restorableSessionId;
    if (!sessionId) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    const restore = async () => {
      try {
        const response = await fetch(`${API_BASE}/sessions/${encodeURIComponent(sessionId)}`);
        if (!response.ok || cancelled || newRunRequestedRef.current) return;
        const saved = await response.json();
        if (cancelled || newRunRequestedRef.current) return;
        if (saved.state === "completed") {
          activeTrainingSessionRef.current = sessionId;
          setSessionId(sessionId);
          setStudio((state) => reduceStudioEvent(state, { type: "COMPLETED", sessionId }));
          completionHandledRef.current = true;
          if (saved.max_episodes) setNumEpisodes(saved.max_episodes);
          if (saved.metrics_snapshot) {
            const snapshot = saved.metrics_snapshot;
            initializeFromHistory({ restoreSession: saved, historicalMetrics: { episode_data: (snapshot.episode_rewards || []).map((reward: number, index: number) => ({ episode: index + 1, reward, length: snapshot.episode_lengths?.[index] })) } });
            stopDemo();
            updateMetrics({ trainingTime: saved.duration_seconds || 0, isComplete: true });
          }
          setRunArtifacts(saved.artifacts || null);
          if (saved.artifacts?.video_url) setRecordedVideo(saved.artifacts.video_url);
          if (saved.artifacts?.video_status === "pending") timer = setTimeout(restore, 2000);
        } else if (["training", "initializing", "paused"].includes(saved.state)) {
          timer = setTimeout(restore, 2000);
        }
      } catch (error) {
        console.warn("Could not restore saved run", error);
      }
    };
    void restore();
    return () => { cancelled = true; clearTimeout(timer); };
  }, [requestedSessionId, requestedJobId, restorableSessionId, connectionState.isConnected, studio.phase, setSessionId, initializeFromHistory, stopDemo, updateMetrics]);

  // Load selected reward policy from localStorage on mount
  useEffect(() => {
    const storedPolicyId = localStorage.getItem('selected_reward_policy_id');
    if (storedPolicyId && storedPolicyId !== '') {
      setSelectedRewardPolicyId(storedPolicyId);
      const storedPolicyName = localStorage.getItem('selected_reward_policy_name');
      if (storedPolicyName) {
        setSelectedRewardPolicyName(storedPolicyName);
      }
    }
  }, []);

  useEffect(() => {
    const sessionId = requestedSessionId;
    const jobId = requestedJobId;

    // Validate session_id if provided directly (not from job_id)
    if (sessionId && !jobId) {
      const validateSession = async () => {
        try {
          const response = await fetch(`${API_BASE}/sessions/${encodeURIComponent(sessionId)}`);

          if (!response.ok) {
            if (response.status === 404) {
              toast({
                title: "Session Not Found",
                description: `Session ${sessionId} does not exist or has expired.`,
                variant: "destructive"
              });
              // Clear invalid session from URL
              navigate('/dashboard', { replace: true });
              return;
            }
            throw new Error(`Session validation failed: HTTP ${response.status}`);
          }

          const status = await response.json();

          // Session exists, set it
          setSessionId(sessionId);

          toast({
            title: "Session Loaded",
            description: `Connected to session with status: ${status.state || 'active'}`,
            variant: "default"
          });
        } catch (error) {
          const errorMsg = error instanceof Error ? error.message : 'Session validation failed';
          toast({
            title: "Session Validation Error",
            description: errorMsg,
            variant: "destructive"
          });
        }
      };

      validateSession();
    }

    if (jobId) {
      // Fetch job details to get environment and algorithm
      const fetchJobDetails = async () => {
        setIsLoadingJob(true);
        setJobLoadError(null);

        try {
          const response = await fetch(`${API_BASE}/api/jobs/${jobId}`);

          if (!response.ok) {
            throw new Error(`Failed to fetch job: HTTP ${response.status}`);
          }

          const job = await response.json();

          // Validate job data
          if (!job.environment || !job.algorithm) {
            throw new Error('Invalid job data: missing environment or algorithm');
          }

          selectEnvironment(job.environment);
          selectAlgorithm(job.algorithm);

          // Set session ID AFTER environment/algorithm selection to prevent
          // selectEnvironment/selectAlgorithm from wiping it (they reset sessionId
          // to null when the env/algorithm changes).
          if (sessionId) {
            setSessionId(sessionId);
          }

          if (job.status === 'completed') {
          const historyResponse = await fetch(`${API_BASE}/api/jobs/${jobId}/history`);

            if (historyResponse.ok) {
              const history = await historyResponse.json();

              // Validate history data
              if (history && (history.historicalMetrics || history.videoReplay)) {
                initializeFromHistory(history);
                toast({
                  title: "Job Loaded",
                  description: `Loaded completed job: ${job.name}`,
                });
              } else {
                toast({
                  title: "No History Available",
                  description: "This job has no recorded history data.",
                  variant: "destructive"
                });
              }
            } else {
              toast({
                title: "History Load Failed",
                description: "Could not load job history data.",
                variant: "destructive"
              });
            }
          } else {
            toast({
              title: "Job Not Completed",
              description: `Job status: ${job.status}. Only completed jobs have replay data.`,
              variant: "default"
            });
          }

        } catch (error) {
          const errorMsg = error instanceof Error ? error.message : 'Unknown error occurred';
          setJobLoadError(errorMsg);
          toast({
            title: "Failed to Load Job",
            description: errorMsg,
            variant: "destructive"
          });
        } finally {
          setIsLoadingJob(false);
        }
      };

      fetchJobDetails();
    }
  }, [requestedSessionId, requestedJobId, setSessionId, selectEnvironment, selectAlgorithm, initializeFromHistory, toast]);

  // Register message handler
  useEffect(() => {
    onMessage(handleWebSocketMessage);
    return () => {
      offMessage(handleWebSocketMessage);
    };
  }, [onMessage, offMessage, handleWebSocketMessage]);

  // Helper function to check backend connectivity and show error if not connected
  const checkBackendConnection = useCallback(() => {
    if (!connectionState.isConnected) {
      toast({
        title: "Backend is down, fix it",
        description: "Cannot connect to the RL backend server. Please ensure the backend is running.",
        variant: "destructive",
        duration: 5000,
      });
      return false;
    }
    return true;
  }, [connectionState.isConnected, toast]);



  // Cleanup timeout on unmount
  useEffect(() => {
    return () => {
      if (demoTimeoutRef.current) {
        clearTimeout(demoTimeoutRef.current);
      }
      // Ensure demo is stopped when leaving the dashboard
      activeDemoRunIdRef.current = null;
      stopDemo();
    };
  }, [stopDemo]);

  const handleStartTraining = () => {
    const parameters = getHyperparameters(trainingState.selectedAlgorithm as AlgorithmId) ?? {};
    const invalidParameters = Object.entries(parameters).some(([key, config]) => !validateHyperparameter(trainingState.selectedAlgorithm as AlgorithmId, key, hyperparameters[trainingState.selectedAlgorithm]?.[key] ?? config.default).valid);
    if (!Number.isInteger(numEpisodes) || numEpisodes < 1 || numEpisodes > 10000 || (successThreshold !== null && (!Number.isFinite(successThreshold) || successThreshold < 0)) || invalidParameters) {
      setStudioError("Correct the episode budget, success target, and hyperparameters before starting training.");
      return;
    }
    if (["starting", "training", "paused", "reconnecting"].includes(studio.phase) || trainingState.isTraining || trainingState.demo.isDemoActive) return;
    // Check backend connection first
    if (!checkBackendConnection()) {
      return;
    }

    // Reset demo state when starting training
    activeDemoRunIdRef.current = null;
    stopDemo();
    setStudioError(null);
    setRunArtifacts(null);
    setRecordedVideo(null);
    if (studio.phase !== "ready" || trainingState.metrics.episodeRewards.length > 0) newRunRequestedRef.current = true;
    const newSessionId = newRunRequestedRef.current || ["completed", "stopped", "failed"].includes(studio.phase) || !trainingState.sessionId
      ? rotateSessionId()
      : trainingState.sessionId;
    activeTrainingSessionRef.current = newSessionId;
    activeTrainingRunRef.current = null;
    setSessionId(newSessionId);
    setStudio((state) => reduceStudioEvent(state, { type: 'START_REQUESTED', sessionId: newSessionId }));
    completionHandledRef.current = false;

    const message = {
      type: 'start_training',
      timestamp: new Date().toISOString(),
      data: {
        session_id: newSessionId,
        environment: trainingState.selectedEnvironment,
        algorithm: trainingState.selectedAlgorithm,
        episodes: numEpisodes,
        // GPU (mjx) runs use the env's tuned Brax PPO config; only num_envs is overridden here.
        hyperparameters: gpuEnv
          ? { num_envs: gpuNumEnvs ?? gpuEnv.gpu_backend.default_num_envs }
          : hyperparameters[trainingState.selectedAlgorithm as AlgorithmId],
        reward_policy_id: selectedRewardPolicyId || undefined, // Include custom reward policy if selected
        success_threshold: successThreshold ?? undefined,
        auto_demo: false
      }
    };

    const success = sendMessage(message);

    if (success) {
      startTraining();
    } else {
      setStudio((state) => reduceStudioEvent(state, { type: 'START_REJECTED', message: 'The start request could not be sent. Check the backend connection and try again.' }));
      setStudioError('The start request could not be sent. Check the backend connection and try again.');
    }
  };

  useEffect(() => {
    if (!connectionState.isConnected) {
      setStudio((state) => reduceStudioEvent(state, { type: 'DISCONNECTED' }));
      return;
    }
    if (studio.phase === 'reconnecting') {
      setStudio((state) => reduceStudioEvent(state, { type: 'RECONNECTED', reconciled: false }));
    }
  }, [connectionState.isConnected, studio.phase]);

  const runSummary = selectRunSummary(trainingState.metrics.episodeRewards, successThreshold);
  const policyEvaluationSupported = trainingState.selectedEnvironment === "CartPole-v1" && trainingState.selectedAlgorithm === "DQN";
  const handleWatchRollout = () => {
    if (recordedVideo) {
      setRolloutRequested(true);
      return;
    }
    if (!checkBackendConnection() || !trainingState.sessionId) return;
    setRecordedVideo(null);
    setRolloutRequested(true);
    setRolloutOutcome(undefined);
    setRolloutReturn(undefined);
    sendMessage({
      type: 'run_demo',
      timestamp: new Date().toISOString(),
      data: { session_id: trainingState.sessionId, episodes: 1, fps: 10.0 * trainingState.demo.speed, episode_selection: trainingState.demo.selectedEpisode }
    });
  };

  const handleNewRun = () => {
    if (trainingState.demo.isDemoActive && trainingState.sessionId) {
      sendMessage({ type: "stop_demo", timestamp: new Date().toISOString(), data: { session_id: trainingState.sessionId } });
    }
    activeDemoRunIdRef.current = null;
    if (demoTimeoutRef.current) clearTimeout(demoTimeoutRef.current);
    newRunRequestedRef.current = true;
    setStudioError(null);
    setStudio(initialStudioState);
    setRunArtifacts(null);
    setRecordedVideo(null);
    setRolloutRequested(false);
    setPolicyCandidateId(null);
  };

  const handleSaveCheckpoint = () => {
    if (!checkBackendConnection() || !trainingState.sessionId) {
      setCheckpointStatus("failed");
      setStudioError("Save checkpoint requires an active backend session.");
      return;
    }
    setCheckpointId(null);
    setPolicyCandidateId(null);
    setEvaluationStatus("Not evaluated");
    setCheckpointStatus("saving");
    const modelName = `${trainingState.selectedAlgorithm}_${trainingState.selectedEnvironment}_${new Date().toISOString().replace(/[:.]/g, "-")}`;
    const sent = sendMessage({ type: "save_model", timestamp: new Date().toISOString(), data: { session_id: trainingState.sessionId, model_name: modelName } });
    if (!sent) {
      setCheckpointStatus("failed");
      setStudioError("The checkpoint request could not be sent.");
      return;
    }
    window.setTimeout(() => setCheckpointStatus((status) => status === "saving" ? "failed" : status), 20000);
  };

  const handleEvaluateForPolicy = async () => {
    if (!checkpointId) return;
    setEvaluationStatus("Running");
    try {
      const response = await fetch(`${API_BASE}/api/policy-candidates`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ checkpoint_id: checkpointId, seeds: [11, 23, 37, 41, 59], threshold: successThreshold ?? 195, max_steps: 500 }),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || result.message || `Evaluation request failed (${response.status})`);
      setEvaluationStatus(result.status === "eligible" ? "Eligible" : result.status === "failed" ? "Did not pass" : result.status === "inconclusive" ? "Inconclusive" : "Running");
      setPolicyCandidateId(typeof result.id === "string" ? result.id : null);
    } catch (error) {
      setEvaluationStatus("Failed");
      setStudioError(error instanceof Error ? error.message : "Policy evaluation failed.");
    }
  };

  const handleStopTraining = () => {
    // Check backend connection first
    if (!checkBackendConnection()) {
      return;
    }

    setCurrentTotalReward(0);
    clearCanvas();

    if (trainingState.sessionId) {
      const message = {
        type: 'stop_training',
        timestamp: new Date().toISOString(),
        data: {
          session_id: trainingState.sessionId
        }
      };

      const success = sendMessage(message);
      if (success) {
        stopTraining();
      }
    } else {
      stopTraining();
    }
  };

  const handlePauseTraining = () => {
    // Check backend connection first
    if (!checkBackendConnection()) {
      return;
    }

    if (trainingState.sessionId) {
      const message = {
        type: 'pause_training',
        timestamp: new Date().toISOString(),
        data: {
          session_id: trainingState.sessionId
        }
      };

      const success = sendMessage(message);
      if (success) {
        pauseTraining();
      }
    }
  };

  const handleResumeTraining = () => {
    // Check backend connection first
    if (!checkBackendConnection()) {
      return;
    }

    if (trainingState.sessionId) {
      const message = {
        type: 'resume_training',
        timestamp: new Date().toISOString(),
        data: {
          session_id: trainingState.sessionId
        }
      };

      const success = sendMessage(message);
      if (success) {
        resumeTraining();
      }
    }
  };

  const handleResetTraining = () => {
    // If training is active, stop it first
    if (trainingState.isTraining && trainingState.sessionId) {
      // Check backend connection for stopping active training
      if (checkBackendConnection()) {
        const message = {
          type: 'stop_training',
          timestamp: new Date().toISOString(),
          data: {
            session_id: trainingState.sessionId
          }
        };
        sendMessage(message);
      }
    }

    setCurrentTotalReward(0);
    clearCanvas();
    clearCanvas();
    resetTraining();
  };



  // Helper function to safely display reward values
  const formatReward = (reward: number | undefined | null): string => {
    return typeof reward === 'number' ? reward.toFixed(2) : "0.00";
  };

  const formatTime = (seconds: number): string => {
    const minutes = Math.floor(seconds / 60);
    const remainingSeconds = seconds % 60;
    return `${minutes}:${remainingSeconds.toString().padStart(2, '0')}`;
  };

  const handleSaveModel = () => {
    if (trainingState.sessionId) {
      if (!checkBackendConnection()) {
        return;
      }
      const modelName = `${trainingState.selectedAlgorithm}_${trainingState.selectedEnvironment}_${new Date().toISOString().split('T')[0]}`;

      const message = {
        type: 'save_model_package',
        timestamp: new Date().toISOString(),
        data: {
          session_id: trainingState.sessionId,
          model_name: modelName
        }
      };

      const success = sendMessage(message);
      if (success) {
        toast({
          title: "Saving Model Package",
          description: "Creating model package with weights, config, environment info, and training stats...",
          variant: "default"
        });
      }
    } else {
      // Fallback to local save if no backend session
      const modelData = {
        algorithm: trainingState.selectedAlgorithm,
        environment: trainingState.selectedEnvironment,
        metrics: trainingState.metrics,
        hyperparameters: hyperparameters[trainingState.selectedAlgorithm as AlgorithmId],
        timestamp: new Date().toISOString()
      };

      const blob = new Blob([JSON.stringify(modelData, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${trainingState.selectedAlgorithm}_${trainingState.selectedEnvironment}_model.json`;
      a.click();
      URL.revokeObjectURL(url);

      toast({
        title: "Model Saved",
        description: "Model data downloaded locally as JSON file (backend not connected)",
        variant: "default"
      });
    }
  };

  const handleUploadModel = () => {
    fileInputRef.current?.click();
  };

  // Handler for CreateJobModal submission
  const handleCreateJobSubmit = (job: CreateJobRequest) => {
    // If backend connected, send job create message
    if (connectionState.isConnected) {
      const message = {
        type: 'create_job',
        timestamp: new Date().toISOString(),
        data: job
      };

      const success = sendMessage(message);
      if (success) {
        toast({ title: 'Job Submitted', description: `${job.name} has been submitted to the queue.` });
      } else {
        toast({ title: 'Submission Failed', description: 'Failed to send job to backend', variant: 'destructive' });
      }
    } else {
      // Offline fallback: show toast and suggest to use Experiment Queue page
      toast({ title: 'Backend Offline', description: 'Cannot submit job right now — backend is offline. Use the Experiment Queue page to create jobs locally.', variant: 'destructive' });
    }
  };

  const handleFileUpload = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;

    // Validate file type
    if (!file.name.endsWith('.zip')) {
      toast({
        title: "Invalid File Type",
        description: "Please select a ZIP file containing a model package",
        variant: "destructive"
      });
      return;
    }

    // Check backend connection
    if (!checkBackendConnection()) {
      return;
    }

    try {
      // Convert file to base64
      const arrayBuffer = await file.arrayBuffer();
      const uint8Array = new Uint8Array(arrayBuffer);
      // Encode in chunks to avoid call stack overflow on large files
      // (spread operator on large arrays exceeds the max call stack size)
      let binary = '';
      const chunkSize = 8192;
      for (let i = 0; i < uint8Array.length; i += chunkSize) {
        const chunk = uint8Array.subarray(i, i + chunkSize);
        binary += String.fromCharCode.apply(null, Array.from(chunk));
      }
      const base64Data = btoa(binary);

      const message = {
        type: 'load_model_package',
        timestamp: new Date().toISOString(),
        data: {
          filename: file.name,
          zip_data: base64Data
        }
      };

      const success = sendMessage(message);
      if (success) {
        toast({
          title: "Uploading Model",
          description: "Processing model package and loading configuration...",
          variant: "default"
        });
      }
    } catch (error) {
      toast({
        title: "Upload Error",
        description: "Failed to upload model package",
        variant: "destructive"
      });
    }

    // Clear the input
    event.target.value = '';
  };

  const handleSeek = useCallback((step: number) => {
    // Check backend connection first
    if (!checkBackendConnection()) {
      return;
    }

    // Allow seeking if demo is active OR if playback has completed (for scrubbing through cached frames)
    if (trainingState.sessionId && (trainingState.demo.isDemoActive || hasCompletedPlayback)) {
      const message = {
        type: 'seek_to_step',
        timestamp: new Date().toISOString(),
        data: {
          session_id: trainingState.sessionId,
          step: step
        }
      };

      sendMessage(message);
    }
  }, [trainingState.sessionId, trainingState.demo.isDemoActive, hasCompletedPlayback, checkBackendConnection, sendMessage]);

  const handlePauseResume = useCallback(() => {
    // Check backend connection first
    if (!checkBackendConnection()) {
      return;
    }

    if (trainingState.sessionId && trainingState.demo.isDemoActive) {
      if (trainingState.demo.isPaused) {
        // Resume demo
        const message = {
          type: 'resume_demo',
          timestamp: new Date().toISOString(),
          data: { session_id: trainingState.sessionId }
        };
        sendMessage(message);
        resumeDemo();
      } else {
        // Pause demo
        const message = {
          type: 'pause_demo',
          timestamp: new Date().toISOString(),
          data: { session_id: trainingState.sessionId }
        };
        sendMessage(message);
        pauseDemo();
      }
    }
  }, [trainingState.sessionId, trainingState.demo.isDemoActive, trainingState.demo.isPaused, checkBackendConnection, sendMessage, pauseDemo, resumeDemo]);

  const renderAlgorithmHyperparameters = () => {
    if (!trainingState.selectedAlgorithm) return null;

    if (gpuEnv) {
      const wall = formatWallClock(gpuEnv.gpu_backend);
      return (
        <div className="space-y-4" data-testid="gpu-run-settings">
          <div className="flex items-center gap-2">
            <h3 className="font-semibold">PPO on the GPU (mjx)</h3>
            <GpuEnvBadge />
          </div>
          <div className="space-y-3 rounded-lg bg-primary/5 p-4">
            <div>
              <Label className="text-xs">Parallel environments (num_envs)</Label>
              <Input
                type="number"
                min={1}
                step={256}
                value={gpuNumEnvs ?? gpuEnv.gpu_backend.default_num_envs}
                onChange={(e) => {
                  const v = parseInt(e.target.value, 10);
                  if (!isNaN(v) && v > 0) setGpuNumEnvs(v);
                }}
                className="mt-1"
              />
              <p className="mt-1 text-xs text-muted-foreground">
                Default for {gpuEnv.name}: {formatInt(gpuEnv.gpu_backend.default_num_envs)}. More envs use more VRAM ({formatVram(gpuEnv.gpu_backend.vram_estimate_mb)}).
              </p>
            </div>
            <p className="text-xs text-muted-foreground">
              Step budget default: {formatInt(gpuEnv.gpu_backend.default_num_timesteps)} env steps. Expected wall-clock: {wall.text}.
              Other PPO hyperparameters come from the environment's tuned Brax configuration; the algorithm is fixed to PPO.
            </p>
          </div>
        </div>
      );
    }

    const algorithmId = trainingState.selectedAlgorithm as AlgorithmId;
    const paramConfigs = getHyperparameters(algorithmId);

    if (!paramConfigs) return null;

    // Group parameters into regular and full-width
    const regularParams = Object.entries(paramConfigs).filter(([_, config]) => !config.fullWidth);
    const fullWidthParams = Object.entries(paramConfigs).filter(([_, config]) => config.fullWidth);

    return (
      <TooltipProvider>
        <div className="space-y-4">
          <h3 className="font-semibold">{trainingState.selectedAlgorithm} Hyperparameters</h3>

          <div className="p-4 bg-primary/5 rounded-lg space-y-3">
            <div className="grid grid-cols-2 gap-4">
              {regularParams.map(([paramKey, paramConfig]) => (
                <div key={paramKey}>
                  <Tooltip delayDuration={200}>
                    <TooltipTrigger asChild>
                      <Label className={`text-xs ${paramConfig.color}`}>
                        {paramConfig.label}
                      </Label>
                    </TooltipTrigger>
                    <TooltipContent side="top" align="start" className="max-w-xs">
                      <p>{paramConfig.description}</p>
                    </TooltipContent>
                  </Tooltip>
                  <Input
                    type="number"
                    step={paramConfig.step}
                    min={paramConfig.min}
                    max={paramConfig.max}
                    value={hyperparameters[algorithmId]?.[paramKey] ?? paramConfig.default}
                    onChange={(e) => {
                      const value = parseFloat(e.target.value);
                      if (!isNaN(value)) {
                        setHyperparameters(prev => ({
                          ...prev,
                          [algorithmId]: {
                            ...prev[algorithmId],
                            [paramKey]: value
                          }
                        }));
                      }
                    }}
                    className="mt-1"
                  />
                </div>
              ))}
            </div>

            {/* Full-width parameters */}
            {fullWidthParams.length > 0 && (
              <div className="space-y-4">
                {fullWidthParams.map(([paramKey, paramConfig]) => (
                  <div key={paramKey} className="col-span-2">
                    <Tooltip delayDuration={200}>
                      <TooltipTrigger asChild>
                        <Label className={`text-xs ${paramConfig.color}`}>
                          {paramConfig.label}
                        </Label>
                      </TooltipTrigger>
                      <TooltipContent side="top" align="start" className="max-w-xs">
                        <p>{paramConfig.description}</p>
                      </TooltipContent>
                    </Tooltip>
                    <Input
                      type="number"
                      step={paramConfig.step}
                      min={paramConfig.min}
                      max={paramConfig.max}
                      value={hyperparameters[algorithmId]?.[paramKey] ?? paramConfig.default}
                      onChange={(e) => {
                        const value = parseFloat(e.target.value);
                        if (!isNaN(value)) {
                          setHyperparameters(prev => ({
                            ...prev,
                            [algorithmId]: {
                              ...prev[algorithmId],
                              [paramKey]: value
                            }
                          }));
                        }
                      }}
                      className="mt-1"
                    />
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </TooltipProvider>
    );
  };

  return (
    <div className="studio-page">
      <div className="space-y-6">
        <PageHeader
          title="Training Studio"
          description="Configure the run, watch the environment, and inspect learning signals as they arrive."
          meta={
            <>
              <StatusBadge
                status={!connectionState.isConnected ? "offline" : studio.phase === "paused" ? "paused" : studio.phase === "training" || studio.phase === "starting" ? "running" : studio.phase === "completed" ? "completed" : "ready"}
                label={!connectionState.isConnected ? connectionState.isConnecting ? "Connecting" : "Backend offline" : undefined}
              />
              <Badge variant="outline"><Gamepad2 className="mr-1 size-3" />{trainingState.selectedEnvironment}</Badge>
              <Badge variant="outline"><Brain className="mr-1 size-3" />{trainingState.selectedAlgorithm}</Badge>
              {gpuEnv && <GpuEnvBadge />}
              {gpuEnv && (
                <span className="font-mono text-[0.6875rem] text-muted-foreground" data-testid="mjx-live-stats">
                  mjx · {formatInt(gpuNumEnvs ?? gpuEnv.gpu_backend.default_num_envs)} envs
                  {mjxLive?.stepsPerS != null && ` · ${formatInt(mjxLive.stepsPerS)} steps/s`}
                </span>
              )}
              {gpuEnv && <GpuTelemetryWidget active={["starting", "training", "paused"].includes(studio.phase)} />}
              {!IS_PUBLIC_MODE && <span className="font-mono text-[0.6875rem] text-muted-foreground" title="Session id">{trainingState.sessionId ?? "session pending"}</span>}
            </>
          }
        />

        {setupMode === "graph" && <Suspense fallback={<p className="p-6 text-sm text-muted-foreground">Loading the learning loop…</p>}><RLCycleGraph
          episodes={numEpisodes} target={successThreshold} phase={studio.phase}
          connected={connectionState.isConnected}
          hyperparameters={hyperparameters[trainingState.selectedAlgorithm] ?? {}}
          rewardName={selectedRewardPolicyName}
          onRewardApplied={(id, name) => { setSelectedRewardPolicyId(id); setSelectedRewardPolicyName(name); localStorage.setItem("selected_reward_policy_id", id); localStorage.setItem("selected_reward_policy_name", name); }}
          onEpisodesChange={setNumEpisodes} onTargetChange={setSuccessThreshold}
          onParameterChange={(name, value) => setHyperparameters((previous) => ({ ...previous, [trainingState.selectedAlgorithm]: { ...previous[trainingState.selectedAlgorithm], [name]: value } }))}
          onResetParameters={() => setHyperparameters((previous) => ({ ...previous, [trainingState.selectedAlgorithm]: getAllDefaultHyperparameters()[trainingState.selectedAlgorithm] ?? {} }))}
          hasModel={Boolean(recordedVideo) || (runSummary.completedEpisodes > 0 && connectionState.isConnected)} onPreview={() => { handleWatchRollout(); setTimeout(() => document.getElementById("studio-rollout-player")?.scrollIntoView({ behavior: "smooth", block: "start" }), 100); }}
          onStart={handleStartTraining} onOpenRewards={() => navigate("/reward-policy")}
        /></Suspense>}
        {setupMode === "classic" && <>
        <RunSetup
          environment={trainingState.selectedEnvironment}
          algorithm={trainingState.selectedAlgorithm}
          episodes={numEpisodes}
          target={successThreshold}
          phase={studio.phase}
          connected={connectionState.isConnected}
          onEpisodesChange={setNumEpisodes}
          onTargetChange={setSuccessThreshold}
          onStart={handleStartTraining}
          onOpenEnvironment={() => navigate("/environments")}
          onOpenAlgorithm={() => navigate("/algorithms")}
          onOpenAdvanced={() => setSettingsOpen(true)}
          onOpenPolicies={() => navigate("/policies")}
        />
        </>}
        {studioError && <Card role="alert" className="border-destructive/40 bg-destructive/5"><CardContent className="flex flex-wrap items-center justify-between gap-3 p-4"><div><p className="font-medium text-destructive">Run needs attention</p><p className="text-sm text-muted-foreground">{studioError}</p></div><Button variant="outline" onClick={() => { setStudioError(null); if (studio.phase === "failed") setStudio((state) => reduceStudioEvent(state, { type: "STOPPED" })); }}>Dismiss</Button></CardContent></Card>}
        {(studio.phase !== "ready" || runSummary.completedEpisodes > 0) && <RunProgress
          phase={studio.phase}
          summary={runSummary}
          episodeBudget={numEpisodes}
          elapsedSeconds={trainingState.metrics.trainingTime}
          onPause={handlePauseTraining}
          onResume={handleResumeTraining}
          onStop={handleStopTraining}
        />}
        {studio.phase === "completed" && <RunResults
          summary={runSummary}
          artifacts={runArtifacts}
          checkpointStatus={checkpointStatus}
          evaluationStatus={evaluationStatus}
          candidateId={policyCandidateId}
          canEvaluate={Boolean(checkpointId) && policyEvaluationSupported && evaluationStatus === "Not evaluated"}
          policyBlockedReason={!checkpointId ? "Save a durable checkpoint for this run before evaluating it for policy." : !policyEvaluationSupported ? "Policy evaluation currently supports CartPole-v1 with DQN." : evaluationStatus !== "Not evaluated" ? "This checkpoint already has a recorded policy evaluation." : "Policy evaluation runs on the server. Only the recorded evaluation can establish eligibility."}
          onWatchRollout={handleWatchRollout}
          onSaveCheckpoint={handleSaveCheckpoint}
          onEvaluateForPolicy={handleEvaluateForPolicy}
          onStartNewRun={handleNewRun}
        />}

        <details className="studio-panel rounded-xl p-2.5">
          <summary className="cursor-pointer list-none px-1 py-1 text-sm font-medium text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">More tools</summary>
          <div className="mt-2 flex flex-wrap items-center gap-2">
            {/* Past Experiments Button */}
            <Button
              variant="outline"
              size="sm"
              onClick={() => navigate('/past-experiments')}
            >
              <Clock className="h-4 w-4 mr-2" />
              Past Experiments
            </Button>

            {/* Queue Button */}
            <Button
              variant="outline"
              size="sm"
              onClick={() => navigate('/experiment-queue')}
            >
              <ListOrdered className="h-4 w-4 mr-2" />
              Job Queue
            </Button>

            <Button variant="outline" size="sm" onClick={handleResetTraining}>Reset</Button>
            <Button variant="outline" size="sm" onClick={() => setIsCreateJobOpen(true)}>Submit as Job</Button>

            {/* Environment Button */}
            <Button
              variant="outline"
              size="sm"
              onClick={() => navigate("/environments")}
              className="flex items-center space-x-2"
            >
              <Gamepad2 className="h-4 w-4" />
              <span>{trainingState.selectedEnvironment || "Select Environment"}</span>
            </Button>

            {/* Algorithm Button */}
            <Button
              variant="outline"
              size="sm"
              onClick={() => navigate("/algorithms")}
              className="flex items-center space-x-2"
            >
              <Brain className="h-4 w-4" />
              <span>{trainingState.selectedAlgorithm || "Select Algorithm"}</span>
            </Button>

            {/* Settings Dialog */}
            <Dialog open={settingsOpen} onOpenChange={setSettingsOpen}>
              <DialogTrigger asChild>
                <Button variant="outline" size="sm">
                  <Settings className="h-4 w-4 mr-2" />
                  Settings
                </Button>
              </DialogTrigger>
              <DialogContent className="max-w-2xl max-h-[80vh] overflow-y-auto">
                <DialogHeader>
                  <DialogTitle>Training Settings</DialogTitle>
                  <DialogDescription>
                    Configure algorithm hyperparameters for the next training run. Run budget and reward target are set in the setup card.
                  </DialogDescription>
                </DialogHeader>

                <div className="space-y-6">
                  {/* Algorithm-specific Hyperparameters */}
                  {renderAlgorithmHyperparameters()}
                </div>
              </DialogContent>
            </Dialog>

            {/* Reward Policy Button */}
            <TooltipProvider>
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    variant={selectedRewardPolicyId ? "default" : "outline"}
                    size="sm"
                    onClick={() => navigate("/reward-policy")}
                    className="flex items-center space-x-2"
                  >
                    <Target className="h-4 w-4" />
                    <span>{selectedRewardPolicyId ? "Custom Reward" : "Reward Policy"}</span>
                    {selectedRewardPolicyId && (
                      <Badge variant="secondary" className="ml-1 h-4 px-1 text-[0.6875rem]">
                        Active
                      </Badge>
                    )}
                  </Button>
                </TooltipTrigger>
                <TooltipContent>
                  <p>
                    {selectedRewardPolicyId
                      ? `Using custom reward policy: ${selectedRewardPolicyName || 'Unnamed Policy'}`
                      : "Design custom reward function"}
                  </p>
                </TooltipContent>
              </Tooltip>
            </TooltipProvider>

            {/* Environment Plugin Paste Modal */}
            <EnvironmentPluginModal
              trigger={
                <Button variant="outline" size="sm" className="flex items-center space-x-1.5 shadow-sm">
                  <Sparkles className="h-4 w-4" />
                  <span>Paste Env</span>
                </Button>
              }
            />
          </div>
        </details>

        {/* Main Training Area */}
        <TrainingWorkspace className="grid min-w-0 gap-4 lg:grid-cols-[minmax(0,1.55fr)_minmax(300px,0.9fr)]">
          {/* Training Visualization */}
          {(rolloutRequested || trainingState.demo.isDemoActive || hasCompletedPlayback) && <Card id="studio-rollout-player" className="min-w-0 overflow-hidden lg:col-start-2 lg:row-span-2">
            <CardHeader className="pb-3.5">
              <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                <div className="flex items-center gap-2.5">
                  <div className="grid size-8 place-items-center rounded-lg bg-emerald-500/10 text-emerald-600 dark:text-emerald-400">
                    <Target className="h-4 w-4" />
                  </div>
                  <div>
                    <CardTitle className="text-base font-semibold">Rollout viewer</CardTitle>
                    <p className="text-xs text-muted-foreground">Qualitative inspection of one selected episode</p>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  {trainingState.demo.isDemoActive ? (
                    <Badge variant="secondary" className="gap-1.5 border-amber-500/20 bg-amber-500/10 text-xs text-amber-600 dark:text-amber-400">
                      <span className="size-1.5 rounded-full bg-amber-400 animate-pulse" />
                      Demo run {
                        trainingState.demo.currentEpisode || 1
                      }/{
                        trainingState.demo.totalEpisodes || '?'
                      }
                      {trainingState.demo.sourceTrainingEpisode !== undefined && (
                        <span className="ml-1 normal-case">
                          · source episode {trainingState.demo.sourceTrainingEpisode}
                        </span>
                      )}
                    </Badge>
                  ) : <Badge variant="outline" className="text-xs">One episode · qualitative only</Badge>}
                </div>
              </div>
            </CardHeader>
            <CardContent className="space-y-3.5">
              <EvaluationPlayer
                canvasRef={canvasRef}
                active={trainingState.demo.isDemoActive}
                paused={trainingState.demo.isPaused}
                hasFrame={hasCanvasContent}
                sourceEpisode={trainingState.demo.sourceTrainingEpisode}
                runIndex={trainingState.demo.currentEpisode}
                currentStep={trainingState.demo.currentStep}
                totalSteps={trainingState.demo.totalSteps}
                outcome={rolloutOutcome}
                returnValue={rolloutReturn ?? (hasCompletedPlayback ? currentTotalReward : undefined)}
                recordedVideo={recordedVideo}
                speed={trainingState.demo.speed}
                onSpeedChange={(speed) => {
                  setDemoSpeed(speed);
                  if (trainingState.sessionId) sendMessage({ type: "change_demo_speed", timestamp: new Date().toISOString(), data: { session_id: trainingState.sessionId, speed } });
                }}
                onWatch={handleWatchRollout}
                onPauseResume={() => {
                  if (!trainingState.sessionId) return;
                  const type = trainingState.demo.isPaused ? "resume_demo" : "pause_demo";
                  sendMessage({ type, timestamp: new Date().toISOString(), data: { session_id: trainingState.sessionId } });
                  if (trainingState.demo.isPaused) resumeDemo();
                  else pauseDemo();
                }}
                onStop={() => {
                  if (trainingState.sessionId) sendMessage({ type: "stop_demo", timestamp: new Date().toISOString(), data: { session_id: trainingState.sessionId } });
                  activeDemoRunIdRef.current = null;
                  stopDemo();
                  setRolloutRequested(false);
                }}
              />


            </CardContent>
          </Card>}

          {/* Expanded Performance Dashboard */}
          <Card className={!rolloutRequested && !trainingState.demo.isDemoActive && !hasCompletedPlayback ? "lg:col-span-2" : ""}>
            <CardHeader>
              <CardTitle className="flex items-center">
                <BarChart3 className="h-5 w-5 mr-2 text-success" />
                Run telemetry
              </CardTitle>
            </CardHeader>
            <CardContent>
              <Tabs value={performanceTab} onValueChange={setPerformanceTab} className="w-full">
                <TabsList className="mb-5 h-9 bg-muted/70">
                  <TabsTrigger value="metrics">Recorded metrics</TabsTrigger>
                  <TabsTrigger value="charts">Episode reward chart</TabsTrigger>
                </TabsList>

                <TabsContent value="metrics">
                  <div className="grid gap-3 md:grid-cols-3">
                    <div className="rounded-lg border bg-muted/20 p-4">
                      <div className="mb-4 grid size-8 place-items-center rounded-md bg-success/10">
                        <TrendingUp className="size-4 text-success" />
                      </div>
                      <h3 className="font-mono text-xl font-semibold tabular-nums">{runSummary.latestReward === null ? "—" : formatReward(runSummary.latestReward)}</h3>
                      <p className="mt-1 text-xs text-muted-foreground">Latest completed episode reward</p>
                    </div>

                    <div className="rounded-lg border bg-muted/20 p-4">
                      <div className="mb-4 grid size-8 place-items-center rounded-md bg-info/10">
                        <Activity className="size-4 text-info" />
                      </div>
                      <h3 className="font-mono text-xl font-semibold tabular-nums">{runSummary.completedEpisodes}</h3>
                      <p className="mt-1 text-xs text-muted-foreground">Episodes complete</p>
                    </div>

                    <div className="rounded-lg border bg-muted/20 p-4">
                      <div className="mb-4 grid size-8 place-items-center rounded-md bg-warning/10">
                        <Clock className="size-4 text-warning" />
                      </div>
                      <h3 className="font-mono text-xl font-semibold tabular-nums">{Number.isFinite(trainingState.metrics.trainingTime) && trainingState.metrics.trainingTime > 0 ? formatTime(trainingState.metrics.trainingTime) : "—"}</h3>
                      <p className="mt-1 text-xs text-muted-foreground">Elapsed training time</p>
                    </div>
                  </div>

                  {/* Episodes per second and estimated time - only show during training */}
                  {trainingState.isTraining && (
                    <div className="grid md:grid-cols-3 gap-6 mt-6">
                      <div className="text-center">
                        <div className="p-4 bg-purple-500/10 rounded-lg mb-2">
                          <FastForward className="h-8 w-8 text-purple-500 mx-auto" />
                        </div>
                        <h3 className="font-semibold text-lg">{trainingState.metrics.episodesPerSecondCurrent > 0 ? trainingState.metrics.episodesPerSecondCurrent.toFixed(2) : "—"}</h3>
                        <p className="text-sm text-muted-foreground">Eps/Sec (Current)</p>
                      </div>

                      <div className="text-center">
                        <div className="p-4 bg-blue-500/10 rounded-lg mb-2">
                          <BarChart3 className="h-8 w-8 text-blue-500 mx-auto" />
                        </div>
                        <h3 className="font-semibold text-lg">{trainingState.metrics.episodesPerSecondAverage > 0 ? trainingState.metrics.episodesPerSecondAverage.toFixed(2) : "—"}</h3>
                        <p className="text-sm text-muted-foreground">Eps/Sec (Average)</p>
                      </div>

                      <div className="text-center">
                        <div className="p-4 bg-green-500/10 rounded-lg mb-2">
                          <Clock className="h-8 w-8 text-green-500 mx-auto" />
                        </div>
                        <h3 className="font-semibold text-lg">
                          {trainingState.metrics.estimatedTimeRemaining > 0 ? formatTime(trainingState.metrics.estimatedTimeRemaining) : "--"}
                        </h3>
                        <p className="text-sm text-muted-foreground">Est. Time Remaining</p>
                      </div>
                    </div>
                  )}
                </TabsContent>

                <TabsContent value="charts">
                  <PerformanceCharts
                    episodeRewards={trainingState.metrics.episodeRewards}
                    currentEpisode={trainingState.metrics.episode}
                    losses={trainingState.metrics.losses}
                    isTraining={trainingState.isTraining}
                    algorithm={trainingState.selectedAlgorithm}
                    environment={trainingState.selectedEnvironment}
                    cumulativeRewards={trainingState.metrics.cumulativeRewards}
                    movingAverages={trainingState.metrics.movingAverages}
                    epsilonValues={trainingState.metrics.epsilonValues}
                    episodeLengths={trainingState.metrics.episodeLengths}
                  />
                </TabsContent>

              </Tabs>
            </CardContent>
          </Card>

        </TrainingWorkspace>
      </div>

      {/* Create Job Modal (prefill available values when opened) */}
      <CreateJobModal
        open={isCreateJobOpen}
        onClose={() => setIsCreateJobOpen(false)}
        initialValues={{
          environment: trainingState.selectedEnvironment || 'CartPole-v1',
          algorithm: (trainingState.selectedAlgorithm || 'PPO') as any,
          episodes: numEpisodes || 100,
        }}
        onSubmit={(job) => {
          // If user left name blank, fill a default name
          const prefName = job.name || `${job.environment}-${job.algorithm}-${new Date().toISOString().split('T')[0]}`;
          const prefJob: CreateJobRequest = {
            ...job,
            name: prefName,
            environment: job.environment || (trainingState.selectedEnvironment || 'CartPole-v1'),
            algorithm: job.algorithm || (trainingState.selectedAlgorithm || 'PPO'),
            episodes: job.episodes || numEpisodes,
            hyperparameters: job.hyperparameters || undefined,
          };

          handleCreateJobSubmit(prefJob);
          setIsCreateJobOpen(false);
        }}
      />
    </div>
  );
};

export default Dashboard;
