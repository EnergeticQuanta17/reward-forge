import React, { useState, useEffect, useCallback, useRef } from 'react';
import { useSearchParams, useNavigate } from 'react-router-dom';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import { Progress } from '@/components/ui/progress';
import { Switch } from '@/components/ui/switch';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { Skeleton } from '@/components/ui/skeleton';
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/tooltip';
import { Brain, Target, BarChart3, Flame, Eye, EyeOff, ArrowLeft, AlertCircle } from 'lucide-react';
import ExplainableVideoPlayer from '@/components/ExplainableVideoPlayer';
import TimelineScrubber from '@/components/TimelineScrubber';
import EpisodeControls from '@/components/EpisodeControls';
import { useWebSocket } from '@/context/WebSocketContext';
import { useToast } from '@/hooks/use-toast';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';

// Types for API data structure
interface ActionRanking {
  rank: number;
  action: number | number[];
  action_name: string;
  q_value: number;
  confidence: number;
  percentage: number;
}

interface ExplanationData {
  algorithm: string;
  chosen_action: number | number[];
  chosen_action_name: string;
  confidence_score: number;
  top_3_actions: ActionRanking[];
  reasoning: string;
  all_values: number[];
  confidence_heatmap: number[][];
}

// Dynamic observation data - can have any number of observations
interface ObservationData {
  [key: string]: number;
}

// Observation metadata from environment config
interface ObservationMeta {
  index: number;
  name: string;
  description: string;
  range: string;
  unit: string;
  meaning: string;
}

// Observation space configuration from backend
interface ObservationSpaceConfig {
  type: string;
  shape: number[];
  low: number[];
  high: number[];
  dtype: string;
  description: string;
  observations: ObservationMeta[];
}

// Action space configuration from backend
interface ActionSpaceConfig {
  type: string;
  n?: number;
  description: string;
  actions?: Array<{
    id: number;
    name: string;
    description: string;
  }>;
  action_names?: string[];
}

interface TimelineStep {
  step: number;
  observation: ObservationData;
  action: number | number[];
  reward: number;
  explanation?: ExplanationData;
  frame?: string | null;  // Base64 encoded frame data
}

interface EpisodeData {
  episode_id: number;
  total_steps: number;
  total_reward: number;
  total_episodes: number;
  steps: TimelineStep[];
  observation_space?: ObservationSpaceConfig;
  action_space?: ActionSpaceConfig;
}

const ExplainableRL: React.FC = () => {
  const [searchParams] = useSearchParams();
  const navigate = useNavigate();
  const { connectionState, sendMessage, onMessage, offMessage, sessionId: wsSessionId } = useWebSocket();
  const { toast } = useToast();

  const [isLoading, setIsLoading] = useState(true);
  const [showReasoning, setShowReasoning] = useState(true);
  const [episodeSelection, setEpisodeSelection] = useState('best');
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [explanationData, setExplanationData] = useState<ExplanationData | null>(null);
  const [observationData, setObservationData] = useState<ObservationData | null>(null);
  const [hasCanvasContent, setHasCanvasContent] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const canvasInitializedRef = useRef(false);

  // Session and model info.
  // Prefer an explicit session_id from the URL (e.g. Dashboard "Analyze Model",
  // PastExperiments) and fall back to the active WebSocket session so the page
  // also works when reached directly (e.g. from the Landing page feature card).
  const sessionId = searchParams.get('session_id') || wsSessionId;
  const readonly = searchParams.get('readonly') === '1';
  const [modelInfo, setModelInfo] = useState<{ algorithm: string; environment: string } | null>(null);
  const [hasError, setHasError] = useState(false);
  const [errorMessage, setErrorMessage] = useState('');

  // Video and timeline state
  const [isPlaying, setIsPlaying] = useState(false);
  // Ref mirror of isPlaying so the WebSocket message handler (which is memoized
  // and would otherwise capture a stale value) always reads the current state.
  const isPlayingRef = useRef(false);
  useEffect(() => { isPlayingRef.current = isPlaying; }, [isPlaying]);
  const [currentStep, setCurrentStep] = useState(1);
  const [autoSync, setAutoSync] = useState(true);
  const [playbackSpeed, setPlaybackSpeed] = useState('1');
  const [episodeData, setEpisodeData] = useState<EpisodeData | null>(null);
  const [maxAvailableStep, setMaxAvailableStep] = useState<number | null>(null);

  // Check for session_id on mount
  useEffect(() => {
    if (!sessionId) {
      setHasError(true);
      setErrorMessage('No session ID provided. Please train or upload a model first.');
      setIsLoading(false);
    } else {
      // Fetch session status from backend
      fetchSessionStatus();

      // Stop any running demo from dashboard to prevent interference —
      // unless we're in readonly mode (viewing a past experiment).
      if (!readonly && connectionState.isConnected) {
        const message = {
          type: 'stop_demo',
          timestamp: new Date().toISOString(),
          data: {
            session_id: sessionId
          }
        };
        sendMessage(message);
      }
    }
  }, [sessionId, connectionState.isConnected, sendMessage]);

  const fetchSessionStatus = useCallback(() => {
    if (!sessionId || !connectionState.isConnected) return;

    const message = {
      type: 'get_session_status',
      timestamp: new Date().toISOString(),
      data: {
        session_id: sessionId
      }
    };

    sendMessage(message);
  }, [sessionId, connectionState.isConnected, sendMessage]);

  const fetchEpisodeData = useCallback((selection?: string, customEp?: number) => {
    if (!sessionId || !connectionState.isConnected) return;

    setIsLoading(true);

    let episodeSelectionValue: string | number = selection || episodeSelection;

    // Handle custom episode number
    if (episodeSelectionValue === 'custom' && customEp) {
      episodeSelectionValue = customEp;
    }

    const message = {
      type: 'get_explainable_episode_data',
      timestamp: new Date().toISOString(),
      data: {
        session_id: sessionId,
        episode_selection: episodeSelectionValue // Can be 'best', 'worst', 'latest', 'random', or episode number
      }
    };

    sendMessage(message);
  }, [sessionId, connectionState.isConnected, sendMessage, episodeSelection]);

  // Helper function to render demo frames on canvas
  const handleDemoFrame = useCallback((data: any) => {
    const canvas = canvasRef.current;
    if (!canvas) {
      console.warn('[ExplainableRL] Canvas ref not available');
      return;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) {
      console.warn('[ExplainableRL] Canvas context not available');
      return;
    }

    // Handle base64 encoded image data
    if (data.frame && typeof data.frame === 'string' && data.frame.startsWith('data:image/')) {
      console.log('[ExplainableRL] Rendering frame on canvas');
      const img = new Image();

      img.onerror = () => {
        console.error('[ExplainableRL] Failed to load frame image');
      };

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
        console.log('[ExplainableRL] Frame rendered successfully');
      };
      img.src = data.frame;
    } else {
      // Handle text-based frame data or other formats if needed
      // console.warn('[ExplainableRL] Invalid or missing frame data:', data);
    }
  }, []);

  // Handle WebSocket messages
  const handleWebSocketMessage = useCallback((message: any) => {
    console.log('[ExplainableRL] Received message:', message);

    switch (message.type) {
      case 'session_status':
        if (message.data.status) {
          const status = message.data.status;
          setModelInfo({
            algorithm: status.algorithm_name || 'Unknown',
            environment: status.environment_id || 'Unknown'
          });
          setHasError(false);
          // Now fetch episode data
          fetchEpisodeData();
        }
        break;

      case 'explainable_episode_data':
        // Backend will send episode replay data
        if (message.data.episode_data) {
          console.log('[ExplainableRL] Received episode data:', message.data.episode_data);
          console.log(`[ExplainableRL] Episode has ${message.data.episode_data.total_steps} steps`);

          // Reset canvas initialization for new episode frames
          canvasInitializedRef.current = false;

          // Check how many frames are pre-loaded
          const stepsWithFrames = message.data.episode_data.steps.filter((s: any) => s.frame !== null && s.frame !== undefined).length;
          console.log(`[ExplainableRL] ${stepsWithFrames} out of ${message.data.episode_data.steps.length} steps have frames pre-loaded`);

          setEpisodeData(message.data.episode_data);
          setMaxAvailableStep(message.data.episode_data.total_steps); // Set max available step

          // Render the first frame immediately if available
          if (message.data.episode_data.steps.length > 0 && message.data.episode_data.steps[0].frame) {
            console.log('[ExplainableRL] Rendering initial frame');
            handleDemoFrame({ frame: message.data.episode_data.steps[0].frame });
          }

          setIsLoading(false);
          setHasError(false);
          setErrorMessage('');
        } else {
          // This is a recoverable error - don't set hasError, just show loading state ended
          setIsLoading(false);
          setErrorMessage('No episode data received from backend');
        }
        break;

      case 'explainable_action_explanation':
        // Backend will send action explanation for specific step
        if (message.data.explanation) {
          setExplanationData(message.data.explanation);
        }
        if (message.data.observation) {
          setObservationData(message.data.observation);
        }
        break;

      case 'demo_frame':
        // Render the frame when playing through the episode
        // Only render if we are actually playing or expecting frames
        if (isPlayingRef.current) {
          // console.log('[ExplainableRL] Demo frame received:', message.data);
          handleDemoFrame(message.data);
        }
        break;

      case 'step_frame':
        // Render specific step frame (for synchronized scrubbing)
        console.log('[ExplainableRL] Step frame received:', message.data);
        handleDemoFrame(message.data);
        break;

      case 'error':
        // Check if this is a step out of range error
        if (message.data.max_steps) {
          // Update max available step and prevent further increments
          setMaxAvailableStep(message.data.max_steps);

          // Also update episode data total_steps if needed
          if (episodeData && episodeData.total_steps > message.data.max_steps) {
            setEpisodeData({
              ...episodeData,
              total_steps: message.data.max_steps
            });
          }

          toast({
            title: "Reached End of Episode",
            description: `Only ${message.data.max_steps} steps available in this episode.`,
            variant: "default",
          });
        } else {
          // General error handling - don't break the page, just show error message in-page
          setIsLoading(false);
          setErrorMessage(message.data.message || 'An error occurred');
          toast({
            title: "Error",
            description: message.data.message || 'An error occurred',
            variant: "destructive",
          });
        }
        break;
    }
  }, [fetchEpisodeData, toast, handleDemoFrame, episodeData]);

  // Register WebSocket handler
  useEffect(() => {
    onMessage(handleWebSocketMessage);
    return () => {
      offMessage(handleWebSocketMessage);
    };
  }, [onMessage, offMessage, handleWebSocketMessage]);

  // Refetch episode when selection changes
  useEffect(() => {
    if (episodeSelection) {
      fetchEpisodeData(episodeSelection);
    }
  }, [episodeSelection, fetchEpisodeData]);

  // Mock episode data generation (fallback) - removed as real data should come from backend
  const generateMockEpisode = useCallback((episodeId: number, totalEpisodes: number = 1): EpisodeData => {
    // This is a fallback that should rarely be used
    const totalSteps = 500;
    const steps: TimelineStep[] = [];

    for (let i = 1; i <= totalSteps; i++) {
      const step: TimelineStep = {
        step: i,
        observation: {
          obs_0: Math.sin(i * 0.05) * 2,
          obs_1: Math.cos(i * 0.03) * 3
        },
        action: Math.random() > 0.5 ? 1 : 0,
        reward: Math.random() > 0.7 ? (Math.random() > 0.5 ? 10 : -10) : 1
      };
      steps.push(step);
    }

    return {
      episode_id: episodeId,
      total_steps: totalSteps,
      total_reward: steps.reduce((sum, step) => sum + step.reward, 0),
      total_episodes: totalEpisodes,
      steps
    };
  }, []);

  // Request frame for current step from backend
  const requestStepFrame = useCallback((step: number) => {
    if (!sessionId || !connectionState.isConnected || !episodeData) return;

    const message = {
      type: 'get_step_frame',
      timestamp: new Date().toISOString(),
      data: {
        session_id: sessionId,
        episode_id: episodeData.episode_id,
        step: step
      }
    };

    sendMessage(message);
  }, [sessionId, connectionState.isConnected, episodeData, sendMessage]);

  // Update current step explanation and render frame
  useEffect(() => {
    try {
      console.log(`[ExplainableRL] Step changed to ${currentStep}`);
      if (episodeData && episodeData.steps && currentStep <= episodeData.total_steps) {
        const currentStepData = episodeData.steps[currentStep - 1];
        if (!currentStepData) {
          console.warn(`[ExplainableRL] No step data found for step ${currentStep}`);
          return;
        }

        console.log(`[ExplainableRL] Updating observation data for step ${currentStep}`);
        setObservationData(currentStepData.observation);

        // First, try to use the cached frame from episode data
        if (currentStepData.frame) {
          // Frame is already cached in episode data - render it directly
          console.log(`[ExplainableRL] Using cached frame for step ${currentStep}`);
          handleDemoFrame({ frame: currentStepData.frame });
        } else {
          // Fallback: Request the frame for this specific step if not cached
          console.log(`[ExplainableRL] Requesting frame for step ${currentStep} from backend`);
          requestStepFrame(currentStep);
        }

        // Use real explanation from backend if available, otherwise generate mock
        if (currentStepData.explanation && Object.keys(currentStepData.explanation).length > 0) {
          // Backend provided explanation - use it directly
          setExplanationData(currentStepData.explanation);
        } else {
          // Fallback: Generate mock explanation for UI testing
          // Get observation values for reasoning
          const obsValues = Object.values(currentStepData.observation);
          const obsKeys = Object.keys(currentStepData.observation);
          const obsStr = obsKeys.slice(0, 2).map((key, idx) =>
            `${key}=${obsValues[idx]?.toFixed(2)}`
          ).join(', ');

          const mockExplanation: ExplanationData = {
            algorithm: 'DQN',
            chosen_action: currentStepData.action,
            chosen_action_name: `Action ${currentStepData.action}`,
            confidence_score: 0.7 + Math.random() * 0.3,
            top_3_actions: [
              {
                rank: 1,
                action: currentStepData.action,
                action_name: `Action ${currentStepData.action}`,
                q_value: 1.2 + Math.random() * 0.5,
                confidence: 0.6 + Math.random() * 0.4,
                percentage: 60 + Math.floor(Math.random() * 40)
              },
              {
                rank: 2,
                action: typeof currentStepData.action === 'number' ? (currentStepData.action + 1) % 3 : currentStepData.action,
                action_name: `Action ${typeof currentStepData.action === 'number' ? (currentStepData.action + 1) % 3 : currentStepData.action}`,
                q_value: 0.8 + Math.random() * 0.4,
                confidence: 0.2 + Math.random() * 0.3,
                percentage: 20 + Math.floor(Math.random() * 30)
              },
              {
                rank: 3,
                action: typeof currentStepData.action === 'number' ? (currentStepData.action + 2) % 3 : currentStepData.action,
                action_name: `Action ${typeof currentStepData.action === 'number' ? (currentStepData.action + 2) % 3 : currentStepData.action}`,
                q_value: 0.1 + Math.random() * 0.2,
                confidence: 0.05 + Math.random() * 0.1,
                percentage: 5 + Math.floor(Math.random() * 10)
              }
            ],
            reasoning: `Chose 'Action ${currentStepData.action}' at step ${currentStep} based on current state (${obsStr}) to maximize future reward.`,
            all_values: [0.8, 1.2, 0.1],
            confidence_heatmap: Array(4).fill(null).map(() =>
              Array(4).fill(null).map(() => Math.random())
            )
          };

          setExplanationData(mockExplanation);
        }
      }
    } catch (error) {
      console.error('Error updating step explanation:', error);
      // Don't crash the UI, just log the error
    }
  }, [episodeData, currentStep, requestStepFrame, handleDemoFrame]);

  // Auto-play functionality
  useEffect(() => {
    if (isPlaying && episodeData && autoSync) {
      const interval = setInterval(() => {
        setCurrentStep(prev => {
          const maxStep = maxAvailableStep || episodeData.total_steps;
          if (prev >= maxStep) {
            setIsPlaying(false);
            return prev;
          }
          return prev + 1;
        });
      }, 1000 / parseInt(playbackSpeed));

      return () => clearInterval(interval);
    }
  }, [isPlaying, episodeData, autoSync, playbackSpeed, maxAvailableStep]);

  // Event handlers
  const handlePlayPause = () => setIsPlaying(!isPlaying);
  const handleStepChange = (step: number) => setCurrentStep(step);
  const handleSkipToStart = () => setCurrentStep(1);
  const handleSkipToEnd = () => {
    const maxStep = maxAvailableStep || (episodeData?.total_steps);
    if (maxStep) setCurrentStep(maxStep);
  };
  const handleStepBack = () => setCurrentStep(prev => Math.max(1, prev - 1));
  const handleStepForward = () => setCurrentStep(prev => {
    const maxStep = maxAvailableStep || (episodeData?.total_steps);
    return maxStep ? Math.min(maxStep, prev + 1) : prev;
  });
  const handleStepBack10 = () => setCurrentStep(prev => Math.max(1, prev - 10));
  const handleStepForward10 = () => setCurrentStep(prev => {
    const maxStep = maxAvailableStep || (episodeData?.total_steps);
    return maxStep ? Math.min(maxStep, prev + 10) : prev;
  });

  const getValueColor = (value: number, range: [number, number]) => {
    const normalized = (value - range[0]) / (range[1] - range[0]);
    if (normalized > 0.7) return 'text-destructive';
    if (normalized > 0.3) return 'text-primary';
    return 'text-green-600';
  };

  const getRankEmoji = (rank: number) => {
    switch (rank) {
      case 1: return '🥇';
      case 2: return '🥈';
      case 3: return '🥉';
      default: return '📍';
    }
  };

  const HeatmapCell: React.FC<{ value: number; x: number; y: number }> = ({ value, x, y }) => (
    <Tooltip>
      <TooltipTrigger asChild>
        <div
          className="w-8 h-8 rounded cursor-pointer transition-all hover:scale-110"
          style={{
            backgroundColor: `hsl(${value * 120}, 70%, ${50 + value * 20}%)`
          }}
        />
      </TooltipTrigger>
      <TooltipContent>
        <p>Position ({x}, {y}): {(value * 100).toFixed(1)}% confidence</p>
      </TooltipContent>
    </Tooltip>
  );

  // Critical error state (no session ID)
  if (hasError) {
    return (
      <TooltipProvider>
        <div className="min-h-screen bg-background p-4 md:p-6">
          <div className="max-w-7xl mx-auto space-y-6">
            <div className="flex items-center justify-between mb-4">
              <Button
                variant="outline"
                onClick={() => navigate('/dashboard')}
                className="flex items-center gap-2"
              >
                <ArrowLeft className="w-4 h-4" />
                Back to Dashboard
              </Button>
            </div>

            <Alert variant="destructive">
              <AlertCircle className="h-4 w-4" />
              <AlertTitle>Error</AlertTitle>
              <AlertDescription>{errorMessage}</AlertDescription>
            </Alert>

            <div className="text-center py-8">
              <p className="text-muted-foreground">
                Please return to the dashboard and train or upload a model first.
              </p>
            </div>
          </div>
        </div>
      </TooltipProvider>
    );
  }

  // Loading state (only show skeleton when initially loading)
  if (isLoading && !episodeData && !errorMessage) {
    return (
      <TooltipProvider>
        <div className="min-h-screen bg-background p-4 md:p-6">
          <div className="max-w-7xl mx-auto space-y-6">
            <div className="flex items-center justify-between mb-4">
              <Button
                variant="outline"
                onClick={() => navigate('/dashboard')}
                className="flex items-center gap-2"
              >
                <ArrowLeft className="w-4 h-4" />
                Back to Dashboard
              </Button>
            </div>

            <div className="text-center space-y-2">
              <h1 className="text-4xl font-bold text-violet-600 flex items-center justify-center gap-2">
                <Brain className="w-8 h-8" />
                Explainable RL - AI Decision Analysis
              </h1>
              <p className="text-muted-foreground text-lg">
                Understanding AI decision-making through interactive timeline analysis
              </p>
            </div>
            <div className="text-center py-8">
              <Skeleton className="h-64 w-full" />
              <p className="text-muted-foreground mt-4">Loading episode data...</p>
            </div>
          </div>
        </div>
      </TooltipProvider>
    );
  }

  return (
    <TooltipProvider>
      <div className="min-h-screen bg-background p-4 md:p-6">
        <div className="max-w-7xl mx-auto space-y-6">
          {/* Header with Back Button */}
          <div className="flex items-center justify-between mb-4">
            <Button
              variant="outline"
              onClick={() => navigate('/dashboard')}
              className="flex items-center gap-2"
            >
              <ArrowLeft className="w-4 h-4" />
              Back to Dashboard
            </Button>
            {modelInfo && (
              <div className="flex items-center gap-2">
                <Badge variant="secondary">{modelInfo.algorithm}</Badge>
                <Badge variant="outline">{modelInfo.environment}</Badge>
              </div>
            )}
          </div>

          {/* Header */}
          <div className="text-center space-y-2">
            <h1 className="text-4xl font-bold text-violet-600 flex items-center justify-center gap-2">
              <Brain className="w-8 h-8" />
              Explainable RL - AI Decision Analysis
            </h1>
            <p className="text-muted-foreground text-lg">
              Understanding AI decision-making through interactive timeline analysis
            </p>
            {sessionId && (
              <p className="text-xs text-muted-foreground">Session: {sessionId}</p>
            )}
          </div>

          {/* Error Alert - shown within page when there's an error but page should stay functional */}
          {errorMessage && (
            <Alert variant="destructive">
              <AlertCircle className="h-4 w-4" />
              <AlertTitle>Error</AlertTitle>
              <AlertDescription>{errorMessage}</AlertDescription>
            </Alert>
          )}

          {/* Show message when no episode data is available */}
          {!episodeData && !isLoading && (
            <Card className="border-yellow-200 bg-yellow-50 dark:bg-yellow-950/20 dark:border-yellow-800">
              <CardContent className="pt-6">
                <div className="text-center space-y-4">
                  <AlertCircle className="w-12 h-12 mx-auto text-yellow-600" />
                  <div>
                    <h3 className="text-lg font-semibold mb-2">No Episode Data Available</h3>
                    <p className="text-muted-foreground">
                      Please train a model first or make sure your training session has completed at least one episode.
                    </p>
                  </div>
                  <Button
                    onClick={() => navigate('/dashboard')}
                    variant="default"
                  >
                    Return to Dashboard
                  </Button>
                </div>
              </CardContent>
            </Card>
          )}

          {/* Only show controls and content when episode data is available */}
          {episodeData && (
            <>
              {/* Enhanced Control Panel */}
              <EpisodeControls
                isPlaying={isPlaying}
                showReasoning={showReasoning}
                episodeSelection={episodeSelection}
                autoSync={autoSync}
                playbackSpeed={playbackSpeed}
                currentEpisode={episodeData.episode_id}
                totalEpisodes={episodeData.total_episodes}
                onPlayPause={handlePlayPause}
                onShowReasoningChange={setShowReasoning}
                onEpisodeSelectionChange={setEpisodeSelection}
                onAutoSyncChange={setAutoSync}
                onPlaybackSpeedChange={setPlaybackSpeed}
              />

              {/* Two Column Layout */}
              <div className="grid lg:grid-cols-2 gap-6">
                {/* Left Column - Video and Timeline */}
                <div className="space-y-6">
                  <ExplainableVideoPlayer
                    currentStep={currentStep}
                    totalSteps={episodeData.total_steps}
                    currentScore={Math.floor(episodeData.steps.slice(0, currentStep).reduce((sum, step) => sum + step.reward, 0))}
                    episodeNumber={episodeData.episode_id}
                    currentReward={episodeData.steps[currentStep - 1]?.reward || 0}
                    canvasRef={canvasRef}
                    hasCanvasContent={hasCanvasContent}
                  />

                  <TimelineScrubber
                    currentStep={currentStep}
                    totalSteps={episodeData.total_steps}
                    isPlaying={isPlaying}
                    timelineSteps={episodeData.steps}
                    onStepChange={handleStepChange}
                    onPlayPause={handlePlayPause}
                    onSkipToStart={handleSkipToStart}
                    onSkipToEnd={handleSkipToEnd}
                    onStepBack={handleStepBack}
                    onStepForward={handleStepForward}
                    onStepBack10={handleStepBack10}
                    onStepForward10={handleStepForward10}
                  />
                </div>

                {/* Right Column - Observations and Decisions */}
                <div className="space-y-6">
                  {/* Current State */}
                  <Card>
                    <CardHeader>
                      <Tooltip delayDuration={200}>
                        <TooltipTrigger asChild>
                          <CardTitle className="flex items-center gap-2">
                            <Eye className="w-5 h-5" />
                            What the Agent Sees (Step {currentStep})
                          </CardTitle>
                        </TooltipTrigger>
                        <TooltipContent side="bottom" align="start" className="max-w-xs">
                          <p>These are the raw sensor inputs and measurements the agent receives from the environment, used to make decisions.</p>
                        </TooltipContent>
                      </Tooltip>
                      <CardDescription>
                        Current observation values from the environment
                      </CardDescription>
                    </CardHeader>
                    <CardContent className="space-y-4">
                      {isLoading ? (
                        <div className="space-y-3">
                          {[1, 2, 3, 4].map((i) => (
                            <div key={i} className="space-y-2">
                              <Skeleton className="h-4 w-32" />
                              <Skeleton className="h-2 w-full" />
                            </div>
                          ))}
                        </div>
                      ) : observationData && episodeData?.observation_space ? (
                        <div className="space-y-4">
                          {episodeData.observation_space.observations.map((obsMeta, idx) => {
                            // Get observation value by key (e.g., 'cart_position', 'obs_0', etc.)
                            const obsKeys = Object.keys(observationData);
                            const obsKey = obsKeys[idx] || `obs_${idx}`;
                            const value = observationData[obsKey] ?? 0;

                            // Parse range from config with null safety
                            const low = episodeData.observation_space?.low?.[idx] ?? -Infinity;
                            const high = episodeData.observation_space?.high?.[idx] ?? Infinity;

                            // Calculate progress percentage for the progress bar
                            // Handle infinite bounds
                            const isInfiniteLow = !isFinite(low);
                            const isInfiniteHigh = !isFinite(high);
                            let progressValue = 50; // Default to middle

                            if (!isInfiniteLow && !isInfiniteHigh) {
                              // Both bounds are finite
                              const range = high - low;
                              progressValue = ((value - low) / range) * 100;
                            } else if (!isInfiniteLow && isInfiniteHigh) {
                              // Only high is infinite (e.g., velocity)
                              // Show progress relative to a reasonable scale
                              progressValue = Math.min(Math.abs(value - low) / Math.max(Math.abs(high - low), 1) * 100, 100);
                            } else if (isInfiniteLow && !isInfiniteHigh) {
                              // Only low is infinite
                              progressValue = Math.min(Math.abs(value - high) / Math.max(Math.abs(high - low), 1) * 100, 100);
                            } else {
                              // Both infinite - use absolute value with clamping
                              progressValue = Math.min(Math.abs(value) * 10, 100);
                            }

                            return (
                              <div key={idx}>
                                <div className="flex justify-between items-center mb-1">
                                  <span className="text-sm font-medium">{obsMeta.name}</span>
                                  <span className={`text-sm font-mono transition-colors ${getValueColor(value, [low, high])}`}>
                                    {value.toFixed(2)}
                                  </span>
                                </div>
                                <Progress value={Math.max(0, Math.min(100, progressValue))} className="h-2" />
                                <span className="text-xs text-muted-foreground">Range: {obsMeta.range}</span>
                              </div>
                            );
                          })}
                        </div>
                      ) : (
                        <div className="text-center py-8 text-muted-foreground">
                          Load a trained model to see observation data
                        </div>
                      )}
                    </CardContent>
                  </Card>

                  {/* Decision Explanation */}
                  <Card>
                    <CardHeader>
                      <CardTitle className="flex items-center gap-2">
                        <Brain className="w-5 h-5" />
                        Why the Agent Chose This Action (Step {currentStep})
                      </CardTitle>
                      <CardDescription>
                        Decision-making process and confidence analysis
                      </CardDescription>
                    </CardHeader>
                    <CardContent className="space-y-6">
                      {isLoading ? (
                        <div className="space-y-4">
                          <Skeleton className="h-8 w-48" />
                          <Skeleton className="h-4 w-full" />
                          <Skeleton className="h-32 w-full" />
                        </div>
                      ) : explanationData ? (
                        <>
                          {/* Algorithm Badge and Reward */}
                          <div className="flex justify-between items-center">
                            <Tooltip delayDuration={200}>
                              <TooltipTrigger asChild>
                                <Badge variant="secondary" className="text-sm">
                                  Algorithm: {explanationData.algorithm}
                                </Badge>
                              </TooltipTrigger>
                              <TooltipContent side="bottom" align="start" className="max-w-xs">
                                <p>
                                  {explanationData.algorithm === 'DQN' && 'Deep Q-Network: Learns optimal actions by estimating Q-values (expected future rewards) for each action.'}
                                  {explanationData.algorithm === 'PPO' && 'Proximal Policy Optimization: Learns policies while limiting how much they can change, ensuring stable training.'}
                                  {explanationData.algorithm === 'A2C' && 'Advantage Actor-Critic: Learns both which actions to take (actor) and how good states are (critic).'}
                                  {explanationData.algorithm === 'SAC' && 'Soft Actor-Critic: Balances maximizing rewards with maintaining exploration through entropy.'}
                                </p>
                              </TooltipContent>
                            </Tooltip>
                            <Tooltip delayDuration={200}>
                              <TooltipTrigger asChild>
                                <Badge
                                  variant={episodeData.steps[currentStep - 1]?.reward > 0 ? "default" : "destructive"}
                                  className="text-sm"
                                >
                                  Reward: {episodeData.steps[currentStep - 1]?.reward > 0 ? '+' : ''}{episodeData.steps[currentStep - 1]?.reward}
                                </Badge>
                              </TooltipTrigger>
                              <TooltipContent side="bottom" align="end" className="max-w-xs">
                                <p>Immediate feedback from the environment. Positive rewards encourage this action, negative rewards discourage it.</p>
                              </TooltipContent>
                            </Tooltip>
                          </div>

                          {/* Chosen Action */}
                          <div className="text-center p-4 bg-primary/10 rounded-lg border transition-all">
                            <div className="text-sm text-muted-foreground mb-1">CHOSEN ACTION</div>
                            <div className="mb-2">
                              {explanationData && episodeData?.action_space && Array.isArray(explanationData.chosen_action) && episodeData.action_space.type !== 'Discrete' ? (
                                <div className="text-sm space-y-1">
                                  {(explanationData.chosen_action as number[]).map((val, idx) => (
                                    <div key={idx} className="flex justify-between items-center max-w-xs mx-auto">
                                      <span className="font-medium text-muted-foreground mr-2">
                                        {episodeData.action_space?.action_names?.[idx] || `Value ${idx + 1}`}
                                      </span>
                                      <span className="font-mono text-primary">{val.toFixed(4)}</span>
                                    </div>
                                  ))}
                                </div>
                              ) : (
                                <div className="text-2xl font-bold text-primary">
                                  {explanationData.chosen_action_name}
                                </div>
                              )}
                            </div>
                            <div className="flex items-center justify-center gap-2">
                              <Tooltip delayDuration={200}>
                                <TooltipTrigger asChild>
                                  <span className="text-sm underline decoration-dotted">Confidence:</span>
                                </TooltipTrigger>
                                <TooltipContent side="bottom" className="max-w-xs">
                                  <p>How certain the agent is about this action choice. Higher confidence = agent strongly believes this is the best action.</p>
                                </TooltipContent>
                              </Tooltip>
                              <span className="font-bold text-lg">
                                {(explanationData.confidence_score * 100).toFixed(0)}%
                              </span>
                              <div className="w-24">
                                <Progress
                                  value={explanationData.confidence_score * 100}
                                  className="h-2"
                                />
                              </div>
                            </div>
                          </div>

                          {/* Reasoning */}
                          {showReasoning && (
                            <div className="p-4 bg-muted/50 rounded-lg transition-all">
                              <h4 className="font-semibold mb-2 flex items-center gap-2">
                                <Target className="w-4 h-4" />
                                Reasoning
                              </h4>
                              <p className="text-sm text-muted-foreground">
                                {explanationData.reasoning}
                              </p>
                            </div>
                          )}

                          {/* Top 3 Actions */}
                          <div>
                            <Tooltip delayDuration={200}>
                              <TooltipTrigger asChild>
                                <h4 className="font-semibold mb-3 flex items-center gap-2">
                                  <BarChart3 className="w-4 h-4" />
                                  Action Preferences (Top 3)
                                </h4>
                              </TooltipTrigger>
                              <TooltipContent side="bottom" align="start" className="max-w-xs">
                                <p>Shows the top 3 actions the agent considered, ranked by their estimated value. The agent chose the highest-ranked action.</p>
                              </TooltipContent>
                            </Tooltip>
                            <div className="space-y-3">
                              {explanationData.top_3_actions.map((action) => (
                                <div key={action.rank} className="flex items-center gap-3 p-3 bg-card rounded-lg border transition-all hover:bg-muted/20">
                                  <span className="text-xl">{getRankEmoji(action.rank)}</span>
                                  <div className="flex-1">
                                    <div className="flex justify-between items-start mb-1">
                                      <div className="flex-1">
                                        {Array.isArray(action.action) && episodeData?.action_space?.type !== 'Discrete' ? (
                                          <div className="text-xs space-y-1">
                                            {(action.action as number[]).map((val, idx) => (
                                              <div key={idx} className="flex justify-between items-center">
                                                <span className="font-medium text-muted-foreground mr-2">
                                                  {episodeData.action_space?.action_names?.[idx] || `Value ${idx + 1}`}
                                                </span>
                                                <span className="font-mono">{val.toFixed(4)}</span>
                                              </div>
                                            ))}
                                          </div>
                                        ) : (
                                          <span className="font-medium">{action.action_name}</span>
                                        )}
                                      </div>
                                      <Tooltip delayDuration={200}>
                                        <TooltipTrigger asChild>
                                          <span className="text-sm text-muted-foreground underline decoration-dotted ml-4">
                                            Q-Value: {action.q_value.toFixed(2)}
                                          </span>
                                        </TooltipTrigger>
                                        <TooltipContent side="left" align="end" className="max-w-xs">
                                          <p>Q-Value represents the expected total reward if this action is taken. Higher values indicate better expected outcomes.</p>
                                        </TooltipContent>
                                      </Tooltip>
                                    </div>
                                    <div className="flex items-center gap-2">
                                      <div className="flex-1">
                                        <Progress
                                          value={action.percentage}
                                          className="h-2"
                                        />
                                      </div>
                                      <span className="text-sm font-medium min-w-12">
                                        {action.percentage}%
                                      </span>
                                    </div>
                                  </div>
                                </div>
                              ))}
                            </div>
                          </div>
                        </>
                      ) : (
                        <div className="text-center py-8 text-muted-foreground">
                          Load a trained model to see AI decision explanations
                        </div>
                      )}
                    </CardContent>
                  </Card>
                </div>
              </div>

              {/* Decision Confidence Heatmap */}
              <Card>
                <CardHeader>
                  <CardTitle className="flex items-center justify-between">
                    <Tooltip delayDuration={200}>
                      <TooltipTrigger asChild>
                        <div className="flex items-center gap-2">
                          <Flame className="w-5 h-5" />
                          Decision Confidence Heatmap
                        </div>
                      </TooltipTrigger>
                      <TooltipContent side="bottom" align="start" className="max-w-xs">
                        <p>Visual representation of the agent's confidence in different regions. Warmer colors (green) = higher confidence, cooler colors (red) = lower confidence.</p>
                      </TooltipContent>
                    </Tooltip>
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={() => setShowHeatmap(!showHeatmap)}
                      className="flex items-center gap-2"
                    >
                      {showHeatmap ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                      {showHeatmap ? 'Hide' : 'Show'} Heatmap
                    </Button>
                  </CardTitle>
                  <CardDescription>
                    Agent's confidence levels across the observation space
                  </CardDescription>
                </CardHeader>
                {showHeatmap && (
                  <CardContent>
                    {isLoading ? (
                      <Skeleton className="h-64 w-full" />
                    ) : explanationData ? (
                      <div className="space-y-4">
                        <div className="grid grid-cols-4 gap-2 justify-center max-w-sm mx-auto">
                          {explanationData.confidence_heatmap.map((row, y) =>
                            row.map((value, x) => (
                              <HeatmapCell
                                key={`${x}-${y}`}
                                value={value}
                                x={x}
                                y={y}
                              />
                            ))
                          )}
                        </div>

                        {/* Legend */}
                        <div className="flex items-center justify-center gap-4 text-sm">
                          <div className="flex items-center gap-2">
                            <div className="w-4 h-4 bg-red-500 rounded"></div>
                            <span>Low Confidence</span>
                          </div>
                          <div className="flex items-center gap-2">
                            <div className="w-4 h-4 bg-yellow-500 rounded"></div>
                            <span>Moderate</span>
                          </div>
                          <div className="flex items-center gap-2">
                            <div className="w-4 h-4 bg-green-500 rounded"></div>
                            <span>High Confidence</span>
                          </div>
                        </div>
                      </div>
                    ) : (
                      <div className="text-center py-8 text-muted-foreground">
                        Load a trained model to see confidence heatmap
                      </div>
                    )}
                  </CardContent>
                )}
              </Card>

              {/* Tips Section */}
              <Card className="bg-blue-50 dark:bg-blue-950/20 border-blue-200 dark:border-blue-800">
                <CardContent className="pt-6">
                  <div className="space-y-2">
                    <div className="flex items-center gap-2 text-blue-700 dark:text-blue-300">
                      <span>💡</span>
                      <span className="text-sm">
                        <strong>Tip:</strong> Higher Q-values indicate actions the agent believes will lead to better outcomes
                      </span>
                    </div>
                    <div className="flex items-center gap-2 text-blue-700 dark:text-blue-300">
                      <span>⚖️</span>
                      <span className="text-sm">
                        <strong>Balance:</strong> Watch for consistent action preferences to understand your agent's strategy
                      </span>
                    </div>
                    <div className="flex items-center gap-2 text-blue-700 dark:text-blue-300">
                      <span>🔄</span>
                      <span className="text-sm">
                        <strong>Analysis:</strong> Use the pause feature to examine specific decision moments in detail
                      </span>
                    </div>
                  </div>
                </CardContent>
              </Card>
            </>
          )}
        </div>
      </div>
    </TooltipProvider>
  );
};

export default ExplainableRL;