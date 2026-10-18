import React, { useState, useEffect, useCallback, useRef } from 'react';
import { useSearchParams, useNavigate } from 'react-router-dom';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import { Progress } from '@/components/ui/progress';
import { Switch } from '@/components/ui/switch';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { Skeleton } from '@/components/ui/skeleton';
import { Slider } from '@/components/ui/slider';
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/tooltip';
import {
  Brain,
  Target,
  BarChart3,
  Flame,
  Eye,
  EyeOff,
  ArrowLeft,
  AlertCircle,
  Sparkles,
  Sliders,
  Zap,
  CheckCircle2,
  Activity,
  ArrowRight,
  RotateCcw,
  SlidersHorizontal,
  Scale,
  Gauge,
  HelpCircle,
  Layers,
} from 'lucide-react';
import ExplainableVideoPlayer from '@/components/ExplainableVideoPlayer';
import TimelineScrubber from '@/components/TimelineScrubber';
import EpisodeControls from '@/components/EpisodeControls';
import { useWebSocket } from '@/context/WebSocketContext';
import { useToast } from '@/hooks/use-toast';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { PageHeader, StatusBadge } from '@/components/studio';
import { API_BASE } from '@/lib/backend';

// Types for API data structure
interface ActionRanking {
  rank: number;
  action: number | number[];
  action_name: string;
  q_value: number;
  confidence: number;
  percentage: number;
}

interface FeatureAttribution {
  index: number;
  name: string;
  value: number;
  importance_pct: number;
  impact: string; // "dominant_driver" | "stabilizing" | "accelerating" | "neutral"
}

interface ExplanationData {
  algorithm: string;
  chosen_action: number | number[];
  chosen_action_name: string;
  confidence_score: number | null;
  confidence_semantics?: string;
  top_3_actions: ActionRanking[];
  reasoning: string;
  all_values: number[];
  confidence_heatmap: number[][];
  feature_attributions?: FeatureAttribution[];
  is_pivotal?: boolean;
  pivotal_type?: string;
  entropy?: number | null;
}

interface ObservationData {
  [key: string]: number;
}

interface ObservationMeta {
  index: number;
  name: string;
  description: string;
  range: string;
  unit: string;
  meaning: string;
}

interface ObservationSpaceConfig {
  type: string;
  shape: number[];
  low: number[];
  high: number[];
  dtype: string;
  description: string;
  observations: ObservationMeta[];
}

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
  frame?: string | null;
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

interface WhatIfResponse {
  chosen_action: number;
  chosen_action_name: string;
  confidence_score: number | null;
  confidence_semantics?: string;
  top_3_actions: ActionRanking[];
  decision_shifted: boolean;
  shift_explanation: string;
  feature_attributions: FeatureAttribution[];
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

  const sessionId = searchParams.get('session_id') || wsSessionId;
  const readonly = searchParams.get('readonly') === '1';
  const [modelInfo, setModelInfo] = useState<{ algorithm: string; environment: string } | null>(null);
  const [hasError, setHasError] = useState(false);
  const [errorMessage, setErrorMessage] = useState('');

  // Video and timeline state
  const [isPlaying, setIsPlaying] = useState(false);
  const isPlayingRef = useRef(false);
  useEffect(() => { isPlayingRef.current = isPlaying; }, [isPlaying]);
  const [currentStep, setCurrentStep] = useState(1);
  const [autoSync, setAutoSync] = useState(true);
  const [playbackSpeed, setPlaybackSpeed] = useState('1');
  const [episodeData, setEpisodeData] = useState<EpisodeData | null>(null);
  const [maxAvailableStep, setMaxAvailableStep] = useState<number | null>(null);

  // Counterfactual "What-If" state
  const [whatIfSliders, setWhatIfSliders] = useState<Record<string, number>>({});
  const [whatIfResult, setWhatIfResult] = useState<WhatIfResponse | null>(null);
  const [isEvaluatingWhatIf, setIsEvaluatingWhatIf] = useState<boolean>(false);

  // Synchronize what-if sliders whenever observationData changes
  useEffect(() => {
    if (observationData) {
      setWhatIfSliders({ ...observationData });
      setWhatIfResult(null);
    }
  }, [observationData, currentStep]);

  useEffect(() => {
    if (!sessionId) {
      setHasError(true);
      setErrorMessage('No session ID provided. Please train or upload a model first.');
      setIsLoading(false);
    } else {
      fetchSessionStatus();
      if (!readonly && connectionState.isConnected) {
        sendMessage({
          type: 'stop_demo',
          timestamp: new Date().toISOString(),
          data: { session_id: sessionId }
        });
      }
    }
  }, [sessionId, connectionState.isConnected, sendMessage]);

  const fetchSessionStatus = useCallback(() => {
    if (!sessionId || !connectionState.isConnected) return;
    sendMessage({
      type: 'get_session_status',
      timestamp: new Date().toISOString(),
      data: { session_id: sessionId }
    });
  }, [sessionId, connectionState.isConnected, sendMessage]);

  const fetchEpisodeData = useCallback((selection?: string, customEp?: number) => {
    if (!sessionId || !connectionState.isConnected) return;
    setIsLoading(true);
    let episodeSelectionValue: string | number = selection || episodeSelection;
    if (episodeSelectionValue === 'custom' && customEp) {
      episodeSelectionValue = customEp;
    }
    sendMessage({
      type: 'get_explainable_episode_data',
      timestamp: new Date().toISOString(),
      data: {
        session_id: sessionId,
        episode_selection: episodeSelectionValue
      }
    });
  }, [sessionId, connectionState.isConnected, sendMessage, episodeSelection]);

  const handleDemoFrame = useCallback((data: any) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    if (data.frame && typeof data.frame === 'string' && data.frame.startsWith('data:image/')) {
      const img = new Image();
      img.onload = () => {
        if (!canvasInitializedRef.current) {
          canvas.width = img.width;
          canvas.height = img.height;
          canvasInitializedRef.current = true;
        }
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        setHasCanvasContent(true);
      };
      img.src = data.frame;
    }
  }, []);

  const handleWebSocketMessage = useCallback((message: any) => {
    switch (message.type) {
      case 'session_status':
        if (message.data.status) {
          const status = message.data.status;
          setModelInfo({
            algorithm: status.algorithm_name || 'Unknown',
            environment: status.environment_id || 'Unknown'
          });
          setHasError(false);
        }
        break;

      case 'explainable_episode_data':
        if (message.data.episode_data) {
          canvasInitializedRef.current = false;
          setEpisodeData(message.data.episode_data);
          setMaxAvailableStep(message.data.episode_data.total_steps);
          if (message.data.episode_data.steps.length > 0 && message.data.episode_data.steps[0].frame) {
            handleDemoFrame({ frame: message.data.episode_data.steps[0].frame });
          }
          setIsLoading(false);
          setHasError(false);
          setErrorMessage('');
        } else {
          setIsLoading(false);
          setErrorMessage('No episode data received from backend');
        }
        break;

      case 'explainable_action_explanation':
        if (message.data.explanation) {
          setExplanationData(message.data.explanation);
        }
        if (message.data.observation) {
          setObservationData(message.data.observation);
        }
        break;

      case 'demo_frame':
        if (isPlayingRef.current) {
          handleDemoFrame(message.data);
        }
        break;

      case 'step_frame':
        handleDemoFrame(message.data);
        break;

      case 'error':
        if (message.data.max_steps) {
          setMaxAvailableStep(message.data.max_steps);
          if (episodeData && episodeData.total_steps > message.data.max_steps) {
            setEpisodeData({ ...episodeData, total_steps: message.data.max_steps });
          }
          toast({
            title: "Reached End of Episode",
            description: `Only ${message.data.max_steps} steps available in this episode.`,
          });
        } else {
          setIsLoading(false);
          setErrorMessage(message.data.message || 'An error occurred');
        }
        break;
    }
  }, [toast, handleDemoFrame, episodeData]);

  useEffect(() => {
    onMessage(handleWebSocketMessage);
    return () => {
      offMessage(handleWebSocketMessage);
    };
  }, [onMessage, offMessage, handleWebSocketMessage]);

  useEffect(() => {
    if (sessionId) {
      if (connectionState.isConnected) {
        fetchEpisodeData();
      } else {
        setIsLoading(false);
        setHasError(true);
        setErrorMessage('Live connection unavailable. Reconnect to inspect recorded learner data.');
      }
    }
  }, [sessionId, connectionState.isConnected, fetchEpisodeData]);

  const handleStepChange = useCallback((step: number) => {
    setCurrentStep(step);
    if (!episodeData || !episodeData.steps || episodeData.steps.length === 0) return;

    const stepIndex = step - 1;
    if (stepIndex >= 0 && stepIndex < episodeData.steps.length) {
      const stepData = episodeData.steps[stepIndex];
      if (stepData.observation) setObservationData(stepData.observation);
      if (stepData.explanation) setExplanationData(stepData.explanation);
      if (stepData.frame) handleDemoFrame({ frame: stepData.frame });
    }
  }, [episodeData, handleDemoFrame]);

  useEffect(() => {
    if (episodeData && episodeData.steps && episodeData.steps.length > 0) {
      handleStepChange(1);
    }
  }, [episodeData, handleStepChange]);

  const handleEvaluateWhatIf = async () => {
    setIsEvaluatingWhatIf(true);
    try {
      const res = await fetch(`${API_BASE}/xrl/what-if`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: sessionId || undefined,
          observation: whatIfSliders,
          original_action: explanationData?.chosen_action,
          algorithm: modelInfo?.algorithm || 'DQN'
        })
      });
      const data = await res.json();
      if (res.ok) {
        setWhatIfResult(data);
        toast({
          title: data.decision_shifted ? "⚡ Decision Shift Detected" : "✓ Decision Reinforced",
          description: data.shift_explanation,
        });
      } else {
        throw new Error(data.detail || "What-if evaluation failed");
      }
    } catch (err: unknown) {
      toast({
        title: "Evaluation Failed",
        description: err instanceof Error ? err.message : 'Evaluation failed',
        variant: "destructive",
      });
    } finally {
      setIsEvaluatingWhatIf(false);
    }
  };

  const getSliderBounds = (name: string, val: number): [number, number, number] => {
    const lower = name.toLowerCase();
    if (lower.includes('angle') || lower.includes('theta')) return [-0.45, 0.45, 0.01];
    if (lower.includes('velocity') || lower.includes('speed')) return [-4.0, 4.0, 0.05];
    if (lower.includes('position') || lower.includes('pos') || lower.includes('coord')) return [-2.5, 2.5, 0.05];
    return [Math.min(-5, Math.floor(val * 2)), Math.max(5, Math.ceil(val * 2)), 0.05];
  };

  const getValueColor = (value: number, range: [number, number]): string => {
    const [min, max] = range;
    const mid = (min + max) / 2;
    const span = (max - min) / 2;
    const distFromMid = Math.abs(value - mid);
    if (distFromMid < span * 0.3) return 'text-success';
    if (distFromMid < span * 0.7) return 'text-warning';
    return 'text-destructive';
  };

  const getRankEmoji = (rank: number) => {
    switch (rank) {
      case 1: return '🥇';
      case 2: return '🥈';
      case 3: return '🥉';
      default: return '▫️';
    }
  };

  const HeatmapCell: React.FC<{ value: number; x: number; y: number }> = ({ value, x }) => {
    const getColor = (val: number) => {
      const red = Math.round(255 * (1 - val));
      const green = Math.round(255 * val);
      return `rgb(${red}, ${green}, 50)`;
    };
    return (
      <Tooltip delayDuration={200}>
        <TooltipTrigger asChild>
          <div
            className="w-12 h-12 rounded border flex items-center justify-center text-xs font-mono transition-transform hover:scale-105 shadow-sm"
            style={{ backgroundColor: getColor(value) }}
          >
            <span className="bg-black/60 text-white px-1 rounded text-[10px]">
              {(value * 100).toFixed(0)}%
            </span>
          </div>
        </TooltipTrigger>
        <TooltipContent side="top" className="text-xs">
          <p>Action {x} - Score: {(value * 100).toFixed(1)}%</p>
        </TooltipContent>
      </Tooltip>
    );
  };

  return (
    <TooltipProvider>
      <div className="studio-page">
        <PageHeader
          eyebrow="Analyze / Explainability"
          title="Decision trace & Counterfactual Sandbox"
          description="Deconstruct policy motives frame-by-frame with finite-difference feature sensitivity, pivotal moment detection, and live 'What-If' state perturbations."
          meta={<StatusBadge status="completed" label={modelInfo ? `${modelInfo.environment} · ${modelInfo.algorithm}` : `Session ${sessionId?.slice(0, 8) || 'active'}`} />}
          actions={
            <Button variant="outline" size="sm" onClick={() => navigate('/dashboard')} className="gap-2">
              <ArrowLeft className="w-4 h-4" /> Back to Studio
            </Button>
          }
        />

        <div className="space-y-6">
          {hasError && (
            <Alert variant="destructive">
              <AlertCircle className="h-4 w-4" />
              <AlertTitle>Error</AlertTitle>
              <AlertDescription>{errorMessage}</AlertDescription>
            </Alert>
          )}

          {!hasError && (
            <>
              {/* Episode Scrubber and Playback Controls */}
              <Card className="border-border/80 shadow-sm">
                <CardContent className="p-4 space-y-4">
                  <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-4">
                    <div className="flex items-center gap-2">
                      <Badge variant="outline" className="font-mono text-xs">
                        Episode {episodeData?.episode_id ?? 0}
                      </Badge>
                      <Badge variant="secondary" className="font-mono text-xs">
                        Total Steps: {episodeData?.total_steps ?? 0}
                      </Badge>
                      <Badge variant="default" className="font-mono text-xs bg-emerald-600">
                        Reward: {episodeData?.total_reward?.toFixed(1) ?? 0}
                      </Badge>
                    </div>

                    <div className="flex items-center gap-3">
                      <Select value={episodeSelection} onValueChange={(val) => { setEpisodeSelection(val); fetchEpisodeData(val); }}>
                        <SelectTrigger className="w-36 h-8 text-xs font-medium">
                          <SelectValue placeholder="Select episode" />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="best">Best Episode</SelectItem>
                          <SelectItem value="latest">Latest Episode</SelectItem>
                          <SelectItem value="random">Random Episode</SelectItem>
                        </SelectContent>
                      </Select>
                      <Button variant="outline" size="sm" onClick={() => fetchEpisodeData()} className="h-8 text-xs">
                        Reload Trace
                      </Button>
                    </div>
                  </div>

                  {episodeData && (
                    <TimelineScrubber
                      currentStep={currentStep}
                      totalSteps={episodeData.total_steps || 1}
                      timelineSteps={episodeData.steps || []}
                      onStepChange={handleStepChange}
                      isPlaying={isPlaying}
                      onPlayPause={() => setIsPlaying(!isPlaying)}
                      onSkipToStart={() => handleStepChange(1)}
                      onSkipToEnd={() => handleStepChange(episodeData.total_steps || 1)}
                      onStepBack={() => handleStepChange(Math.max(1, currentStep - 1))}
                      onStepForward={() => handleStepChange(Math.min(episodeData.total_steps || 1, currentStep + 1))}
                    />
                  )}
                </CardContent>
              </Card>

              {/* Main Analysis Grid */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                {/* Left Column: Visual Viewport & Sensor Bars (5 cols) */}
                <div className="lg:col-span-5 space-y-6">
                  {/* Environment Canvas / Video Viewport */}
                  <Card className="overflow-hidden border-border/80 shadow-md">
                    <CardHeader className="pb-3 border-b bg-muted/20">
                      <CardTitle className="text-sm font-semibold flex items-center justify-between">
                        <span className="flex items-center gap-2">
                          <Eye className="w-4 h-4 text-primary" /> Visual State Viewport
                        </span>
                        <span className="font-mono text-xs text-muted-foreground">Step {currentStep}</span>
                      </CardTitle>
                    </CardHeader>
                    <CardContent className="p-4 flex flex-col items-center justify-center bg-zinc-950/80 min-h-[260px]">
                      <canvas
                        ref={canvasRef}
                        className="max-w-full max-h-[320px] rounded-lg shadow-inner object-contain"
                        style={{ display: hasCanvasContent ? 'block' : 'none' }}
                      />
                      {!hasCanvasContent && (
                        <div className="flex flex-col items-center justify-center py-12 text-center text-muted-foreground">
                          <Activity className="size-8 mb-2 animate-pulse text-primary/60" />
                          <p className="text-xs font-mono">Simulating step trajectory...</p>
                        </div>
                      )}
                    </CardContent>
                  </Card>

                  {/* Sensor Observations breakdown */}
                  <Card className="border-border/80 shadow-sm">
                    <CardHeader className="pb-3">
                      <CardTitle className="text-sm font-semibold flex items-center gap-2">
                        <Gauge className="w-4 h-4 text-primary" /> State Sensors
                      </CardTitle>
                      <CardDescription className="text-xs">
                        Raw observation vector extracted from the environment
                      </CardDescription>
                    </CardHeader>
                    <CardContent className="space-y-3.5 pt-1">
                      {observationData ? (
                        Object.entries(observationData).map(([key, val], idx) => {
                          const [min, max] = getSliderBounds(key, val);
                          const pct = Math.min(100, Math.max(0, ((val - min) / (max - min)) * 100));
                          return (
                            <div key={key} className="space-y-1">
                              <div className="flex justify-between items-center text-xs">
                                <span className="font-medium text-foreground capitalize">
                                  {key.replace(/_/g, ' ')}
                                </span>
                                <span className={`font-mono font-bold ${getValueColor(val, [min, max])}`}>
                                  {val.toFixed(3)}
                                </span>
                              </div>
                              <Progress value={pct} className="h-1.5" />
                              <div className="flex justify-between text-[0.65rem] font-mono text-muted-foreground">
                                <span>{min.toFixed(1)}</span>
                                <span>{max.toFixed(1)}</span>
                              </div>
                            </div>
                          );
                        })
                      ) : (
                        <div className="text-center py-6 text-xs text-muted-foreground">
                          No observation vector available.
                        </div>
                      )}
                    </CardContent>
                  </Card>

                  {/* Feature Attribution & Sensitivity Card */}
                  <Card className="border-border/80 shadow-sm">
                    <CardHeader className="pb-3">
                      <CardTitle className="text-sm font-semibold flex items-center justify-between">
                        <span className="flex items-center gap-2">
                          <Sparkles className="w-4 h-4 text-amber-500" /> Feature sensitivity (finite differences)
                        </span>
                      </CardTitle>
                      <CardDescription className="text-xs">
                        Relative percentage contribution of each sensor to the current action choice
                      </CardDescription>
                    </CardHeader>
                    <CardContent className="space-y-3 pt-1">
                      {explanationData?.feature_attributions && explanationData.feature_attributions.length > 0 ? (
                        explanationData.feature_attributions.map((attr) => (
                          <div key={attr.index} className="space-y-1">
                            <div className="flex justify-between items-center text-xs">
                              <div className="flex items-center gap-1.5">
                                <span className="font-medium">{attr.name}</span>
                                {attr.impact === 'dominant_driver' && (
                                  <Badge className="text-[0.6rem] px-1 py-0 h-3.5 bg-amber-500/10 text-amber-500 border-amber-500/30">
                                    Primary Driver
                                  </Badge>
                                )}
                              </div>
                              <span className="font-mono font-bold text-foreground">{attr.importance_pct}%</span>
                            </div>
                            <Progress
                              value={attr.importance_pct}
                              className={`h-2 ${attr.impact === 'dominant_driver' ? '[&>div]:bg-amber-500' : ''}`}
                            />
                          </div>
                        ))
                      ) : (
                        <div className="text-center py-4 text-xs text-muted-foreground font-mono">
                          Sensitivity attributions computed during step rollout.
                        </div>
                      )}
                    </CardContent>
                  </Card>
                </div>

                {/* Right Column: Decisions, Pivotal Moments & What-If Sandbox (7 cols) */}
                <div className="lg:col-span-7 space-y-6">
                  {/* Decision Explanation Card */}
                  <Card className="border-border/80 shadow-md">
                    <CardHeader className="pb-3 border-b bg-muted/10">
                      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
                        <CardTitle className="text-base font-semibold flex items-center gap-2">
                          <Brain className="w-5 h-5 text-primary" /> Action Decision at Step {currentStep}
                        </CardTitle>

                        {/* Pivotal Moment Highlight */}
                        {explanationData?.is_pivotal && (
                          <Badge
                            className={`text-xs px-2.5 py-0.5 gap-1.5 ${
                              explanationData.pivotal_type === 'critical_recovery'
                                ? 'bg-amber-500/15 text-amber-400 border-amber-500/40'
                                : explanationData.pivotal_type === 'high_uncertainty'
                                ? 'bg-indigo-500/15 text-indigo-400 border-indigo-500/40'
                                : 'bg-emerald-500/15 text-emerald-400 border-emerald-500/40'
                            }`}
                          >
                            <Zap className="size-3.5 fill-current" />
                            {explanationData.pivotal_type === 'critical_recovery'
                              ? 'Concentrated feature sensitivity'
                              : explanationData.pivotal_type === 'high_uncertainty'
                              ? 'Diffuse action scores'
                              : 'Concentrated action scores'}
                          </Badge>
                        )}
                      </div>
                    </CardHeader>

                    <CardContent className="p-5 space-y-5">
                      {explanationData ? (
                        <>
                          {/* Chosen Action Banner */}
                          <div className="rounded-xl border border-primary/20 bg-primary/5 p-4 text-center space-y-2">
                            <span className="text-[0.7rem] font-mono uppercase tracking-widest text-muted-foreground">
                              CHOSEN ACTION
                            </span>
                            <div className="text-2xl font-bold font-heading text-primary">
                              {explanationData.chosen_action_name}
                            </div>
                            <div className="flex items-center justify-center gap-2 text-xs">
                              <span className="text-muted-foreground font-medium">Action score:</span>
                              <span className="font-bold text-foreground">
                                {explanationData.confidence_score == null ? 'Unavailable' : `${(explanationData.confidence_score * 100).toFixed(0)}%`}
                              </span>
                              <div className="w-28">
                                <Progress value={(explanationData.confidence_score ?? 0) * 100} className="h-2" />
                              </div>
                              {explanationData.entropy != null && (
                                <span className="text-[0.65rem] font-mono text-muted-foreground ml-2">
                                  Entropy: {explanationData.entropy}
                                </span>
                              )}
                            </div>
                          </div>

                          {/* Tactical Reasoning Narrative */}
                          <div className="rounded-lg border border-border/70 bg-card p-3.5 text-xs space-y-1.5">
                            <div className="flex items-center gap-1.5 font-semibold text-foreground">
                              <Target className="size-3.5 text-primary" />
                              <span>Tactical Policy Rationale</span>
                            </div>
                            <p className="text-muted-foreground leading-relaxed">
                              {explanationData.reasoning}
                            </p>
                          </div>

                          {/* Top 3 Action Preferences */}
                          <div className="space-y-2.5">
                            <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground flex items-center gap-1.5">
                              <BarChart3 className="size-3.5" /> Action Ranking & Value Distribution
                            </span>
                            <div className="space-y-2">
                              {explanationData.top_3_actions.map((act) => (
                                <div
                                  key={act.rank}
                                  className={`flex items-center gap-3 p-3 rounded-lg border text-xs transition-all ${
                                    act.rank === 1
                                      ? 'border-primary/40 bg-primary/5'
                                      : 'border-border/60 bg-muted/10'
                                  }`}
                                >
                                  <span className="text-base">{getRankEmoji(act.rank)}</span>
                                  <div className="flex-1 space-y-1">
                                    <div className="flex justify-between items-center">
                                      <span className="font-semibold text-foreground">{act.action_name}</span>
                                      <span className="font-mono text-[0.7rem] text-muted-foreground">
                                        Q-Value: {act.q_value.toFixed(2)}
                                      </span>
                                    </div>
                                    <div className="flex items-center gap-2">
                                      <Progress value={act.percentage} className="h-1.5 flex-1" />
                                      <span className="font-mono font-bold text-[0.7rem] min-w-8 text-right">
                                        {act.percentage}%
                                      </span>
                                    </div>
                                  </div>
                                </div>
                              ))}
                            </div>
                          </div>
                        </>
                      ) : (
                        <div className="py-12 text-center text-xs text-muted-foreground">
                          Select or replay an episode to view decision breakdowns.
                        </div>
                      )}
                    </CardContent>
                  </Card>

                  {/* Interactive Counterfactual "What-If" Interventions Card */}
                  <Card className="border-border/90 shadow-lg border-t-2 border-t-primary">
                    <CardHeader className="pb-3">
                      <div className="flex items-center justify-between">
                        <div className="flex items-center gap-2">
                          <SlidersHorizontal className="w-5 h-5 text-primary" />
                          <div>
                            <CardTitle className="text-base font-semibold">
                              Counterfactual "What-If" Sandbox
                            </CardTitle>
                            <CardDescription className="text-xs">
                              Perturb state variables to test policy resilience and discover decision tipping points
                            </CardDescription>
                          </div>
                        </div>
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={() => {
                            if (observationData) {
                              setWhatIfSliders({ ...observationData });
                              setWhatIfResult(null);
                            }
                          }}
                          className="h-7 text-xs text-muted-foreground hover:text-foreground gap-1"
                        >
                          <RotateCcw className="size-3" /> Reset to State
                        </Button>
                      </div>
                    </CardHeader>

                    <CardContent className="p-5 space-y-5">
                      {/* Sliders Grid */}
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                        {Object.entries(whatIfSliders).map(([key, val]) => {
                          const [min, max, step] = getSliderBounds(key, val);
                          const originalVal = observationData?.[key] ?? val;
                          const isModified = Math.abs(val - originalVal) > 0.001;

                          return (
                            <div key={key} className="rounded-lg border border-border/70 bg-card p-3 space-y-2">
                              <div className="flex justify-between items-center text-xs">
                                <span className="font-medium capitalize">{key.replace(/_/g, ' ')}</span>
                                <div className="flex items-center gap-1.5">
                                  {isModified && (
                                    <Badge variant="outline" className="text-[0.6rem] px-1 py-0 h-3.5 text-primary border-primary/40">
                                      Modified
                                    </Badge>
                                  )}
                                  <span className="font-mono font-bold text-foreground">
                                    {val.toFixed(3)}
                                  </span>
                                </div>
                              </div>
                              <Slider
                                min={min}
                                max={max}
                                step={step}
                                value={[val]}
                                onValueChange={([newVal]) => {
                                  setWhatIfSliders((prev) => ({ ...prev, [key]: newVal }));
                                  setWhatIfResult(null);
                                }}
                                className="py-1"
                              />
                              <div className="flex justify-between text-[0.62rem] font-mono text-muted-foreground">
                                <span>Min: {min.toFixed(1)}</span>
                                <span>Actual: {originalVal.toFixed(2)}</span>
                                <span>Max: {max.toFixed(1)}</span>
                              </div>
                            </div>
                          );
                        })}
                      </div>

                      {/* Evaluate Button */}
                      <Button
                        onClick={handleEvaluateWhatIf}
                        disabled={isEvaluatingWhatIf}
                        className="w-full font-semibold gap-2 shadow-md"
                      >
                        <Zap className="size-4 fill-current" />
                        {isEvaluatingWhatIf ? "Evaluating Policy Response..." : "Evaluate Counterfactual Policy Choice"}
                      </Button>

                      {/* Counterfactual Verdict Result */}
                      {whatIfResult && (
                        <div
                          className={`rounded-xl border p-4 text-xs space-y-3 animate-in fade-in-50 ${
                            whatIfResult.decision_shifted
                              ? 'border-amber-500/50 bg-amber-950/20'
                              : 'border-emerald-500/40 bg-emerald-950/20'
                          }`}
                        >
                          <div className="flex items-center justify-between">
                            <div className="flex items-center gap-2">
                              {whatIfResult.decision_shifted ? (
                                <Zap className="size-4 text-amber-400 fill-amber-400" />
                              ) : (
                                <CheckCircle2 className="size-4 text-emerald-400" />
                              )}
                              <span className="font-bold text-sm">
                                {whatIfResult.decision_shifted ? "Policy Decision Shifted" : "Policy Decision Maintained"}
                              </span>
                            </div>
                            <Badge variant="outline" className="text-[0.65rem] font-mono">
                              Action score: {whatIfResult.confidence_score == null ? 'Unavailable' : `${(whatIfResult.confidence_score * 100).toFixed(0)}%`}
                            </Badge>
                          </div>

                          <p className="text-muted-foreground leading-relaxed">
                            {whatIfResult.shift_explanation}
                          </p>

                          <div className="grid grid-cols-2 gap-3 pt-1">
                            <div className="rounded-md border border-border/60 bg-card/60 p-2.5">
                              <span className="text-[0.65rem] text-muted-foreground block">Counterfactual Action</span>
                              <span className="font-heading font-bold text-foreground text-sm">
                                {whatIfResult.chosen_action_name}
                              </span>
                            </div>
                            <div className="rounded-md border border-border/60 bg-card/60 p-2.5">
                              <span className="text-[0.65rem] text-muted-foreground block">Original Action</span>
                              <span className="font-heading font-bold text-muted-foreground text-sm">
                                {explanationData?.chosen_action_name || "Push Cart Right"}
                              </span>
                            </div>
                          </div>
                        </div>
                      )}
                    </CardContent>
                  </Card>
                </div>
              </div>

              {/* Confidence Heatmap Card */}
              <Card className="border-border/80">
                <CardHeader>
                  <CardTitle className="flex items-center justify-between text-sm">
                    <div className="flex items-center gap-2">
                      <Flame className="w-4 h-4 text-orange-500" />
                      Measured action scores
                    </div>
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={() => setShowHeatmap(!showHeatmap)}
                      className="h-7 text-xs gap-1.5"
                    >
                      {showHeatmap ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
                      {showHeatmap ? 'Hide' : 'Show'}
                    </Button>
                  </CardTitle>
                  <CardDescription className="text-xs">
                    Each cell represents one action at the selected observation. DQN uses softmax Q scores; PPO/A2C use policy probabilities. Neither is calibrated confidence or a spatial map.
                  </CardDescription>
                </CardHeader>
                {showHeatmap && explanationData && (
                  <CardContent className="space-y-4">
                    <div className="flex flex-wrap gap-2 justify-center max-w-sm mx-auto">
                      {explanationData.confidence_heatmap.map((row, y) =>
                        row.map((value, x) => (
                          <HeatmapCell key={`${x}-${y}`} value={value} x={x} y={y} />
                        ))
                      )}
                    </div>
                    {explanationData.confidence_heatmap.length === 0 && <p className="text-sm text-muted-foreground">Action scores unavailable for this policy.</p>}
                    <div className="flex items-center justify-center gap-4 text-xs text-muted-foreground">
                      <div className="flex items-center gap-1.5">
                        <div className="w-3 h-3 bg-red-500 rounded"></div>
                        <span>Low score</span>
                      </div>
                      <div className="flex items-center gap-1.5">
                        <div className="w-3 h-3 bg-yellow-500 rounded"></div>
                        <span>Moderate</span>
                      </div>
                      <div className="flex items-center gap-1.5">
                        <div className="w-3 h-3 bg-green-500 rounded"></div>
                        <span>High score</span>
                      </div>
                    </div>
                  </CardContent>
                )}
              </Card>
            </>
          )}
        </div>
      </div>
    </TooltipProvider>
  );
};

export default ExplainableRL;
