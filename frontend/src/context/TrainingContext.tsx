import { debugLog } from "@/lib/debug-log";
import React, { createContext, useContext, useState, useCallback, useEffect, ReactNode } from 'react';

// Import the compatibility configuration to handle auto-selection
import compatibilityConfig from "@/config/environment-algorithm-compatibility.json";
import { GPU_ALGORITHM, isGpuEnvId } from "@/lib/gpuEnvs";
import { useWebSocket } from "@/context/WebSocketContext";

// Type for algorithm compatibility info
interface AlgorithmCompatibility {
  compatible: boolean;
  recommended: boolean;
  reason: string;
}

export interface TrainingMetrics {
  episode: number;
  reward: number;
  successRate: number;
  loss?: number;
  trainingTime: number;
  isComplete: boolean;
  episodeRewards: number[];
  bestEpisode: number;
  bestReward: number;
  losses: number[];
  epsilonValues: number[];
  episodeLengths: number[];
  learning_rates: number[];
  explorationSteps: number[];
  exploitationSteps: number[];
  cumulativeRewards: number[];
  movingAverages: number[];
  // Episodes per second metrics
  episodesPerSecondCurrent: number;
  episodesPerSecondAverage: number;
  estimatedTimeRemaining: number;
}

export interface DemoState {
  isDemoActive: boolean;
  isPaused: boolean;
  runId: string | null;
  selectedEpisode: number | 'best' | 'latest' | 'random' | 'demo';
  sourceTrainingEpisode?: number;
  currentEpisode: number;
  currentStep: number;
  totalSteps: number;
  totalEpisodes: number;
  speed: number;
  progress: number;
  availableEpisodes: number[];
  isBuffering: boolean;
}

export interface TrainingState {
  isTraining: boolean;
  isPaused: boolean;
  sessionId: string | null;
  metrics: TrainingMetrics;
  selectedEnvironment: string;
  selectedAlgorithm: string;
  demo: DemoState;
  videoReplay?: any[];
}

interface TrainingContextType {
  state: TrainingState;
  startTraining: () => void;
  pauseTraining: () => void;
  resumeTraining: () => void;
  stopTraining: () => void;
  resetTraining: () => void;
  resetMetrics: () => void;
  updateMetrics: (newMetrics: Partial<TrainingMetrics>) => void;
  selectEnvironment: (environment: string) => void;
  selectAlgorithm: (algorithm: string) => void;
  setSessionId: (sessionId: string | null) => void;
  startDemo: (episodeSelection?: number | 'best' | 'latest' | 'random', totalEpisodes?: number, totalSteps?: number, runId?: string, sourceTrainingEpisode?: number) => void;
  pauseDemo: () => void;
  resumeDemo: () => void;
  stopDemo: (runId?: string) => void;
  setDemoSpeed: (speed: number) => void;
  updateDemoProgress: (currentStep: number, totalSteps: number, currentEpisode: number) => void;
  setSelectedEpisode: (episode: number | 'best' | 'latest' | 'random' | 'demo') => void;
  initializeFromHistory: (historicalData: any) => void;
}

const STORAGE_KEY = 'rl-playground-training-state';

const initialMetrics: TrainingMetrics = {
  episode: 0,
  reward: 0,
  successRate: 0,
  loss: 0,
  trainingTime: 0,
  isComplete: false,
  episodeRewards: [],
  bestEpisode: 0,
  bestReward: -Infinity,
  losses: [],
  epsilonValues: [],
  episodeLengths: [],
  learning_rates: [],
  explorationSteps: [],
  exploitationSteps: [],
  cumulativeRewards: [],
  movingAverages: [],
  episodesPerSecondCurrent: 0,
  episodesPerSecondAverage: 0,
  estimatedTimeRemaining: 0
};

const initialDemoState: DemoState = {
  isDemoActive: false,
  isPaused: false,
  runId: null,
  selectedEpisode: 'best',
  currentEpisode: 0,
  currentStep: 0,
  totalSteps: 0,
  totalEpisodes: 0,
  speed: 1,
  progress: 0,
  availableEpisodes: [],
  isBuffering: false
};

const getInitialState = (): TrainingState => {
  try {
    const stored = localStorage.getItem(STORAGE_KEY);
    if (stored) {
      const parsedState = JSON.parse(stored);
      debugLog('[TrainingContext] Loaded state from localStorage:', parsedState);

      // Migration: Update deprecated environment versions
      let selectedEnvironment = parsedState.selectedEnvironment;

      // Default to CartPole-v1 if not set or invalid
      if (!selectedEnvironment || !compatibilityConfig.environments[selectedEnvironment]) {
        selectedEnvironment = 'CartPole-v1';
        debugLog('[TrainingContext] Defaulting to CartPole-v1');
      }

      if (selectedEnvironment === 'LunarLander-v2') {
        selectedEnvironment = 'LunarLander-v3';
        debugLog('[TrainingContext] Migrated LunarLander-v2 to LunarLander-v3');
      }
      if (selectedEnvironment === 'Breakout-ram-v4') {
        selectedEnvironment = 'Breakout-v4';
        debugLog('[TrainingContext] Migrated Breakout-ram-v4 to Breakout-v4');
      }

      return {
        isTraining: false,
        isPaused: false,
        sessionId: null,
        metrics: initialMetrics, // Always start with fresh metrics
        selectedEnvironment,
        selectedAlgorithm: parsedState.selectedAlgorithm || 'DQN',
        demo: { ...initialDemoState, ...parsedState.demo, isDemoActive: false, availableEpisodes: [], selectedEpisode: 'latest' }
      };
    }
  } catch (error) {
    console.warn('[TrainingContext] Failed to load training state from localStorage:', error);
  }

  debugLog('[TrainingContext] Using default initial state');
  return {
    isTraining: false,
    isPaused: false,
    sessionId: null,
    metrics: initialMetrics,
    selectedEnvironment: 'CartPole-v1',
    selectedAlgorithm: 'DQN',
    demo: initialDemoState
  };
};

const TrainingContext = createContext<TrainingContextType | undefined>(undefined);

export const TrainingProvider: React.FC<{ children: ReactNode }> = ({ children }) => {
  const [state, setState] = useState<TrainingState>(getInitialState);

  // Use WebSocket context as the single source of truth for sessionId.
  const { sessionId: wsSessionId, rotateSessionId } = useWebSocket();

  // On first mount, sync TrainingContext.sessionId to match WebSocketContext
  // (which reads from localStorage). This eliminates the drift where
  // TrainingContext.start.sessionId was null while localStorage had a stale id.
  useEffect(() => {
    if (state.sessionId !== wsSessionId) {
      debugLog(`[TrainingContext] Syncing sessionId from WS: ${wsSessionId}`);
      setState(prev => ({ ...prev, sessionId: wsSessionId }));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Persist selections to localStorage
  useEffect(() => {
    try {
      const stateToSave = {
        selectedEnvironment: state.selectedEnvironment,
        selectedAlgorithm: state.selectedAlgorithm,
        // Don't persist metrics to avoid stale data on reload
        // metrics: state.metrics, 
        demo: {
          ...state.demo,
          isDemoActive: false,
          isPaused: false
        }
      };
      localStorage.setItem(STORAGE_KEY, JSON.stringify(stateToSave));
      debugLog('[TrainingContext] Persisted to localStorage:', {
        environment: state.selectedEnvironment,
        algorithm: state.selectedAlgorithm
      });
    } catch (error) {
      console.warn('[TrainingContext] Failed to save training state to localStorage:', error);
    }
  }, [state.selectedEnvironment, state.selectedAlgorithm]);

  const startTraining = useCallback(() => {
    setState(prev => ({
      ...prev,
      isTraining: true,
      isPaused: false,
      metrics: { ...prev.metrics, isComplete: false }
    }));
  }, []);

  const pauseTraining = useCallback(() => {
    setState(prev => ({
      ...prev,
      isPaused: true
    }));
  }, []);

  const resumeTraining = useCallback(() => {
    setState(prev => ({
      ...prev,
      isPaused: false
    }));
  }, []);

  const stopTraining = useCallback(() => {
    setState(prev => ({
      ...prev,
      isTraining: false,
      isPaused: false
    }));
  }, []);

  const resetTraining = useCallback(() => {
    setState(prev => ({
      ...prev,
      isTraining: false,
      isPaused: false,
      sessionId: null,
      metrics: initialMetrics,
      demo: initialDemoState
    }));
  }, []);

  const resetMetrics = useCallback(() => {
    setState(prev => ({
      ...prev,
      metrics: initialMetrics
    }));
  }, []);

  const startDemo = useCallback((episodeSelection: number | 'best' | 'latest' | 'random' = 'latest', totalEpisodes: number = 0, totalSteps: number = 0, runId?: string, sourceTrainingEpisode?: number) => {
    setState(prev => ({
      ...prev,
      demo: {
        ...prev.demo,
        isDemoActive: true,
        isPaused: false,
        runId: runId ?? null,
        selectedEpisode: episodeSelection,
        sourceTrainingEpisode,
        totalEpisodes,
        totalSteps,
        progress: 0,
        currentStep: 0,
        isBuffering: true
      }
    }));
  }, []);

  const pauseDemo = useCallback(() => {
    setState(prev => ({
      ...prev,
      demo: {
        ...prev.demo,
        isPaused: true
      }
    }));
  }, []);

  const resumeDemo = useCallback(() => {
    setState(prev => ({
      ...prev,
      demo: {
        ...prev.demo,
        isPaused: false
      }
    }));
  }, []);

  const stopDemo = useCallback((runId?: string) => {
    setState(prev => {
      if (runId && prev.demo.runId !== runId) return prev;

      return {
        ...prev,
        demo: {
          ...prev.demo,
          isDemoActive: false,
          isPaused: false,
          progress: 0,
          currentStep: 0,
          isBuffering: false
        }
      };
    });
  }, []);

  const setDemoSpeed = useCallback((speed: number) => {
    setState(prev => ({
      ...prev,
      demo: {
        ...prev.demo,
        speed
      }
    }));
  }, []);

  const updateDemoProgress = useCallback((currentStep: number, totalSteps: number, currentEpisode: number) => {
    setState(prev => ({
      ...prev,
      demo: {
        ...prev.demo,
        currentStep,
        // A denominator is meaningful only for the rollout that produced
        // this frame.  Refuse an invalid/stale total rather than rendering
        // impossible counters such as 125/53.
        totalSteps: totalSteps > 0 && currentStep <= totalSteps ? totalSteps : 0,
        currentEpisode,
        progress: totalSteps > 0 && currentStep <= totalSteps ? (currentStep / totalSteps) * 100 : 0,
        isBuffering: false
      }
    }));
  }, []);

  const setSelectedEpisode = useCallback((episode: number | 'best' | 'latest' | 'random' | 'demo') => {
    setState(prev => ({
      ...prev,
      demo: {
        ...prev.demo,
        selectedEpisode: episode
      }
    }));
  }, []);

  const initializeFromHistory = useCallback((historicalData: any) => {
    const episodeData = historicalData.historicalMetrics?.episode_data || [];
    const episodeRewards = episodeData.map((d: any) => d.reward ?? 0);
    const losses = episodeData.map((d: any) => d.final_loss ?? 0);
    const episodeLengths = episodeData.map((d: any) => d.length ?? 0);
    const epsilonValues = episodeData.map((d: any) => d.epsilon ?? 0);

    let runningSum = 0;
    const cumulativeRewards = episodeData.map((d: any) => {
      if (d.cumulativeReward !== undefined && d.cumulativeReward !== null) {
        return d.cumulativeReward;
      }
      runningSum += (d.reward ?? 0);
      return runningSum;
    });

    const windowSize = 100;
    const movingAverages = episodeData.map((d: any, idx: number) => {
      if (d.movingAverage !== undefined && d.movingAverage !== null) {
        return d.movingAverage;
      }
      const startIdx = Math.max(0, idx - windowSize + 1);
      const windowRewards = episodeRewards.slice(startIdx, idx + 1);
      return windowRewards.reduce((a: number, b: number) => a + b, 0) / windowRewards.length;
    });

    setState(prev => ({
      ...prev,
      ...(historicalData.restoreSession ? {
        sessionId: historicalData.restoreSession.session_id,
        selectedEnvironment: historicalData.restoreSession.environment_id,
        selectedAlgorithm: historicalData.restoreSession.algorithm_name,
        isTraining: false,
        isPaused: false,
      } : {}),
      metrics: {
        ...initialMetrics,
        episodeRewards,
        losses,
        episodeLengths,
        epsilonValues,
        cumulativeRewards,
        movingAverages,
        episode: episodeData.length,
        isComplete: true,
      },
      demo: {
        ...prev.demo,
        isDemoActive: !historicalData.restoreSession, // Saved results do not imply a live demo.
        availableEpisodes: episodeData.map((d: any) => d.episode),
      },
      videoReplay: historicalData.videoReplay
    }));
  }, []);

  const updateMetrics = useCallback((newMetrics: Partial<TrainingMetrics>) => {
    setState(prev => {
      const updatedMetrics = { ...prev.metrics, ...newMetrics };

      if (newMetrics.episode !== undefined && newMetrics.reward !== undefined) {
        // Backend episode numbers are one-based; chart arrays are zero-based.
        // Keeping that conversion here prevents a synthetic zero-reward first
        // episode and keeps all per-episode arrays aligned.
        const episodeIndex = Math.max(0, newMetrics.episode - 1);
        const episodeRewards = [...updatedMetrics.episodeRewards];

        while (episodeRewards.length <= episodeIndex) {
          episodeRewards.push(0);
        }

        episodeRewards[episodeIndex] = newMetrics.reward;

        const losses = [...updatedMetrics.losses];
        const epsilonValues = [...updatedMetrics.epsilonValues];
        const episodeLengths = [...updatedMetrics.episodeLengths];
        const cumulativeRewards = [...updatedMetrics.cumulativeRewards];
        const movingAverages = [...updatedMetrics.movingAverages];

        while (losses.length <= episodeIndex) losses.push(0);
        while (epsilonValues.length <= episodeIndex) epsilonValues.push(0);
        while (episodeLengths.length <= episodeIndex) episodeLengths.push(0);
        while (cumulativeRewards.length <= episodeIndex) cumulativeRewards.push(0);
        while (movingAverages.length <= episodeIndex) movingAverages.push(0);

        cumulativeRewards[episodeIndex] = episodeIndex > 0
          ? cumulativeRewards[episodeIndex - 1] + newMetrics.reward
          : newMetrics.reward;

        const start = Math.max(0, episodeIndex - 9);
        const recentRewards = episodeRewards.slice(start, episodeIndex + 1);
        movingAverages[episodeIndex] = recentRewards.reduce((a, b) => a + b, 0) / recentRewards.length;

        if (newMetrics.loss !== undefined) {
          losses[episodeIndex] = newMetrics.loss;
        }

        let bestEpisode = 0;
        let bestReward = -Infinity;
        episodeRewards.forEach((reward, index) => {
          if (reward > bestReward) {
            bestReward = reward;
            bestEpisode = index + 1;
          }
        });

        updatedMetrics.episodeRewards = episodeRewards;
        updatedMetrics.losses = losses;
        updatedMetrics.epsilonValues = epsilonValues;
        updatedMetrics.episodeLengths = episodeLengths;
        updatedMetrics.cumulativeRewards = cumulativeRewards;
        updatedMetrics.movingAverages = movingAverages;
        updatedMetrics.bestEpisode = bestEpisode;
        updatedMetrics.bestReward = bestReward;

        const availableEpisodes = episodeRewards.map((_, index) => index + 1).filter(ep => ep > 0);

        return {
          ...prev,
          metrics: updatedMetrics,
          demo: {
            ...prev.demo,
            availableEpisodes
          }
        };
      }

      return {
        ...prev,
        metrics: updatedMetrics
      };
    });
  }, []);

  const selectEnvironment = useCallback((environment: string) => {
    debugLog('[TrainingContext] Selecting environment:', environment);

    // Rotate the WS session id if the environment is changing. This keeps
    // WebSocketContext (the single source of truth) and TrainingContext in sync
    // — we never set sessionId to null, which is what caused the drift bug.
    const shouldRotate = state.selectedEnvironment !== environment;
    const newSessionId = shouldRotate ? rotateSessionId() : state.sessionId;

    setState(prev => {
      const environmentConfig = compatibilityConfig.environments[environment];
      let newAlgorithm = prev.selectedAlgorithm;

      if (isGpuEnvId(environment)) {
        // The mjx GPU backend implements PPO only.
        newAlgorithm = GPU_ALGORITHM;
      } else if (environmentConfig) {
        const currentAlgoCompatibility = environmentConfig.compatibleAlgorithms[prev.selectedAlgorithm] as AlgorithmCompatibility;
        if (!currentAlgoCompatibility?.compatible) {
          const recommendedAlgo = Object.entries(environmentConfig.compatibleAlgorithms)
            .find(([_, config]) => (config as AlgorithmCompatibility).compatible && (config as AlgorithmCompatibility).recommended);
          if (recommendedAlgo) {
            newAlgorithm = recommendedAlgo[0];
          } else {
            const compatibleAlgo = Object.entries(environmentConfig.compatibleAlgorithms)
              .find(([_, config]) => (config as AlgorithmCompatibility).compatible);
            if (compatibleAlgo) newAlgorithm = compatibleAlgo[0];
          }
        }
      }

      if (shouldRotate) {
        debugLog('[TrainingContext] Environment changed - rotating session');
        return {
          ...prev,
          selectedEnvironment: environment,
          selectedAlgorithm: newAlgorithm,
          sessionId: newSessionId,
          isTraining: false,
          isPaused: false,
          demo: initialDemoState,
          metrics: { ...prev.metrics, isComplete: false },
          videoReplay: undefined,
        };
      }

      return {
        ...prev,
        selectedEnvironment: environment,
        selectedAlgorithm: newAlgorithm,
      };
    });
  }, [state.selectedEnvironment, state.sessionId, rotateSessionId]);

  const selectAlgorithm = useCallback((algorithm: string) => {
    debugLog('[TrainingContext] Selecting algorithm:', algorithm);

    const shouldRotate = state.selectedAlgorithm !== algorithm;
    const newSessionId = shouldRotate ? rotateSessionId() : state.sessionId;

    setState(prev => {
      if (shouldRotate) {
        debugLog('[TrainingContext] Algorithm changed - rotating session');
        return {
          ...prev,
          selectedAlgorithm: algorithm,
          sessionId: newSessionId,
          isTraining: false,
          isPaused: false,
          demo: initialDemoState,
          metrics: { ...prev.metrics, isComplete: false },
          videoReplay: undefined,
        };
      }
      return { ...prev, selectedAlgorithm: algorithm };
    });
  }, [state.selectedAlgorithm, state.sessionId, rotateSessionId]);

  const setSessionId = useCallback((sessionId: string | null) => {
    setState(prev => ({
      ...prev,
      sessionId
    }));
  }, []);

  const value: TrainingContextType = {
    state,
    startTraining,
    pauseTraining,
    resumeTraining,
    stopTraining,
    resetTraining,
    updateMetrics,
    selectEnvironment,
    selectAlgorithm,
    setSessionId,
    startDemo,
    pauseDemo,
    resumeDemo,
    stopDemo,
    setDemoSpeed,
    updateDemoProgress,
    setSelectedEpisode,
    initializeFromHistory,
    resetMetrics
  };

  return (
    <TrainingContext.Provider value={value}>
      {children}
    </TrainingContext.Provider>
  );
};

export const useTrainingState = () => {
  const context = useContext(TrainingContext);
  if (context === undefined) {
    throw new Error('useTrainingState must be used within a TrainingProvider');
  }
  return context;
};
