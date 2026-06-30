import React, { createContext, useContext, useState, useCallback, useEffect, ReactNode } from 'react';

// Import the compatibility configuration to handle auto-selection
import compatibilityConfig from "@/config/environment-algorithm-compatibility.json";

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
  selectedEpisode: number | 'best' | 'latest' | 'random' | 'demo';
  currentEpisode: number;
  currentStep: number;
  totalSteps: number;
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
  startDemo: (episodeSelection?: number | 'best' | 'latest' | 'random') => void;
  pauseDemo: () => void;
  resumeDemo: () => void;
  stopDemo: () => void;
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
  selectedEpisode: 'best',
  currentEpisode: 0,
  currentStep: 0,
  totalSteps: 0,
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
      console.log('[TrainingContext] Loaded state from localStorage:', parsedState);

      // Migration: Update deprecated environment versions
      let selectedEnvironment = parsedState.selectedEnvironment;

      // Default to CartPole-v1 if not set or invalid
      if (!selectedEnvironment || !compatibilityConfig.environments[selectedEnvironment]) {
        selectedEnvironment = 'CartPole-v1';
        console.log('[TrainingContext] Defaulting to CartPole-v1');
      }

      if (selectedEnvironment === 'LunarLander-v2') {
        selectedEnvironment = 'LunarLander-v3';
        console.log('[TrainingContext] Migrated LunarLander-v2 to LunarLander-v3');
      }
      if (selectedEnvironment === 'Breakout-ram-v4') {
        selectedEnvironment = 'Breakout-v4';
        console.log('[TrainingContext] Migrated Breakout-ram-v4 to Breakout-v4');
      }

      return {
        isTraining: false,
        isPaused: false,
        sessionId: null,
        metrics: initialMetrics, // Always start with fresh metrics
        selectedEnvironment,
        selectedAlgorithm: parsedState.selectedAlgorithm || 'DQN',
        demo: { ...initialDemoState, ...parsedState.demo, isDemoActive: false }
      };
    }
  } catch (error) {
    console.warn('[TrainingContext] Failed to load training state from localStorage:', error);
  }

  console.log('[TrainingContext] Using default initial state');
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
      console.log('[TrainingContext] Persisted to localStorage:', {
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

  const startDemo = useCallback((episodeSelection: number | 'best' | 'latest' | 'random' = 'latest') => {
    setState(prev => ({
      ...prev,
      demo: {
        ...prev.demo,
        isDemoActive: true,
        isPaused: false,
        selectedEpisode: episodeSelection,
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

  const stopDemo = useCallback(() => {
    setState(prev => ({
      ...prev,
      demo: {
        ...prev.demo,
        isDemoActive: false,
        isPaused: false,
        progress: 0,
        currentStep: 0,
        isBuffering: false
      }
    }));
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
        totalSteps,
        currentEpisode,
        progress: totalSteps > 0 ? (currentStep / totalSteps) * 100 : 0,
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
    const episodeRewards = episodeData.map((d: any) => d.reward);
    const losses = episodeData.map((d: any) => d.final_loss);
    const episodeLengths = episodeData.map((d: any) => d.length);
    const epsilonValues = episodeData.map((d: any) => d.epsilon);
    const cumulativeRewards = episodeData.map((d: any) => d.cumulativeReward);
    const movingAverages = episodeData.map((d: any) => d.movingAverage);

    setState(prev => ({
      ...prev,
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
        isDemoActive: true, // To enable the video player
        availableEpisodes: episodeData.map((d: any) => d.episode),
      },
      videoReplay: historicalData.videoReplay
    }));
  }, []);

  const updateMetrics = useCallback((newMetrics: Partial<TrainingMetrics>) => {
    setState(prev => {
      const updatedMetrics = { ...prev.metrics, ...newMetrics };

      if (newMetrics.episode !== undefined && newMetrics.reward !== undefined) {
        const episodeRewards = [...updatedMetrics.episodeRewards];

        while (episodeRewards.length <= newMetrics.episode) {
          episodeRewards.push(0);
        }

        episodeRewards[newMetrics.episode] = newMetrics.reward;

        const losses = [...updatedMetrics.losses];
        const epsilonValues = [...updatedMetrics.epsilonValues];
        const episodeLengths = [...updatedMetrics.episodeLengths];
        const cumulativeRewards = [...updatedMetrics.cumulativeRewards];
        const movingAverages = [...updatedMetrics.movingAverages];

        while (losses.length <= newMetrics.episode) losses.push(newMetrics.loss || 0);
        while (epsilonValues.length <= newMetrics.episode) epsilonValues.push(0.1);
        while (episodeLengths.length <= newMetrics.episode) episodeLengths.push(100);
        while (cumulativeRewards.length <= newMetrics.episode) cumulativeRewards.push(0);
        while (movingAverages.length <= newMetrics.episode) movingAverages.push(0);

        if (newMetrics.episode > 0) {
          cumulativeRewards[newMetrics.episode] = (cumulativeRewards[newMetrics.episode - 1] || 0) + newMetrics.reward;
        } else {
          cumulativeRewards[newMetrics.episode] = newMetrics.reward;
        }

        const start = Math.max(0, newMetrics.episode - 9);
        const recentRewards = episodeRewards.slice(start, newMetrics.episode + 1);
        movingAverages[newMetrics.episode] = recentRewards.reduce((a, b) => a + b, 0) / recentRewards.length;

        if (newMetrics.loss !== undefined) {
          losses[newMetrics.episode] = newMetrics.loss;
        }

        let bestEpisode = 0;
        let bestReward = -Infinity;
        episodeRewards.forEach((reward, index) => {
          if (reward > bestReward) {
            bestReward = reward;
            bestEpisode = index;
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
    console.log('[TrainingContext] Selecting environment:', environment);
    setState(prev => {
      // If environment is actually changing, cleanup old session
      const isEnvironmentChanging = prev.selectedEnvironment !== environment;

      const environmentConfig = compatibilityConfig.environments[environment];
      let newAlgorithm = prev.selectedAlgorithm;

      // Check if current algorithm is compatible with new environment
      if (environmentConfig) {
        const currentAlgoCompatibility = environmentConfig.compatibleAlgorithms[prev.selectedAlgorithm] as AlgorithmCompatibility;

        if (!currentAlgoCompatibility?.compatible) {
          // Find first recommended algorithm, or first compatible one
          const recommendedAlgo = Object.entries(environmentConfig.compatibleAlgorithms)
            .find(([_, config]) => (config as AlgorithmCompatibility).compatible && (config as AlgorithmCompatibility).recommended);

          if (recommendedAlgo) {
            newAlgorithm = recommendedAlgo[0];
            console.log(`[TrainingContext] Auto-selected recommended algorithm ${newAlgorithm} for ${environment}`);
          } else {
            // Fallback to first compatible algorithm
            const compatibleAlgo = Object.entries(environmentConfig.compatibleAlgorithms)
              .find(([_, config]) => (config as AlgorithmCompatibility).compatible);

            if (compatibleAlgo) {
              newAlgorithm = compatibleAlgo[0];
              console.log(`[TrainingContext] Auto-selected compatible algorithm ${newAlgorithm} for ${environment}`);
            }
          }
        }
      }

      // If environment changed, reset session and cleanup state
      if (isEnvironmentChanging) {
        console.log('[TrainingContext] Environment changed - resetting session and cleaning up state');
        return {
          ...prev,
          selectedEnvironment: environment,
          selectedAlgorithm: newAlgorithm,
          // Reset session so a new one will be created with the new environment
          sessionId: null,
          // Stop any active training/demo
          isTraining: false,
          isPaused: false,
          // Reset demo state
          demo: {
            ...initialDemoState
          },
          // Keep metrics but mark as incomplete
          metrics: {
            ...prev.metrics,
            isComplete: false
          },
          // Clear old videoReplay to prevent showing old video
          videoReplay: undefined
        };
      }

      const newState = {
        ...prev,
        selectedEnvironment: environment,
        selectedAlgorithm: newAlgorithm
      };
      console.log('[TrainingContext] New state after environment selection:', newState);
      return newState;
    });
  }, []);

  const selectAlgorithm = useCallback((algorithm: string) => {
    console.log('[TrainingContext] Selecting algorithm:', algorithm);
    setState(prev => {
      // If algorithm is actually changing, cleanup old session
      const isAlgorithmChanging = prev.selectedAlgorithm !== algorithm;

      // If algorithm changed, reset session and cleanup state
      if (isAlgorithmChanging) {
        console.log('[TrainingContext] Algorithm changed - resetting session and cleaning up state');
        return {
          ...prev,
          selectedAlgorithm: algorithm,
          // Reset session so a new one will be created with the new algorithm
          sessionId: null,
          // Stop any active training/demo
          isTraining: false,
          isPaused: false,
          // Reset demo state
          demo: {
            ...initialDemoState
          },
          // Keep metrics but mark as incomplete
          metrics: {
            ...prev.metrics,
            isComplete: false
          },
          // Clear old videoReplay to prevent showing old video
          videoReplay: undefined
        };
      }

      const newState = {
        ...prev,
        selectedAlgorithm: algorithm
      };
      console.log('[TrainingContext] New state after algorithm selection:', newState);
      return newState;
    });
  }, []);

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
