import { useState, useCallback, useEffect } from 'react';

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
  // Additional metrics for comprehensive charting
  losses: number[];
  epsilonValues: number[];
  episodeLengths: number[];
  learning_rates: number[];
  explorationSteps: number[];
  exploitationSteps: number[];
  cumulativeRewards: number[];
  movingAverages: number[];
}

export interface DemoState {
  isDemoActive: boolean;
  isPaused: boolean;
  selectedEpisode: number | 'best' | 'latest' | 'random' | 'demo';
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
}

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
  // Additional metrics for comprehensive charting
  losses: [],
  epsilonValues: [],
  episodeLengths: [],
  learning_rates: [],
  explorationSteps: [],
  exploitationSteps: [],
  cumulativeRewards: [],
  movingAverages: []
};

const initialDemoState: DemoState = {
  isDemoActive: false,
  isPaused: false,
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

const STORAGE_KEY = 'rl-playground-training-state';

const getInitialState = (): TrainingState => {
  try {
    const stored = localStorage.getItem(STORAGE_KEY);
    if (stored) {
      const parsedState = JSON.parse(stored);
      // Merge with defaults to ensure all properties exist
      return {
        isTraining: false, // Always start with training stopped
        isPaused: false,
        sessionId: null, // Don't persist session IDs
        metrics: { ...initialMetrics, ...parsedState.metrics },
        selectedEnvironment: parsedState.selectedEnvironment || 'CartPole-v1',
        selectedAlgorithm: parsedState.selectedAlgorithm || 'DQN',
        demo: { ...initialDemoState, ...parsedState.demo, isDemoActive: false } // Always start with demo stopped
      };
    }
  } catch (error) {
    console.warn('Failed to load training state from localStorage:', error);
  }

  // Return default state if no stored state or error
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

export const useTrainingState = () => {
  const [state, setState] = useState<TrainingState>(getInitialState);

  // Persist selected environment and algorithm to localStorage whenever they change
  useEffect(() => {
    try {
      const stateToSave = {
        selectedEnvironment: state.selectedEnvironment,
        selectedAlgorithm: state.selectedAlgorithm,
        metrics: state.metrics,
        demo: {
          ...state.demo,
          isDemoActive: false, // Don't persist active demo state
          isPaused: false
        }
      };
      localStorage.setItem(STORAGE_KEY, JSON.stringify(stateToSave));
      console.log('[useTrainingState] Persisted to localStorage:', { 
        environment: state.selectedEnvironment, 
        algorithm: state.selectedAlgorithm 
      });
    } catch (error) {
      console.warn('Failed to save training state to localStorage:', error);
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
      metrics: {
        ...initialMetrics,
        // Keep selected algorithm and environment
      },
      demo: initialDemoState
    }));
  }, []);

  // Demo control functions
  const startDemo = useCallback((episodeSelection: number | 'best' | 'latest' | 'random' = 'latest', totalEpisodes: number = 0, totalSteps: number = 0) => {
    setState(prev => ({
      ...prev,
      demo: {
        ...prev.demo,
        isDemoActive: true,
        isPaused: false,
        selectedEpisode: episodeSelection,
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

  const updateMetrics = useCallback((newMetrics: Partial<TrainingMetrics>) => {
    setState(prev => {
      const updatedMetrics = { ...prev.metrics, ...newMetrics };

      // Update episode rewards array and best episode tracking
      if (newMetrics.episode !== undefined && newMetrics.reward !== undefined) {
        // Backend episode numbers are 1-based; chart arrays are 0-based.
        // Using the episode number directly as an index used to create a
        // synthetic zero-reward episode at index 0 and shift every real
        // reward one slot to the right, distorting the reward/cumulative
        // charts.  Convert to a 0-based index first (matches the
        // TrainingContext implementation).
        const episodeIndex = Math.max(0, newMetrics.episode - 1);
        const episodeRewards = [...updatedMetrics.episodeRewards];

        // Ensure array is large enough
        while (episodeRewards.length <= episodeIndex) {
          episodeRewards.push(0);
        }

        episodeRewards[episodeIndex] = newMetrics.reward;

        // Update other arrays to match episode count
        const losses = [...updatedMetrics.losses];
        const epsilonValues = [...updatedMetrics.epsilonValues];
        const episodeLengths = [...updatedMetrics.episodeLengths];
        const cumulativeRewards = [...updatedMetrics.cumulativeRewards];
        const movingAverages = [...updatedMetrics.movingAverages];

        // Ensure all arrays are the same length
        while (losses.length <= episodeIndex) losses.push(newMetrics.loss || 0);
        while (epsilonValues.length <= episodeIndex) epsilonValues.push(0.1); // Default epsilon
        while (episodeLengths.length <= episodeIndex) episodeLengths.push(100); // Default length
        while (cumulativeRewards.length <= episodeIndex) cumulativeRewards.push(0);
        while (movingAverages.length <= episodeIndex) movingAverages.push(0);

        // Calculate cumulative reward
        if (episodeIndex > 0) {
          cumulativeRewards[episodeIndex] = (cumulativeRewards[episodeIndex - 1] || 0) + newMetrics.reward;
        } else {
          cumulativeRewards[episodeIndex] = newMetrics.reward;
        }

        // Calculate moving average (last 10 episodes)
        const start = Math.max(0, episodeIndex - 9);
        const recentRewards = episodeRewards.slice(start, episodeIndex + 1);
        movingAverages[episodeIndex] = recentRewards.reduce((a, b) => a + b, 0) / recentRewards.length;

        // Update current episode loss and epsilon if provided
        if (newMetrics.loss !== undefined) {
          losses[episodeIndex] = newMetrics.loss;
        }

        // Find best episode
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

        // Update available episodes for demo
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
    console.log('[useTrainingState] Selecting environment:', environment);
    setState(prev => ({
      ...prev,
      selectedEnvironment: environment
    }));
  }, []);

  const selectAlgorithm = useCallback((algorithm: string) => {
    console.log('[useTrainingState] Selecting algorithm:', algorithm);
    setState(prev => ({
      ...prev,
      selectedAlgorithm: algorithm
    }));
  }, []);

  const setSessionId = useCallback((sessionId: string | null) => {
    setState(prev => ({
      ...prev,
      sessionId
    }));
  }, []);

  return {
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
    // Demo controls
    startDemo,
    pauseDemo,
    resumeDemo,
    stopDemo,
    setDemoSpeed,
    updateDemoProgress,
    setSelectedEpisode
  };
};
