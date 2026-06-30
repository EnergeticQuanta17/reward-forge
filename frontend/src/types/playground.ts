// Agent Playground Type Definitions

export interface Agent {
  agentId: string;
  name: string;
  algorithm: string;
  environment: string;
  modelPath: string;
  trainingDate: string;
  baselineMetrics: {
    avgReward: number;
    successRate: number;
    avgEpisodeLength: number;
  };
  normalizationParams: {
    obsMean: number[];
    obsStd: number[];
  };
}

export interface PhysicsConfig {
  gravity: number;
  friction: number;
  wind: { x: number; y: number; z: number };
  simulationSpeed: number;
}

export interface RandomForceConfig {
  enabled: boolean;
  frequency: number;
  magnitude: number;
  direction: 'random' | 'up' | 'down' | 'left' | 'right';
}

export interface SensorNoiseConfig {
  enabled: boolean;
  level: number;
  type: 'gaussian' | 'uniform';
}

export interface PerturbationsConfig {
  randomForce: RandomForceConfig;
  sensorNoise: SensorNoiseConfig;
  actionDelay?: {
    enabled: boolean;
    delayMs: number;
  };
}

export interface Obstacle {
  id: string;
  type: 'box' | 'sphere' | 'cylinder' | 'wall';
  position: { x: number; y: number; z: number };
  size?: { x: number; y: number; z: number };
  radius?: number;
  color: string;
}

export interface TerrainConfig {
  mode: 'flat' | 'slope' | 'stairs' | 'bumpy';
  slopeAngle?: number;
}

export interface EnvironmentConfiguration {
  baseEnvironmentXML: string;
  physics: PhysicsConfig;
  perturbations: PerturbationsConfig;
  obstacles: Obstacle[];
  terrain: TerrainConfig;
}

export interface EpisodeResult {
  episodeNum: number;
  reward: number;
  length: number;
  success: boolean;
  failureReason?: string;
}

export interface SimulationState {
  isRunning: boolean;
  currentEpisode: number;
  currentStep: number;
  currentReward: number;
  episodeHistory: EpisodeResult[];
  robustnessScore: number;
}

export interface SuccessCriteria {
  minSteps?: number;
  minReward?: number;
  targetPosition?: { x: number; y: number; z: number };
}

export interface Challenge {
  challengeId: string;
  name: string;
  description: string;
  creator: string;
  creatorAvatar?: string;
  difficulty: 1 | 2 | 3 | 4 | 5;
  config: EnvironmentConfiguration;
  successCriteria: SuccessCriteria;
  attempts: number;
  successRate: number;
  tags: string[];
  createdAt: string;
  baseEnvironment: string;
}

export interface LeaderboardEntry {
  rank: number;
  userId: string;
  username: string;
  agentName: string;
  algorithm: string;
  score: number;
  timestamp: string;
}

export interface RecentAttempt {
  userId: string;
  username: string;
  timestamp: string;
  success: boolean;
  stepsCompleted: number;
}
