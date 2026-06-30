/**
 * Multi-Agent RL Type Definitions
 *
 * Type definitions for multi-agent reinforcement learning features.
 * These types extend the existing single-agent types to support
 * multi-agent training, analysis, and visualization.
 */

// ==================== Core Types ====================

export type TrainingMode = 'single-agent' | 'multi-agent' | 'population';

export type AgentType = 'homogeneous' | 'heterogeneous';

export type ScenarioType = 'cooperative' | 'competitive' | 'mixed' | 'single-agent';

export type AgentStatus = 'active' | 'done' | 'crashed' | 'inactive';

// ==================== Agent Configuration ====================

export interface TeamStructure {
  teamId: string;
  agentIds: string[];
  teamColor: string;  // Hex color for visualization
  isAdversary: boolean;
}

export interface MultiAgentConfig {
  numAgents: number;
  agentType: AgentType;
  scenarioType: ScenarioType;
  teamStructure?: TeamStructure[];
  communicationEnabled: boolean;
}

// ==================== Agent Metrics ====================

export interface AgentMetrics {
  agentId: string;
  episodeReward: number;
  actionsTaken: number;
  currentAction: string | number | null;
  status: AgentStatus;

  // Additional metrics
  averageRewardPerStep: number;
  episodeLength: number;
  collisionCount?: number;
  successCount?: number;
}

export interface TeamMetrics {
  teamId: string;
  agentIds: string[];
  teamReward: number;
  teamSuccess: boolean;
  coordinationScore: number;
}

// ==================== Episode Data ====================

export interface MultiAgentEpisodeData {
  episode: number;
  timestamp: number;

  // Per-agent metrics
  agentMetrics: Record<string, AgentMetrics>;

  // Team metrics (if applicable)
  teamMetrics?: Record<string, TeamMetrics>;

  // Global metrics
  globalReward: number;
  episodeLength: number;
  success: boolean;

  // Coordination metrics
  coordinationScore: number;
  interactionCount: number;
}

export interface MultiAgentStepData {
  step: number;
  observations: Record<string, any>;
  actions: Record<string, any>;
  rewards: Record<string, number>;
  dones: Record<string, boolean>;
  truncated: Record<string, boolean>;
  infos: Record<string, any>;

  // Optional communication
  communications?: Record<string, any>;
}

// ==================== Coordination Metrics ====================

export interface InteractionHeatmap {
  agentIds: string[];
  matrix: number[][];  // Interaction frequency matrix
}

export interface CoordinationMetrics {
  interactionHeatmap: InteractionHeatmap;
  cooperationScore: number;

  // Communication metrics (if applicable)
  messageCount?: Record<string, number>;  // {agentId: count}
  communicationGraph?: Record<string, number>;  // {`${sender}-${receiver}`: count}

  // Spatial metrics
  averageDistance?: number;
  proximityEvents?: number;

  // Role specialization
  roleAssignments?: Record<string, string>;  // {agentId: roleName}
}

// ==================== Training Updates ====================

export interface MultiAgentTrainingUpdate {
  episode: number;
  totalEpisodes: number;

  // Global metrics
  globalReward: number;
  averageGlobalReward: number;
  bestGlobalReward: number;

  // Per-agent metrics
  agentMetrics: Record<string, AgentMetrics>;

  // Team metrics
  teamMetrics?: Record<string, TeamMetrics>;

  // Coordination
  coordinationScore: number;

  // Training progress
  progressPercentage: number;
  elapsedTimeSeconds: number;
  estimatedTimeRemainingSeconds: number;
}

// ==================== Explainable AI (Multi-Agent) ====================

export interface MultiAgentExplanation {
  agentId: string;
  step: number;

  // Own decision
  chosenAction: any;
  confidenceScore: number;

  // Algorithm-specific values
  qValues?: number[];
  policyProbs?: number[];
  valueEstimate?: number;

  // Multi-agent context
  otherAgentsObserved: Record<string, Record<string, any>>;

  // Reasoning
  coordinationReasoning: string;
  teamContext: string;

  // Action ranking
  topActions: Array<{
    action: any;
    value: number;
    reasoning: string;
  }>;

  // Communication (if applicable)
  messagesSent?: string[];
  messagesReceived?: string[];
}

export interface MultiAgentEpisodeExplanation {
  episodeId: number;
  totalSteps: number;
  totalReward: number;
  agentIds: string[];

  // Steps with explanations per agent
  steps: MultiAgentStepData[];
  explanations: Record<string, MultiAgentExplanation[]>;  // {agentId: [explanations]}

  // Metadata
  observationSpaces: Record<string, any>;
  actionSpaces: Record<string, any>;
}

// ==================== Environment Metadata ====================

export interface MultiAgentEnvironmentInfo {
  id: string;
  name: string;
  framework: string;  // 'pettingzoo', 'vmas', 'smac', etc.
  numAgents: number | [number, number];  // Fixed or range
  numAgentsDisplay: string;
  scenarioType: ScenarioType;
  supportsCommunication: boolean;
  agentType: AgentType;
  hasTeams: boolean;
  description: string;
}

// ==================== Training State Extension ====================

// This extends the existing TrainingState from TrainingContext
export interface MultiAgentTrainingState {
  mode: TrainingMode;
  multiAgentConfig?: MultiAgentConfig;

  // Per-agent metrics
  agentMetrics: Record<string, AgentMetrics>;

  // Team metrics
  teamMetrics?: Record<string, TeamMetrics>;

  // Coordination metrics
  coordinationScore: number;
  coordinationHistory: CoordinationMetrics[];
}

// ==================== WebSocket Messages ====================

export interface MultiAgentTrainingUpdateMessage {
  type: 'multi_agent_training_update';
  timestamp: string;
  data: MultiAgentTrainingUpdate;
}

export interface AgentMetricsMessage {
  type: 'agent_metrics';
  timestamp: string;
  data: {
    sessionId: string;
    agentMetrics: Record<string, AgentMetrics>;
  };
}

export interface TeamMetricsMessage {
  type: 'team_metrics';
  timestamp: string;
  data: {
    sessionId: string;
    teamMetrics: Record<string, TeamMetrics>;
  };
}

export interface CoordinationMetricsMessage {
  type: 'coordination_metrics';
  timestamp: string;
  data: {
    sessionId: string;
    coordinationMetrics: CoordinationMetrics;
  };
}

// ==================== UI Components Props ====================

export interface AgentConfigPanelProps {
  config: MultiAgentConfig;
  onChange: (config: MultiAgentConfig) => void;
  environmentInfo?: MultiAgentEnvironmentInfo;
}

export interface AgentManagerPanelProps {
  agentMetrics: Record<string, AgentMetrics>;
  teamMetrics?: Record<string, TeamMetrics>;
  selectedAgentId?: string;
  onSelectAgent: (agentId: string) => void;
  onTrackAgent: (agentId: string) => void;
  onExplainAgent: (agentId: string) => void;
}

export interface MultiAgentPerformanceChartsProps {
  data: MultiAgentTrainingUpdate[];
  agentIds: string[];
  selectedAgentIds: string[];
  onToggleAgent: (agentId: string) => void;
}

// ==================== Utility Types ====================

export type AgentIdMap<T> = Record<string, T>;

export interface AgentColor {
  agentId: string;
  color: string;
  teamId?: string;
}

// ==================== Backward Compatibility ====================

// Helper type to check if session is multi-agent
export function isMultiAgentSession(mode: TrainingMode): boolean {
  return mode === 'multi-agent' || mode === 'population';
}

// Helper to get agent count display
export function getAgentCountDisplay(
  mode: TrainingMode,
  numAgents: number
): string {
  if (mode === 'single-agent') {
    return '1 Agent';
  }
  return `${numAgents} Agents`;
}
