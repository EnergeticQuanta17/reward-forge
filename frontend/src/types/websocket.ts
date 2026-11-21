// WebSocket Message Type Definitions

export interface BaseWebSocketMessage {
  type: string;
  timestamp: string;
  data: any;
}

// Outgoing message type (without timestamp - added by server)
export interface OutgoingWebSocketMessage {
  type: string;
  data: any;
  timestamp?: string;
}

export interface TrainingStartSuccessMessage extends BaseWebSocketMessage {
  type: 'training_start_success';
  data: {
    session_id: string;
    environment?: string;
    algorithm?: string;
    hyperparameters?: {
      learning_rate: number;
      batch_size: number;
      epsilon: number;
    };
  };
}

export interface TrainingUpdateMessage extends BaseWebSocketMessage {
  type: 'training_update';
  data: {
    session_id: string;
    episode: number;
    total_episodes: number;
    current_reward: number;
    average_reward: number;
    best_reward: number;
    loss?: number;
    epsilon?: number;
    progress_percentage: number;
    elapsed_time_seconds: number;
    estimated_time_remaining_seconds: number;
  };
}

export interface TrainingCompleteMessage extends BaseWebSocketMessage {
  type: 'training_complete' | 'training_completed';
  data: {
    session_id: string;
    total_episodes?: number;
    final_average_reward?: number;
    best_reward?: number;
    total_training_time_seconds?: number;
    // Alternative structure from your backend
    final_metrics?: {
      episodes_completed: number;
      total_steps: number;
      final_reward: number;
      average_reward: number;
      best_reward: number;
    };
    total_time?: number;
  };
}

export interface TrainingStoppedMessage extends BaseWebSocketMessage {
  type: 'training_stopped';
  data: {
    session_id: string;
    reason: 'user_requested' | 'error' | 'system_shutdown';
    episodes_completed: number;
    last_reward: number;
    can_resume: boolean;
  };
}

export interface TrainingPausedMessage extends BaseWebSocketMessage {
  type: 'training_paused';
  data: {
    session_id: string;
    paused_at: string;
  };
}

export interface TrainingResumedMessage extends BaseWebSocketMessage {
  type: 'training_resumed';
  data: {
    session_id: string;
    resumed_at: string;
  };
}

export interface TrainingPauseSuccessMessage extends BaseWebSocketMessage {
  type: 'training_pause_success';
  data: {
    session_id: string;
    paused: boolean;
  };
}

export interface TrainingResumeSuccessMessage extends BaseWebSocketMessage {
  type: 'training_resume_success';
  data: {
    session_id: string;
    resumed: boolean;
  };
}

export interface TrainingErrorMessage extends BaseWebSocketMessage {
  type: 'error';
  data: {
    session_id: string;
    error_code: string;
    message: string;
    details?: string;
    retry_possible: boolean;
  };
}

export interface TrainingFailedMessage extends BaseWebSocketMessage {
  type: 'training_failed';
  data: {
    session_id: string;
    error: string;
    message?: string;
    details?: string;
  };
}

export interface DemoStartedMessage extends BaseWebSocketMessage {
  type: 'demo_started' | 'demo_start_success';
  data: {
    session_id: string;
    run_id?: string;
    run_index?: number;
    total_runs?: number;
    episodes?: number;
    total_episodes?: number;
    fps?: number;
    environment?: string;
    model_path?: string;
    selected_episode?: number | 'best' | 'latest' | 'random';
    source_training_episode?: number;
    source_training_episode_reward?: number;
  };
}

export interface DemoFrameMessage extends BaseWebSocketMessage {
  type: 'demo_frame';
  data: {
    session_id: string;
    episode: number;
    step: number;
    reward: number;
    cumulative_reward: number;
    total_reward?: number;
    frame: string; // Base64 encoded image data
    frame_width?: number;
    frame_height?: number;
    done?: boolean;
    total_steps?: number;
    run_id?: string;
    run_index?: number;
    total_runs?: number;
    action?: string;
    observation_shape?: string;
  };
}

export interface DemoCompletedMessage extends BaseWebSocketMessage {
  type: 'demo_completed';
  data: {
    session_id: string;
    run_id?: string;
    total_episodes: number;
    average_reward: number;
    best_reward: number;
    total_steps: number;
    episode_rewards?: number[];
    completion_time?: number;
  };
}

export interface DemoPausedMessage extends BaseWebSocketMessage {
  type: 'demo_paused';
  data: {
    session_id: string;
    paused_at: string;
    current_episode: number;
    current_step: number;
  };
}

export interface DemoResumedMessage extends BaseWebSocketMessage {
  type: 'demo_resumed';
  data: {
    session_id: string;
    resumed_at: string;
    current_episode: number;
    current_step: number;
  };
}

export interface DemoSpeedChangedMessage extends BaseWebSocketMessage {
  type: 'demo_speed_changed';
  data: {
    session_id: string;
    new_speed: number;
    fps: number;
  };
}

export interface DemoStoppedMessage extends BaseWebSocketMessage {
  type: 'demo_stopped';
  data: {
    session_id: string;
    reason: 'user_requested' | 'error' | 'completed';
    episodes_completed: number;
    final_episode?: number;
    final_step?: number;
  };
}

// Job Queue Messages
export interface JobCreatedMessage extends BaseWebSocketMessage {
  type: 'job_created';
  data: {
    id: string;
    name: string;
    environment: string;
    algorithm: string;
    status: 'queued' | 'running' | 'paused' | 'completed' | 'failed';
    priority: 'low' | 'normal' | 'high';
    episodes: number;
    currentEpisode: number;
    bestReward: number;
    averageReward: number;
    timeElapsed: number;
    estimatedTimeRemaining?: number;
    createdAt: string;
    startedAt?: string;
    completedAt?: string;
    errorMessage?: string;
    hyperparameters?: Record<string, any>;
    sessionId?: string;
    queuePosition: number;
  };
}

export interface JobsListMessage extends BaseWebSocketMessage {
  type: 'jobs_list';
  data: {
    jobs: Array<{
      id: string;
      name: string;
      environment: string;
      algorithm: string;
      status: 'queued' | 'running' | 'paused' | 'completed' | 'failed';
      priority: 'low' | 'normal' | 'high';
      episodes: number;
      currentEpisode: number;
      bestReward: number;
      averageReward: number;
      timeElapsed: number;
      estimatedTimeRemaining?: number;
      createdAt: string;
      startedAt?: string;
      completedAt?: string;
      errorMessage?: string;
      hyperparameters?: Record<string, any>;
      sessionId?: string;
      queuePosition: number;
    }>;
    total: number;
  };
}

export interface JobUpdatedMessage extends BaseWebSocketMessage {
  type: 'job_updated';
  data: {
    id: string;
    name: string;
    environment: string;
    algorithm: string;
    status: 'queued' | 'running' | 'paused' | 'completed' | 'failed';
    priority: 'low' | 'normal' | 'high';
    episodes: number;
    currentEpisode: number;
    bestReward: number;
    averageReward: number;
    timeElapsed: number;
    estimatedTimeRemaining?: number;
    createdAt: string;
    startedAt?: string;
    completedAt?: string;
    errorMessage?: string;
    hyperparameters?: Record<string, any>;
    sessionId?: string;
    queuePosition: number;
  };
}

export interface JobDeletedMessage extends BaseWebSocketMessage {
  type: 'job_deleted';
  data: {
    job_id: string;
    success: boolean;
  };
}

export interface JobsReorderedMessage extends BaseWebSocketMessage {
  type: 'jobs_reordered';
  data: {
    success: boolean;
    job_order: string[];
  };
}

export interface QueueStatsMessage extends BaseWebSocketMessage {
  type: 'queue_stats';
  data: {
    queuedCount: number;
    runningCount: number;
    pausedCount: number;
    completedCount: number;
    failedCount: number;
    totalCount: number;
    maxConcurrent: number;
    gpuUsage: number;
    cpuCores: number;
    cpuPerCoreUsage: number[];
  };
}

export interface CompletedJobsClearedMessage extends BaseWebSocketMessage {
  type: 'completed_jobs_cleared';
  data: {
    count: number;
  };
}

export type WebSocketMessage =
  | TrainingStartSuccessMessage
  | TrainingUpdateMessage
  | TrainingCompleteMessage
  | TrainingStoppedMessage
  | TrainingPausedMessage
  | TrainingResumedMessage
  | TrainingPauseSuccessMessage
  | TrainingResumeSuccessMessage
  | TrainingErrorMessage
  | TrainingFailedMessage
  | DemoStartedMessage
  | DemoFrameMessage
  | DemoCompletedMessage
  | DemoPausedMessage
  | DemoResumedMessage
  | DemoSpeedChangedMessage
  | DemoStoppedMessage
  | JobCreatedMessage
  | JobsListMessage
  | JobUpdatedMessage
  | JobDeletedMessage
  | JobsReorderedMessage
  | QueueStatsMessage
  | CompletedJobsClearedMessage
  | BaseWebSocketMessage; // Fallback for unknown message types
