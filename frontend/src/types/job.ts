export type JobStatus = 'queued' | 'running' | 'paused' | 'completed' | 'failed';

export type JobPriority = 'low' | 'normal' | 'high';

export interface Job {
  id: string;
  name: string;
  environment: string;
  algorithm: string;
  status: JobStatus;
  priority: JobPriority;
  episodes: number;
  currentEpisode: number;
  bestReward: number;
  averageReward: number;
  timeElapsed: number; // seconds
  estimatedTimeRemaining?: number; // seconds
  createdAt: string;
  startedAt?: string;
  completedAt?: string;
  errorMessage?: string;
  hyperparameters?: Record<string, any>;
  logs?: string[];
  sessionId?: string;
  // Fields emitted by backend Job.to_dict() that were missing
  queuePosition?: number;
  rqJobId?: string;
  videoPath?: string;
  modelPath?: string;
  metricsPath?: string;
}

export interface CreateJobRequest {
  name: string;
  environment: string;
  algorithm: string;
  episodes: number;
  priority: JobPriority;
  hyperparameters?: Record<string, any>;
  runWithSeeds?: boolean;
  saveCheckpoints?: boolean;
  autoArchive?: boolean;
}

export interface QueueStats {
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
}
