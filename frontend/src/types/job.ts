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
  /** Step budget. When set, `episodes` is not the stopping criterion and must not be used as a denominator. */
  totalTimesteps?: number | null;
}

/** Percent complete (0-100), or null when it cannot be measured honestly. */
export function jobProgressPercent(job: Job): number | null {
  if (job.status === 'completed') return 100;
  if (job.totalTimesteps) {
    // Step-budget jobs only report episodes; estimate from the worker's time/ETA instead.
    const eta = job.estimatedTimeRemaining ?? 0;
    if (job.timeElapsed > 0 && eta > 0) return Math.min(99, (job.timeElapsed / (job.timeElapsed + eta)) * 100);
    return null;
  }
  return job.episodes > 0 ? Math.min(100, (job.currentEpisode / job.episodes) * 100) : null;
}

/** "12 / 50" for episode-budget jobs, "186 episodes · 20,000-step budget" for step-budget jobs. */
export function jobEpisodeLabel(job: Job): string {
  if (job.totalTimesteps) return `${job.currentEpisode} episodes · ${job.totalTimesteps.toLocaleString()}-step budget`;
  return `${job.currentEpisode} / ${job.episodes}`;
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
