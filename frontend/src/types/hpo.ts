export type HPOStatus = 'idle' | 'queued' | 'running' | 'paused' | 'completed' | 'failed';
export type TrialStatus = 'queued' | 'running' | 'completed' | 'failed' | 'paused';
export type BudgetType = 'trials' | 'time' | 'performance';
export type OptimizationMethod = 'grid' | 'random' | 'bayesian' | 'pbt';
export type DistributionType = 'log' | 'linear' | 'choice' | 'integer';

export interface HPOParameter {
  name: string;
  displayName?: string;
  distribution: DistributionType;
  min?: number;
  max?: number;
  values?: any[];
  step?: number;
}

export interface Trial {
  id: string;
  trial_number: number;
  status: TrialStatus;
  hyperparameters: Record<string, any>;
  reward: number | null;
  duration: number | null;
  error_message: string | null;
  job_id: string;
  started_at?: string;
  completed_at?: string;
}

export interface HPOJob {
  id: string;
  status: HPOStatus;
  environment: string;
  algorithm: string;
  budget_type: BudgetType;
  budget_value: number;
  parallel_workers: number;
  optimization_method: OptimizationMethod;
  parameters: HPOParameter[];
  trials: Trial[];
  best_trial_id: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
  estimated_completion: string | null;
}

export interface ParameterImportance {
  parameter: string;
  importance: number;
}

export interface HPOConfig {
  environment: string;
  algorithm: string;
  budget_type: BudgetType;
  budget_value: number;
  parallel_workers: number;
  optimization_method: OptimizationMethod;
  parameters: HPOParameter[];
  early_stopping: boolean;
  early_stopping_steps: number;
  pruning: boolean;
  metric: 'mean_reward' | 'best_reward' | 'stability';
  fixed_seed: boolean;
  seed?: number;
}
