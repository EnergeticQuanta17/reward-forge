/**
 * Utility functions for accessing algorithm configuration
 */

import algorithmConfig from '@/config/algorithm-config.json';

export interface HyperparameterConfig {
  name: string;
  displayName: string;
  symbol: string;
  label: string;
  description: string;
  type: 'number' | 'integer';
  default: number;
  min: number;
  max: number;
  step: number;
  color: string;
  category: string;
  fullWidth?: boolean;
}

export interface AlgorithmConfig {
  id: string;
  name: string;
  shortName: string;
  description: string;
  category: string;
  actionSpaceTypes: string[];
  hyperparameters: Record<string, HyperparameterConfig>;
}

export type AlgorithmId = 'DQN' | 'PPO' | 'A2C' | 'SAC';

/**
 * Get configuration for a specific algorithm
 */
export function getAlgorithmConfig(algorithmId: AlgorithmId): AlgorithmConfig | undefined {
  return algorithmConfig.algorithms[algorithmId] as AlgorithmConfig | undefined;
}

/**
 * Get all available algorithms
 */
export function getAllAlgorithms(): Record<AlgorithmId, AlgorithmConfig> {
  return algorithmConfig.algorithms as Record<AlgorithmId, AlgorithmConfig>;
}

/**
 * Get all algorithm IDs
 */
export function getAlgorithmIds(): AlgorithmId[] {
  return Object.keys(algorithmConfig.algorithms) as AlgorithmId[];
}

/**
 * Get hyperparameters for a specific algorithm
 */
export function getHyperparameters(algorithmId: AlgorithmId): Record<string, HyperparameterConfig> | undefined {
  const config = getAlgorithmConfig(algorithmId);
  return config?.hyperparameters;
}

/**
 * Get default hyperparameter values for a specific algorithm
 */
export function getDefaultHyperparameters(algorithmId: AlgorithmId): Record<string, number> {
  const hyperparameters = getHyperparameters(algorithmId);
  if (!hyperparameters) return {};

  const defaults: Record<string, number> = {};
  Object.entries(hyperparameters).forEach(([key, config]) => {
    defaults[key] = config.default;
  });
  return defaults;
}

/**
 * Get all default hyperparameters for all algorithms
 */
export function getAllDefaultHyperparameters(): Record<AlgorithmId, Record<string, number>> {
  const allDefaults: Record<string, Record<string, number>> = {};

  getAlgorithmIds().forEach(algorithmId => {
    allDefaults[algorithmId] = getDefaultHyperparameters(algorithmId);
  });

  return allDefaults as Record<AlgorithmId, Record<string, number>>;
}

/**
 * Validate hyperparameter value against config constraints
 */
export function validateHyperparameter(
  algorithmId: AlgorithmId,
  paramName: string,
  value: number
): { valid: boolean; error?: string } {
  const config = getHyperparameters(algorithmId)?.[paramName];

  if (!config) {
    return { valid: false, error: `Unknown hyperparameter: ${paramName}` };
  }

  if (!Number.isFinite(value)) {
    return { valid: false, error: 'Enter a finite number' };
  }

  if (config.type === 'integer' && !Number.isInteger(value)) {
    return { valid: false, error: 'Enter a whole number' };
  }

  if (value < config.min) {
    return { valid: false, error: `Value must be at least ${config.min}` };
  }

  if (value > config.max) {
    return { valid: false, error: `Value must be at most ${config.max}` };
  }

  return { valid: true };
}

/**
 * Format hyperparameter value for display
 */
export function formatHyperparameterValue(value: number, type: 'number' | 'integer'): string {
  if (type === 'integer') {
    return Math.round(value).toString();
  }

  // For numbers, use appropriate precision based on magnitude
  if (value < 0.001) {
    return value.toExponential(2);
  } else if (value < 1) {
    return value.toFixed(4);
  } else {
    return value.toFixed(2);
  }
}
