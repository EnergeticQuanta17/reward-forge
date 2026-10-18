const parameterNames: Record<string, string> = {
  learning_rate: "Learning rate",
  gamma: "Discount factor (gamma)",
  target_update_interval: "Target network update interval",
  total_timesteps: "Total training timesteps",
  n_steps: "Rollout steps per update",
  batch_size: "Training batch size",
  n_epochs: "Training epochs per update",
  ent_coef: "Entropy coefficient",
  vf_coef: "Value function loss coefficient",
  clip_range: "Policy clipping range",
  gae_lambda: "Generalized advantage estimation (GAE) lambda",
  max_grad_norm: "Maximum gradient norm",
  tau: "Target network soft-update coefficient (tau)",
  buffer_size: "Replay buffer capacity",
  exploration_fraction: "Exploration schedule fraction",
  exploration_initial_eps: "Initial exploration probability",
  exploration_final_eps: "Final exploration probability",
  train_freq: "Training update frequency",
  gradient_steps: "Gradient steps per update",
  learning_starts: "Steps before learning starts",
  seed: "Random seed",
};

export function parameterName(path: string): string {
  const key = path.split(".").at(-1) ?? path;
  return parameterNames[key] ?? key.replaceAll("_", " ").replace(/^./, c => c.toUpperCase());
}

