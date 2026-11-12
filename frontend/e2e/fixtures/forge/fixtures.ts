export const capabilitiesFixture = {
  environments: ["CartPole-v1", "Hopper-v4", "HalfCheetah-v4", "LunarLander-v3", "Ant-v4"],
  algorithms: ["PPO", "SAC", "TD3", "DQN"],
  presets: ["quick", "standard", "thorough"],
  fitness_aggregates: ["mean", "max", "min", "sum", "final"],
};

export const draftContractFixture = {
  id: "forge-test-123",
  goal: "Keep the pole balanced vertically while staying centered at x=0",
  environment_id: "CartPole-v1",
  algorithm_id: "PPO",
  preset: "quick",
  status: "awaiting_approval",
  created_at: "2026-03-22T10:00:00Z",
  updated_at: "2026-03-22T10:00:00Z",
  current_generation: 0,
  total_generations: 1,
  candidates: [],
  reflections: {},
  contract: {
    interpretation: "Keep the pole balanced vertically while staying centered at x=0",
    fitness: {
      description: "Squared deviation from center x=0 and pole angle theta=0",
      per_step_expression: "-(obs[0]**2 + obs[2]**2)",
      aggregate: "mean",
      direction: "maximize",
      baseline_random_estimate: -0.8,
    },
    candidates: [
      {
        label: "Candidate G0-C1",
        strategy: "Direct quadratic centering penalty",
        base_reward_mode: "replace",
        terms: [
          {
            name: "cart_center",
            expression: "1.0 - (obs[0] ** 2)",
            weight: 1.0,
            intent: "Incentivize staying at x=0",
          },
          {
            name: "pole_upright",
            expression: "cos(obs[2])",
            weight: 1.0,
            intent: "Keep pole angle upright",
          },
        ],
      },
    ],
  },
};

export const activeForgeFixture = {
  id: "forge-test-123",
  goal: "Keep the pole balanced vertically while staying centered at x=0",
  environment_id: "CartPole-v1",
  algorithm_id: "PPO",
  preset: "quick",
  status: "completed",
  headline:
    "Forge reward beat the default reward on fitness: 0.94 vs 0.45 (+108%, 95% CI [+72%, +144%], 5 seeds each).",
  created_at: "2026-03-22T10:00:00Z",
  updated_at: "2026-03-22T10:05:00Z",
  prompt_version: "forge-v1",
  llm_model: "claude-3-5-sonnet",
  usage: {
    total_tokens: 1250,
    cost_usd: 0.0037,
  },
  current_generation: 1,
  total_generations: 1,
  contract: {
    interpretation: "Keep the pole balanced vertically while staying centered at x=0",
    fitness: {
      description: "Squared deviation from center and pole angle",
      per_step_expression: "-(obs[0]**2 + obs[2]**2)",
      aggregate: "mean",
      direction: "maximize",
      baseline_random_estimate: -0.8,
    },
    budget: {
      total_timesteps: 25000,
      max_candidates: 2,
      max_generations: 1,
    },
  },
  candidates: [
    {
      id: "cand_g0_c1",
      forge_id: "forge-test-123",
      generation: 0,
      label: "Candidate G0-C1",
      strategy: "Direct quadratic centering penalty",
      base_reward_mode: "replace",
      terms: [
        {
          name: "cart_center",
          expression: "1.0 - (obs[0] ** 2)",
          weight: 1.0,
          intent: "Incentivize staying at x=0",
        },
        {
          name: "pole_upright",
          expression: "cos(obs[2])",
          weight: 1.0,
          intent: "Keep pole angle upright",
        },
      ],
      status: "evaluated",
      score: 0.94,
      flags: [],
      evaluation: {
        video_url: null,
        fitness_mean: 0.94,
        env_return_mean: 485.0,
      },
    },
    {
      id: "cand_g0_c2",
      forge_id: "forge-test-123",
      generation: 0,
      label: "Candidate G0-C2",
      strategy: "Rapid cart shaking (hacking)",
      base_reward_mode: "replace",
      terms: [
        {
          name: "high_freq_accel",
          expression: "abs(obs[1]) * 5.0",
          weight: 5.0,
          intent: "Over-reward cart acceleration",
        },
      ],
      status: "evaluated",
      score: 0.12,
      flags: [
        {
          code: "oscillation_cheating",
          severity: "high",
          evidence:
            "High frequency velocity oscillation detected without maintaining balance.",
        },
      ],
    },
  ],
  reflections: {
    "0": {
      analysis:
        "Generation 0 produced one highly effective centering reward policy (G0-C1) achieving near-maximum fitness, while catching high frequency oscillation on C2.",
      per_candidate: [
        {
          candidate_id: "cand_g0_c1",
          verdict: "promising",
          reason: "Stable balance at origin",
        },
        {
          candidate_id: "cand_g0_c2",
          verdict: "hacking",
          reason: "Oscillation cheating",
        },
      ],
    },
  },
  validation: {
    baseline: {
      estimate: 0.45,
      confidence_interval: {
        lower: 0.38,
        upper: 0.52,
        level: 0.95,
      },
      claim_ready: true,
      issues: [],
      limitations: [],
    },
    treatment: {
      estimate: 0.94,
      confidence_interval: {
        lower: 0.88,
        upper: 0.98,
        level: 0.95,
      },
      claim_ready: true,
      issues: [],
      limitations: [],
    },
    comparison: {
      estimate: 0.49,
      confidence_interval: {
        lower: 0.36,
        upper: 0.6,
        level: 0.95,
      },
      claim_ready: true,
      paired_training_seeds: 5,
    },
  },
  report: {
    headline:
      "Forge reward beat the default reward on fitness: 0.94 vs 0.45 (+108%, 95% CI [+72%, +144%], 5 seeds each).",
  },
};

export const showcaseFixture = {
  forge_id: "forge-test-showcase",
  goal: "Jump as high as possible while landing stably on feet",
  environment_id: "Hopper-v4",
  algorithm_id: "PPO",
  preset: "standard",
  recorded_at: "2026-03-22",
  headline:
    "Forge reward beat the default reward on max height: 1.42 m vs 0.91 m (+56%, 95% CI [+31%, +80%], 5 seeds each).",
  contract: {
    interpretation:
      "Optimize explosive vertical impulse without compromising stability during landing contact.",
    fitness: {
      description: "Maximum vertical height reached during episode",
      per_step_expression: "obs[0]",
      aggregate: "max",
      direction: "maximize",
    },
  },
  best_candidate: {
    id: "cand_g2_c1",
    label: "Candidate G2-C1",
    generation: 2,
    strategy: "Parabolic leap shaping with landing restitution damping",
    score: 1.42,
    terms: [
      {
        name: "height_bonus",
        expression: "obs[0] * 3.0",
        weight: 3.0,
        intent: "Max height incentive",
      },
      {
        name: "landing_damp",
        expression: "abs(obs[5]) * -0.5",
        weight: 0.5,
        intent: "Soft landing",
      },
    ],
  },
  candidates: [
    {
      id: "cand_g0_c1",
      label: "Candidate G0-C1",
      generation: 0,
      strategy: "Direct vertical velocity reward",
      score: 0.95,
      status: "evaluated",
    },
    {
      id: "cand_g0_c2",
      label: "Candidate G0-C2",
      generation: 0,
      strategy: "Extreme upward torque burst",
      score: null,
      status: "failed",
      flags: [
        {
          code: "force_cheating",
          severity: "high",
          evidence: "Torque saturates upper actuator bounds causing simulator divergence.",
        },
      ],
    },
    {
      id: "cand_g1_c1",
      label: "Candidate G1-C1",
      generation: 1,
      strategy: "Torque-penalized vertical impulse",
      score: 1.18,
      status: "evaluated",
    },
    {
      id: "cand_g2_c1",
      label: "Candidate G2-C1",
      generation: 2,
      strategy: "Parabolic leap shaping with landing restitution damping",
      score: 1.42,
      status: "evaluated",
    },
  ],
  reflections: {
    "0": {
      analysis:
        "Generation 0 uncovered high fitness in C2, but automated telemetry identified actuator force cheating. Generation 1 will constrain torques while keeping vertical takeoff velocity incentives.",
      per_candidate: [
        { candidate_id: "cand_g0_c1", verdict: "promising", reason: "Stable but conservative height" },
        { candidate_id: "cand_g0_c2", verdict: "hacking", reason: "Actuator force saturation" },
      ],
    },
    "1": {
      analysis:
        "Torque limits resolved actuator explosion. Winner G1-C1 achieved 1.18m. Generating refinement candidate with soft-landing penalty for robust multi-seed stability.",
      per_candidate: [
        { candidate_id: "cand_g1_c1", verdict: "promising", reason: "Clean leap trajectory" },
      ],
    },
  },
  validation: {
    baseline: {
      estimate: 0.91,
      confidence_interval: { lower: 0.82, upper: 0.99 },
    },
    treatment: {
      estimate: 1.42,
      confidence_interval: { lower: 1.31, upper: 1.54 },
    },
    comparison: {
      estimate: 0.51,
      confidence_interval: { lower: 0.35, upper: 0.67 },
      paired_training_seeds: 5,
    },
  },
};
