from typing import Dict, Any

# Parameter aliases/mappings for common frontend names
PARAMETER_ALIASES: Dict[str, Dict[str, str]] = {
    "DQN": {
        "epsilon": "exploration_initial_eps",  # Common alias for exploration rate
        "eps": "exploration_initial_eps",
        "exploration_rate": "exploration_initial_eps"
    },
    "PPO": {
        "lr": "learning_rate"
    },
    "A2C": {
        "lr": "learning_rate"
    },
    "SAC": {
        "lr": "learning_rate"
    },
    "TD3": {
        "lr": "learning_rate"
    },
    "DDPG": {
        "lr": "learning_rate"
    }
}

# Algorithm default configurations
ALGORITHM_CONFIGS: Dict[str, Dict[str, Any]] = {
    "DQN": {
        "learning_rate": 1e-4,
        "buffer_size": 1000000,
        "batch_size": 32,
        "gamma": 0.99,
        "exploration_fraction": 0.1,
        "exploration_initial_eps": 1.0,
        "exploration_final_eps": 0.02,
        "target_update_interval": 1000,
        "train_freq": 4,
        "gradient_steps": 1,
        "policy": "MlpPolicy",
        "description": "Deep Q-Network for discrete action spaces",
        "action_space_type": "discrete"
    },
    "PPO": {
        "learning_rate": 3e-4,
        "n_steps": 2048,
        "batch_size": 64,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "clip_range_vf": None,
        "ent_coef": 0.0,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "policy": "MlpPolicy",
        "description": "Proximal Policy Optimization for both discrete and continuous actions",
        "action_space_type": "both"
    },
    "A2C": {
        "learning_rate": 7e-4,
        "n_steps": 5,
        "gamma": 0.99,
        "gae_lambda": 1.0,
        "ent_coef": 0.01,
        "vf_coef": 0.25,
        "max_grad_norm": 0.5,
        "normalize_advantage": False,
        "policy": "MlpPolicy",
        "description": "Advantage Actor-Critic for both discrete and continuous actions",
        "action_space_type": "both"
    },
    "SAC": {
        "learning_rate": 3e-4,
        "buffer_size": 1000000,
        "batch_size": 256,
        "tau": 0.005,
        "gamma": 0.99,
        "train_freq": 1,
        "gradient_steps": 1,
        "ent_coef": "auto",
        "target_update_interval": 1,
        "policy": "MlpPolicy",
        "description": "Soft Actor-Critic for continuous action spaces",
        "action_space_type": "continuous"
    },
    "TD3": {
        "learning_rate": 1e-3,
        "buffer_size": 1000000,
        "batch_size": 100,
        "tau": 0.005,
        "gamma": 0.99,
        "train_freq": 1,
        "gradient_steps": -1,
        "policy_delay": 2,
        "target_policy_noise": 0.2,
        "target_noise_clip": 0.5,
        "policy": "MlpPolicy",
        "description": "Twin Delayed Deep Deterministic Policy Gradient for continuous actions",
        "action_space_type": "continuous"
    },
    "DDPG": {
        "learning_rate": 1e-3,
        "buffer_size": 1000000,
        "batch_size": 100,
        "tau": 0.005,
        "gamma": 0.99,
        "train_freq": 1,
        "gradient_steps": -1,
        "action_noise": None,
        "policy": "MlpPolicy",
        "description": "Deep Deterministic Policy Gradient for continuous actions",
        "action_space_type": "continuous"
    }
}

# Environment categories and metadata
ENVIRONMENT_CATEGORIES = {
    "classic_control": {
        "name": "Classic Control",
        "description": "Simple control problems with continuous or discrete actions",
        "environments": [
            {
                "id": "CartPole-v1",
                "name": "CartPole",
                "description": "Balance a pole on a cart by moving left or right",
                "difficulty": "Easy",
                "action_space": "Discrete(2)",
                "observation_space": "Box(4,)",
                "max_episode_steps": 500
            },
            {
                "id": "MountainCar-v0",
                "name": "Mountain Car",
                "description": "Drive an underpowered car up a steep mountain",
                "difficulty": "Medium",
                "action_space": "Discrete(3)",
                "observation_space": "Box(2,)",
                "max_episode_steps": 200
            },
            {
                "id": "Acrobot-v1",
                "name": "Acrobot",
                "description": "Swing up an underactuated pendulum",
                "difficulty": "Medium",
                "action_space": "Discrete(3)",
                "observation_space": "Box(6,)",
                "max_episode_steps": 500
            },
            {
                "id": "Pendulum-v1",
                "name": "Pendulum",
                "description": "Swing up and balance an inverted pendulum",
                "difficulty": "Medium",
                "action_space": "Box(1,)",
                "observation_space": "Box(3,)",
                "max_episode_steps": 200
            }
        ]
    },
    "box2d": {
        "name": "Box2D Physics",
        "description": "2D physics-based environments",
        "environments": [
            {
                "id": "LunarLander-v3",
                "name": "Lunar Lander",
                "description": "Land a spacecraft on the moon surface",
                "difficulty": "Medium",
                "action_space": "Discrete(4)",
                "observation_space": "Box(8,)",
                "max_episode_steps": 1000
            },
            {
                "id": "BipedalWalker-v3",
                "name": "Bipedal Walker",
                "description": "Teach a bipedal robot to walk",
                "difficulty": "Hard",
                "action_space": "Box(4,)",
                "observation_space": "Box(24,)",
                "max_episode_steps": 1600
            },
            {
                "id": "CarRacing-v3",
                "name": "Car Racing",
                "description": "Drive a car around a racetrack",
                "difficulty": "Hard",
                "action_space": "Box(3,)",
                "observation_space": "Box(96, 96, 3)",
                "max_episode_steps": 1000
            }
        ]
    },
    "toy_text": {
        "name": "Toy Text",
        "description": "Simple text-based environments",
        "environments": [
            {
                "id": "FrozenLake-v1",
                "name": "Frozen Lake",
                "description": "Navigate a frozen lake to reach the goal",
                "difficulty": "Easy",
                "action_space": "Discrete(4)",
                "observation_space": "Discrete(16)",
                "max_episode_steps": 100
            },
            {
                "id": "Taxi-v3",
                "name": "Taxi",
                "description": "Pick up and drop off passengers",
                "difficulty": "Medium",
                "action_space": "Discrete(6)",
                "observation_space": "Discrete(500)",
                "max_episode_steps": 200
            },
            {
                "id": "Blackjack-v1",
                "name": "Blackjack",
                "description": "Play the card game blackjack",
                "difficulty": "Easy",
                "action_space": "Discrete(2)",
                "observation_space": "Tuple(Discrete(32), Discrete(11), Discrete(2))",
                "max_episode_steps": 100
            },
            {
                "id": "CliffWalking-v1",
                "name": "Cliff Walking",
                "description": "Navigate from start to goal while avoiding a cliff",
                "difficulty": "Medium",
                "action_space": "Discrete(4)",
                "observation_space": "Discrete(48)",
                "max_episode_steps": 200
            }
        ]
    },
    "mujoco": {
        "name": "MuJoCo Physics",
        "description": "Advanced 3D physics-based robotic environments",
        "environments": [
            {
                "id": "InvertedPendulum-v5",
                "name": "Inverted Pendulum",
                "description": "MuJoCo version of CartPole with continuous actions",
                "difficulty": "Easy",
                "action_space": "Box(1,)",
                "observation_space": "Box(4,)",
                "max_episode_steps": 1000
            },
            {
                "id": "InvertedDoublePendulum-v5",
                "name": "Inverted Double Pendulum",
                "description": "2-pole variation of CartPole with continuous control",
                "difficulty": "Medium",
                "action_space": "Box(1,)",
                "observation_space": "Box(9,)",
                "max_episode_steps": 1000
            },
            {
                "id": "Reacher-v5",
                "name": "Reacher",
                "description": "2D robotic arm reaching for a target object",
                "difficulty": "Medium",
                "action_space": "Box(2,)",
                "observation_space": "Box(10,)",
                "max_episode_steps": 50
            },
            {
                "id": "Pusher-v5",
                "name": "Pusher",
                "description": "3D robotic arm pushing an object to a goal location",
                "difficulty": "Hard",
                "action_space": "Box(7,)",
                "observation_space": "Box(23,)",
                "max_episode_steps": 100
            },
            {
                "id": "Swimmer-v5",
                "name": "Swimmer",
                "description": "3-link swimming robot moving through 2D fluid",
                "difficulty": "Medium",
                "action_space": "Box(2,)",
                "observation_space": "Box(8,)",
                "max_episode_steps": 1000
            },
            {
                "id": "HalfCheetah-v5",
                "name": "Half Cheetah",
                "description": "2D quadruped robot running forward at high speed",
                "difficulty": "Hard",
                "action_space": "Box(6,)",
                "observation_space": "Box(17,)",
                "max_episode_steps": 1000
            },
            {
                "id": "Hopper-v5",
                "name": "Hopper",
                "description": "2D one-legged robot hopping forward",
                "difficulty": "Hard",
                "action_space": "Box(3,)",
                "observation_space": "Box(11,)",
                "max_episode_steps": 1000
            },
            {
                "id": "Walker2d-v5",
                "name": "Walker2d",
                "description": "2D bipedal robot walking forward",
                "difficulty": "Hard",
                "action_space": "Box(6,)",
                "observation_space": "Box(17,)",
                "max_episode_steps": 1000
            },
            {
                "id": "Humanoid-v5",
                "name": "Humanoid",
                "description": "3D bipedal humanoid robot running forward with 17-DOF control",
                "difficulty": "Expert",
                "action_space": "Box(17,)",
                "observation_space": "Box(348,)",
                "max_episode_steps": 1000
            },
            {
                "id": "HumanoidStandup-v5",
                "name": "Humanoid Standup",
                "description": "3D humanoid robot standing up from the ground",
                "difficulty": "Expert",
                "action_space": "Box(17,)",
                "observation_space": "Box(348,)",
                "max_episode_steps": 1000
            },
            {
                "id": "Ant-v5",
                "name": "Ant",
                "description": "3D quadruped robot learning to coordinate four legs for forward movement",
                "difficulty": "Expert",
                "action_space": "Box(8,)",
                "observation_space": "Box(105,)",
                "max_episode_steps": 1000
            }
        ]
    }
}
