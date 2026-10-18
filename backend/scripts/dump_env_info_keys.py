"""Dump scalar numeric info keys and action space details for Forge-supported envs."""
import gymnasium as gym
import numpy as np

ENVS = ["CartPole-v1", "LunarLander-v3", "Hopper-v5", "HalfCheetah-v5"]

def main():
    for env_id in ENVS:
        print(f"\n=== {env_id} ===")
        try:
            env = gym.make(env_id)
            obs, info = env.reset(seed=42)
            print("Action space:", env.action_space)
            print("Observation space:", env.observation_space)
            print("Reset info:", info)
            
            action = env.action_space.sample()
            obs, reward, term, trunc, step_info = env.step(action)
            print("Step info keys and values:")
            scalar_info = {}
            for k, v in step_info.items():
                if isinstance(v, (int, float, np.integer, np.floating)):
                    scalar_info[k] = float(v)
                    print(f"  {k} ({type(v).__name__}): {v}")
                elif isinstance(v, np.ndarray) and v.size == 1:
                    scalar_info[k] = float(v.item())
                    print(f"  {k} (1-element ndarray): {v.item()}")
                else:
                    print(f"  [non-scalar] {k}: {type(v)}")
            env.close()
        except Exception as e:
            print(f"Error for {env_id}: {e}")

if __name__ == "__main__":
    main()
