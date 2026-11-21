"""Throughput benchmark for forge training settings (device x n_envs x vec-env type).

Measures SB3 PPO env-steps/second with the same env construction as forge jobs (optionally with a
reward-expression wrapper, which costs real CPU per step). It reports speed only -- no fitness --
so its numbers are machine-tuning data, not results for the README/showcase.

Usage (from backend/):
    python scripts/bench_forge_training.py --env Hopper-v5 --steps 50000 \
        --n-envs 1 4 8 16 --devices cpu cuda
    python scripts/bench_forge_training.py --env HalfCheetah-v5 --expression "obs[0]" --vec subproc
"""
import argparse
import os
import sys
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import PPO  # noqa: E402

from training.compute import (  # noqa: E402
    make_training_vec_env, release_training_resources, resolve_device, resolve_vec_env_type,
    scaled_rollout_params,
)


def run(env_id, steps, n_envs, device, vec, expression):
    policy = None
    if expression:
        from rewards.policy_manager import RewardPolicy, RewardRule
        policy = RewardPolicy(id="bench", name="bench", environment_id=env_id, base_reward_mode="add",
                              rules=[RewardRule(id="t", name="t", observation="", condition="Expression",
                                                expression=expression, reward=0.1)])
    vec_type = resolve_vec_env_type(env_id, n_envs, vec)
    venv = make_training_vec_env(env_id, n_envs, vec_type, reward_policy=policy, env_config={})
    params = scaled_rollout_params("PPO", n_envs, {})
    dev = resolve_device(device)
    model = PPO("MlpPolicy", venv, seed=0, device=dev, verbose=0, **params)
    t0 = time.perf_counter()
    model.learn(total_timesteps=steps)
    dt = time.perf_counter() - t0
    venv.close()
    del model
    release_training_resources()
    return dev, vec_type, params.get("n_steps", 2048), steps / dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="Hopper-v5")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--n-envs", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--devices", nargs="+", default=["cpu", "auto"])
    ap.add_argument("--vec", default="auto", choices=["auto", "dummy", "subproc"])
    ap.add_argument("--expression", default="", help="optional reward expression, e.g. 'obs[0]'")
    a = ap.parse_args()
    print(f"{'env':<16}{'device':<8}{'n_envs':>7}{'vec':>9}{'n_steps':>9}{'steps/s':>10}")
    for device in a.devices:
        for n in a.n_envs:
            dev, vt, ns, sps = run(a.env, a.steps, n, device, a.vec, a.expression)
            print(f"{a.env:<16}{dev:<8}{n:>7}{vt:>9}{ns:>9}{sps:>10.0f}", flush=True)


if __name__ == "__main__":
    main()
