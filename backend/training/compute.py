"""Compute settings for forge training: device, parallel envs, vec-env type, resource release.

Everything here is driven by environment variables so the Mac/CPU dev path keeps its current
behaviour (1 env, SB3's default device) unless the workstation opts in:

    FORGE_DEVICE        auto | cuda | cpu | mps     (default: auto -> cuda if available, else cpu)
    FORGE_N_ENVS        integer | auto              (default: 1 = current single-env behaviour)
    FORGE_VEC_ENV       auto | dummy | subproc      (default: auto)
    FORGE_TORCH_THREADS integer                     (default: unset = torch's own default)
    FORGE_WORKERS_HINT  integer                     (used by FORGE_N_ENVS=auto; default 1)

Only forge-tagged jobs (search, validation and baseline alike) use these settings, so the
treatment and the baseline of a forge always train with identical compute settings.

Honest performance note: SB3 PPO with a small ``MlpPolicy`` (64x64) is usually as fast or
faster on CPU than on a GPU. The bottleneck for these envs is CPU-side env stepping (MuJoCo
physics + the Python reward-expression interpreter + SB3's per-step Python callback), so the
speedup comes from ``FORGE_N_ENVS`` across cores, not from CUDA. Use
``scripts/bench_forge_training.py`` on the target machine to choose ``FORGE_DEVICE``.
"""
from __future__ import annotations

import gc
import logging
import os
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

# PPO's rollout size with the SB3 defaults used by every forge run today (n_steps=2048, 1 env).
# With N envs we keep n_steps * N ~= this, so the number of gradient updates per timestep -- and
# therefore the meaning of SEARCH_TIMESTEPS -- stays the same.
DEFAULT_ROLLOUT_SIZE = 2048
MAX_AUTO_N_ENVS = 16
# Algorithms whose per-env n_steps is rescaled. A2C's tiny n_steps (5) is meant per env, so it
# is left alone; off-policy algorithms have no rollout buffer.
_ROLLOUT_ALGOS = {"PPO"}
# Envs so cheap to step that subprocess IPC costs more than it saves.
_CHEAP_ENV_PREFIXES = ("CartPole", "MountainCar", "Acrobot", "Pendulum", "FrozenLake", "Taxi", "CliffWalking")


@dataclass
class ComputeSettings:
    device: str = "auto"
    n_envs: int = 1
    vec_env: str = "dummy"
    torch_threads: Optional[int] = None
    trainer_backend: str = "sb3"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _mps_available() -> bool:
    try:
        import torch
        return bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except Exception:
        return False


def resolve_device(requested: Optional[str] = None) -> str:
    """Return a concrete torch device string ("cuda", "cpu" or "mps").

    ``auto`` picks CUDA when available, otherwise CPU. MPS is never auto-selected: for the tiny
    MLPs used here it is slower than CPU and SB3 has float64 limitations on it.
    An explicit ``cuda``/``mps`` that is not available falls back to CPU with a warning rather
    than failing a job that would otherwise train fine.
    """
    value = (requested if requested is not None else os.getenv("FORGE_DEVICE", "auto")).strip().lower() or "auto"
    if value.startswith("cuda"):
        if _cuda_available():
            return value  # allows "cuda:1"
        logger.warning("FORGE_DEVICE=%s requested but CUDA is not available; using cpu", value)
        return "cpu"
    if value == "mps":
        if _mps_available():
            return "mps"
        logger.warning("FORGE_DEVICE=mps requested but MPS is not available; using cpu")
        return "cpu"
    if value == "cpu":
        return "cpu"
    if value != "auto":
        logger.warning("Unknown FORGE_DEVICE=%r; using auto", value)
    return "cuda" if _cuda_available() else "cpu"


def resolve_n_envs(requested: Optional[str] = None) -> int:
    """Number of parallel envs per training job (default 1 = current behaviour)."""
    raw = (requested if requested is not None else os.getenv("FORGE_N_ENVS", "1")).strip().lower() or "1"
    if raw == "auto":
        try:
            workers = max(1, int(os.getenv("FORGE_WORKERS_HINT", "1")))
        except ValueError:
            workers = 1
        cores = os.cpu_count() or 1
        return max(1, min(MAX_AUTO_N_ENVS, cores // workers))
    try:
        n = int(raw)
    except ValueError:
        logger.warning("Invalid FORGE_N_ENVS=%r; using 1", raw)
        return 1
    return max(1, min(256, n))


def resolve_vec_env_type(env_id: str, n_envs: int, requested: Optional[str] = None) -> str:
    value = (requested if requested is not None else os.getenv("FORGE_VEC_ENV", "auto")).strip().lower() or "auto"
    if n_envs <= 1:
        return "dummy"
    if value in ("dummy", "subproc"):
        return value
    if value != "auto":
        logger.warning("Unknown FORGE_VEC_ENV=%r; using auto", value)
    return "dummy" if env_id.startswith(_CHEAP_ENV_PREFIXES) else "subproc"


def resolve_torch_threads(requested: Optional[str] = None) -> Optional[int]:
    raw = requested if requested is not None else os.getenv("FORGE_TORCH_THREADS")
    if raw is None or str(raw).strip() == "":
        return None
    try:
        return max(1, int(raw))
    except ValueError:
        logger.warning("Invalid FORGE_TORCH_THREADS=%r; ignoring", raw)
        return None


def compute_settings_for_job(env_id: str) -> ComputeSettings:
    """Resolve the compute settings a forge training job should use."""
    from training.trainer_backends import resolve_trainer_backend

    n_envs = resolve_n_envs()
    return ComputeSettings(
        device=resolve_device(),
        n_envs=n_envs,
        vec_env=resolve_vec_env_type(env_id, n_envs),
        torch_threads=resolve_torch_threads(),
        trainer_backend=resolve_trainer_backend(environment_id=env_id),
    )


def apply_torch_threads(threads: Optional[int]) -> None:
    if not threads:
        return
    try:
        import torch
        torch.set_num_threads(int(threads))
    except Exception as e:  # never fail a job over a tuning knob
        logger.warning("Could not set torch threads to %s: %s", threads, e)


def scaled_rollout_params(algorithm: str, n_envs: int, user_hyperparameters: Dict[str, Any],
                          default_n_steps: int = DEFAULT_ROLLOUT_SIZE) -> Dict[str, Any]:
    """Return overrides that keep the per-update rollout size constant across ``n_envs``.

    Only applies to on-policy algorithms and only when the caller did not set ``n_steps`` itself.
    """
    if n_envs <= 1 or algorithm.upper() not in _ROLLOUT_ALGOS:
        return {}
    if "n_steps" in (user_hyperparameters or {}):
        return {}
    return {"n_steps": max(8, int(round(default_n_steps / n_envs)))}


def make_env_factory(env_id: str, reward_policy: Any = None, env_config: Optional[Dict[str, Any]] = None,
                     env_kwargs: Optional[Dict[str, Any]] = None) -> Callable[[], Any]:
    """Build a picklable factory for one training env, identical to the single-env path:
    ``gym.make`` -> (Tuple-obs flatten) -> ``CustomRewardWrapper`` when a reward policy is given.

    Each parallel env gets its own wrapper instance, so per-episode reward state (prev_obs, term
    totals, fitness step values) is never shared between envs.
    """
    env_kwargs = dict(env_kwargs or {})
    env_config = env_config or {}

    def _factory():
        import gymnasium as gym
        env = gym.make(env_id, **env_kwargs)
        if isinstance(env.observation_space, gym.spaces.Tuple) and all(
                isinstance(s, gym.spaces.Discrete) for s in env.observation_space.spaces):
            from training.environment_manager import FlattenTupleObservationWrapper
            env = FlattenTupleObservationWrapper(env)
        if reward_policy is not None:
            from rewards.env_wrapper import wrap_environment_with_custom_reward
            env = wrap_environment_with_custom_reward(env, reward_policy, env_config)
        return env

    return _factory


def make_training_vec_env(env_id: str, n_envs: int, vec_env_type: str = "dummy", reward_policy: Any = None,
                          env_config: Optional[Dict[str, Any]] = None,
                          env_kwargs: Optional[Dict[str, Any]] = None):
    """Create an SB3 VecEnv with ``n_envs`` independently-wrapped copies of the env.

    Seeding is left to the algorithm: SB3 calls ``vec_env.seed(seed)`` when the model has a seed,
    which gives env i the seed ``seed + i``.
    """
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    fns: List[Callable[[], Any]] = [make_env_factory(env_id, reward_policy, env_config, env_kwargs)
                                    for _ in range(n_envs)]
    if vec_env_type == "subproc" and n_envs > 1:
        import multiprocessing as mp
        # forkserver/spawn avoid inheriting the RQ horse's Redis sockets and torch state; fall back
        # to SB3's choice when unavailable.
        method = "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"
        return SubprocVecEnv(fns, start_method=method)
    return DummyVecEnv(fns)


def release_training_resources(rl_manager: Any = None, session_id: Optional[str] = None) -> Dict[str, Any]:
    """Free a finished training job's memory so a VLM can use the GPU afterwards.

    Closes the model's (possibly subprocess) vec env, drops the model/callback references held by
    the algorithm manager, runs the garbage collector and empties the CUDA caching allocator.
    The RQ work-horse exits after each job anyway (which frees everything), but this keeps
    in-process callers (SimpleWorker, tests, the API server) from holding VRAM.
    Returns a small report (CUDA bytes before/after) for logging.
    """
    report: Dict[str, Any] = {"cuda": False}
    if rl_manager is not None and session_id:
        try:
            algo_mgr = getattr(rl_manager, "algorithm_manager", None)
            model = algo_mgr.get_model(session_id) if algo_mgr else None
            if model is not None:
                try:
                    venv = model.get_env()
                    if venv is not None:
                        venv.close()
                except Exception as e:
                    logger.debug("Vec env close failed for %s: %s", session_id, e)
                del model
            if algo_mgr is not None:
                algo_mgr.delete_model(session_id)
        except Exception as e:
            logger.warning("Could not release model for %s: %s", session_id, e)
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            report["cuda"] = True
            report["allocated_before"] = int(torch.cuda.memory_allocated())
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
            report["allocated_after"] = int(torch.cuda.memory_allocated())
            report["reserved_after"] = int(torch.cuda.memory_reserved())
    except Exception as e:
        logger.debug("CUDA cache release skipped: %s", e)
    return report
