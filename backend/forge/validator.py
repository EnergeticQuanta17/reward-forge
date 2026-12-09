import ast
import concurrent.futures
import logging
import math
import os
from typing import List, Tuple, Dict, Any, Optional

import gymnasium as gym
import numpy as np

from rewards.expression import parse_expression, evaluate_expression, iter_state_refs
from rewards.state_schema import get_schema
from rewards.derived_info import add_derived_info

from rewards.policy_manager import (
    RewardPolicy,
    RewardRule,
    get_reward_policy_manager,
)
from .config import MAX_TERMS_PER_CANDIDATE, MAX_REPAIR_ROUNDS, FORGE_EVAL_MAX_STEPS
from .fitness import compute_fitness
from .models import RewardCandidateDraft, RewardTerm, FitnessSpec
from .prompts import _load_env_reference

logger = logging.getLogger(__name__)


def validate_fitness_static(fitness: FitnessSpec, environment_id: str) -> List[str]:
    """Static check of a fitness expression: validate it as a one-term candidate (named state, obs bounds, info keys).

    Used when only the fitness is edited, so that not-yet-repaired draft candidates (which the orchestrator
    validates and repairs when the search starts) do not block the edit.
    """
    probe = RewardCandidateDraft(label="fitness", strategy="fitness probe",
                                 terms=[RewardTerm(name="fitness_probe", expression=fitness.per_step_expression, weight=1.0)])
    errors = [e.replace("Term 'fitness_probe': ", "Fitness: ") for e in validate_candidate_static(probe, environment_id)]
    # Milestones / exploit checks are probed the same way, one at a time (a bad one is reported by name).
    for kind, items in (("Milestone", fitness.milestones), ("Exploit check", fitness.exploit_checks)):
        for it in items or []:
            p = RewardCandidateDraft(label=kind, strategy=f"{kind} probe",
                                     terms=[RewardTerm(name="probe", expression=it.expression, weight=1.0)])
            errors += [e.replace("Term 'probe': ", f"{kind} '{it.name}': ") for e in validate_candidate_static(p, environment_id)]
    return errors


def validate_candidate_static(candidate: RewardCandidateDraft, environment_id: str) -> List[str]:
    """Perform static syntax and environment variable checks on candidate terms."""
    errors: List[str] = []

    if len(candidate.terms) > MAX_TERMS_PER_CANDIDATE:
        errors.append(f"Candidate has {len(candidate.terms)} terms; maximum allowed is {MAX_TERMS_PER_CANDIDATE}")

    names = set()
    for term in candidate.terms:
        if term.name in names:
            errors.append(f"Duplicate term name: '{term.name}'")
        names.add(term.name)

    ref = _load_env_reference()
    env_info = ref.get("environments", {}).get(environment_id, {})
    from training.trainer_backends import is_gpu_env
    if not env_info and is_gpu_env(environment_id):
        # GPU catalog envs are not in the frontend reference: take the dimensions from the env config.
        try:
            from training.config_loader import get_config_manager
            cfg = get_config_manager().get_environment(environment_id) or {}
            env_info = {"observation": {"shape": cfg.get("observation_space", {}).get("shape", [])},
                        "action": {"shape": cfg.get("action_space", {}).get("shape", [])}}
        except Exception:  # noqa: BLE001
            env_info = {}
    obs_block = env_info.get("observation", env_info.get("observation_space", {}))
    obs_space = obs_block.get("space", obs_block)
    obs_shape = obs_space.get("shape", [])
    obs_dim = obs_space.get("size") or (obs_shape[0] if obs_shape else (len(obs_block.get("variables", [])) or 100))

    act_block = env_info.get("action", env_info.get("action_space", {}))
    act_space = act_block.get("space", act_block)
    act_shape = act_space.get("shape", [])
    act_dim = act_space.get("size") or (act_shape[0] if act_shape else (act_space.get("n", 1) or 10))

    forge_block = env_info.get("forge", {})
    valid_info_keys = {iv["key"] for iv in forge_block.get("infoVariables", [])}

    state_schema = get_schema(environment_id)

    for term in candidate.terms:
        try:
            tree = parse_expression(term.expression)
            if state_schema is not None:
                errors.extend(f"Term '{term.name}': {msg}" for msg in state_schema.validate_tree(tree))
            elif any(True for _ in iter_state_refs(tree)):
                errors.append(f"Term '{term.name}': {environment_id} has no named state variables; use obs[i], action[i] or info[\"key\"]")
            for node in ast.walk(tree):
                if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
                    if node.value.id in ("obs", "prev_obs"):
                        if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int):
                            idx = node.slice.value
                            if idx < 0 or idx >= obs_dim:
                                errors.append(
                                    f"Term '{term.name}': {node.value.id}[{idx}] out of bounds for {environment_id} (size {obs_dim})"
                                )
                    elif node.value.id == "action":
                        if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int):
                            idx = node.slice.value
                            if idx < 0 or idx >= act_dim:
                                errors.append(
                                    f"Term '{term.name}': action[{idx}] out of bounds for {environment_id} (size {act_dim})"
                                )
                    elif node.value.id == "info":
                        if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                            k = node.slice.value
                            if valid_info_keys and k not in valid_info_keys:
                                errors.append(
                                    f"Term '{term.name}': info['{k}'] is not an available info key for {environment_id}. Available keys: {sorted(list(valid_info_keys))}"
                                )
        except Exception as exc:
            errors.append(f"Term '{term.name}': Invalid expression syntax: {exc}")

    return errors


def _run_dry_run_worker(
    terms_dict_list: List[Dict[str, Any]],
    environment_id: str,
    fitness_spec_dict: Optional[Dict[str, Any]],
    num_episodes: int = 3,
    max_steps: int = 200,
) -> Tuple[List[str], List[str], float]:
    """Execute dry-run rollout in worker process."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    errors: List[str] = []
    warnings: List[str] = []

    try:
        env = gym.make(environment_id)
    except Exception as e:
        return [f"Failed to instantiate gym environment {environment_id}: {e}"], [], 0.0
    state_schema = get_schema(environment_id)

    parsed_trees = {}
    for t in terms_dict_list:
        try:
            parsed_trees[t["name"]] = parse_expression(t["expression"])
        except Exception as e:
            env.close()
            return [f"Failed to parse term '{t['name']}': {e}"], [], 0.0

    term_step_errors = {t["name"]: 0 for t in terms_dict_list}
    term_values = {t["name"]: [] for t in terms_dict_list}
    total_steps = 0
    all_fitness_values: List[float] = []

    try:
        for ep in range(num_episodes):
            obs, info = env.reset(seed=100 + ep)
            prev_obs = obs
            ep_trace = []

            for step in range(max_steps):
                total_steps += 1
                action = env.action_space.sample()
                next_obs, reward, terminated, truncated, step_info = env.step(action)

                if not isinstance(step_info, dict):
                    step_info = {}
                add_derived_info(env, step_info)

                # Evaluate terms
                step_total_custom = 0.0
                for t in terms_dict_list:
                    name = t["name"]
                    weight = float(t.get("weight", 1.0))
                    try:
                        ctx = {
                            "obs": next_obs,
                            "prev_obs": prev_obs,
                            # Same shape the training wrapper uses, so action[0] works for Discrete spaces.
                            "action": np.asarray(action).reshape(-1),
                            "info": step_info,
                            "t": float(step + 1),
                            "original_reward": float(reward),
                            "state": state_schema.extract(next_obs, step_info) if state_schema else {},
                        }
                        val = evaluate_expression(parsed_trees[name], ctx)
                        if not math.isfinite(val):
                            term_step_errors[name] += 1
                        else:
                            term_values[name].append(val)
                            step_total_custom += val * weight
                    except Exception:
                        term_step_errors[name] += 1

                if abs(step_total_custom) > 1e4:
                    errors.append(f"Scale explosion: |reward per step| was {abs(step_total_custom):.1f} > 10,000")
                    break

                ep_trace.append({
                    "obs": np.asarray(next_obs).reshape(-1),
                    "prev_obs": np.asarray(prev_obs).reshape(-1),
                    "action": np.asarray(action).reshape(-1),
                    "original_reward": float(reward),
                    "info": step_info,
                    "t": float(step + 1),
                    "state": state_schema.extract(next_obs, step_info) if state_schema else {},
                })

                prev_obs = next_obs
                if terminated or truncated:
                    break

            if fitness_spec_dict:
                ep_fit = compute_fitness(fitness_spec_dict, ep_trace)
                all_fitness_values.append(ep_fit)
    finally:
        env.close()

    # Check term error rates and dead terms
    for t in terms_dict_list:
        name = t["name"]
        err_count = term_step_errors[name]
        if total_steps > 0 and (err_count / total_steps) > 0.01:
            errors.append(f"Term '{name}' failed on {err_count}/{total_steps} steps (>1% error rate)")
        vals = term_values[name]
        if vals and all(v == 0.0 for v in vals):
            # Guard/penalty terms legitimately stay at 0 under random actions (e.g. a flip penalty),
            # so word this as "check" rather than calling the term dead.
            warnings.append(
                f"Term '{name}' was 0.0 on every random-action dry-run step: fine for a guard or "
                f"penalty that fires on rare states, otherwise it may be a dead term"
            )

    random_fitness = float(np.mean(all_fitness_values)) if all_fitness_values else 0.0
    return errors, warnings, random_fitness


def validate_candidate_dry_run(
    candidate: RewardCandidateDraft,
    environment_id: str,
    fitness_spec: Optional[FitnessSpec] = None,
) -> Tuple[List[str], List[str], float]:
    """Execute dry-run validation with random actions across 3 episodes."""
    terms_dict = [t.model_dump() for t in candidate.terms]
    fitness_dict = fitness_spec.model_dump() if fitness_spec else None

    from training.trainer_backends import is_gpu_env
    if is_gpu_env(environment_id):
        return _gpu_dry_run(candidate, environment_id)

    # MuJoCo environments are isolated in a separate process
    is_mujoco = "Hopper" in environment_id or "HalfCheetah" in environment_id or "Humanoid" in environment_id
    if is_mujoco:
        with concurrent.futures.ProcessPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                _run_dry_run_worker,
                terms_dict,
                environment_id,
                fitness_dict,
                num_episodes=3,
                max_steps=200,
            )
            return future.result(timeout=30)
    else:
        return _run_dry_run_worker(
            terms_dict,
            environment_id,
            fitness_dict,
            num_episodes=3,
            max_steps=200,
        )


def _gpu_dry_run(candidate: RewardCandidateDraft, environment_id: str) -> Tuple[List[str], List[str], float]:
    """GPU catalog env: compile + run the terms on the MJX env on the CPU (JAX_PLATFORMS=cpu, no GPU use)."""
    from training.backends.brax_mjx import dry_run_candidate
    spec = {"mode": candidate.base_reward_mode,
            "terms": [{"name": t.name, "expression": t.expression, "weight": float(t.weight)} for t in candidate.terms]}
    res = dry_run_candidate(environment_id, spec)
    rr = res.get("random_native_return")
    return list(res.get("errors", [])), list(res.get("warnings", [])), float(rr) if rr is not None else 0.0


def persist_candidate_policy(
    forge_id: str,
    candidate_id: str,
    candidate: RewardCandidateDraft,
    environment_id: str,
    fitness_spec: Optional[FitnessSpec] = None,
) -> str:
    """Save valid candidate as an executable RewardPolicy for RLManager."""
    policy_id = f"forge_{forge_id}_{candidate_id}"
    rules = [
        RewardRule(
            id=f"rule_{t.name}",
            name=t.name,
            observation="",
            condition="Expression",
            expression=t.expression,
            reward=t.weight,
        )
        for t in candidate.terms
    ]

    metadata = {
        "forge_id": forge_id,
        "candidate_id": candidate_id,
        "strategy": candidate.strategy,
    }
    if fitness_spec:
        metadata["fitness_spec"] = fitness_spec.model_dump()

    policy = RewardPolicy(
        id=policy_id,
        name=f"Forge Candidate: {candidate.label}",
        environment_id=environment_id,
        base_reward_mode=candidate.base_reward_mode,
        rules=rules,
        metadata=metadata,
    )

    policy_mgr = get_reward_policy_manager()
    policy_mgr.save_policy(policy)
    return policy_id


def estimate_random_fitness(environment_id: str, fitness_spec: FitnessSpec) -> Optional[float]:
    """Mean fitness of a uniform-random policy over the dry-run episodes (None if it can't be computed)."""
    from training.trainer_backends import is_gpu_env
    if is_gpu_env(environment_id):
        # Evaluator of record: the Gymnasium twin when there is one (its fitness_spec applies), else the MJX env.
        from rewards.state_schema_mjx import GYM_TWINS
        twin = GYM_TWINS.get(environment_id)
        if twin:
            return estimate_random_fitness(twin, fitness_spec)
        # No twin: the contract fitness is scored on the MJX env, and a random-policy estimate of it is not
        # computed on the CPU, so there is no baseline to show (never substitute the native return).
        return None
    probe = [{"name": "zero_probe", "expression": "0.0", "weight": 0.0}]
    fitness_dict = fitness_spec.model_dump()
    is_mujoco = "Hopper" in environment_id or "HalfCheetah" in environment_id or "Humanoid" in environment_id
    try:
        if is_mujoco:
            with concurrent.futures.ProcessPoolExecutor(max_workers=1) as executor:
                errors, _w, rand_fit = executor.submit(
                    _run_dry_run_worker, probe, environment_id, fitness_dict, num_episodes=5, max_steps=FORGE_EVAL_MAX_STEPS
                ).result(timeout=30)
        else:
            errors, _w, rand_fit = _run_dry_run_worker(probe, environment_id, fitness_dict, num_episodes=5, max_steps=FORGE_EVAL_MAX_STEPS)
    except Exception:
        return None
    if errors:
        return None
    return float(rand_fit)
