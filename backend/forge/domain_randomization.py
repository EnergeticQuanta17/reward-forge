"""Domain randomisation + successive halving: support tables, validation, pure helpers (no JAX; main venv safe).

What each MuJoCo Playground 0.2.0 family really supports (verified against the installed package: the
``registry.get_domain_randomizer`` table and each env's default ``push_config``; ``tests/test_gpu_worker.py``
re-checks this table against the package so it cannot drift):

* friction + mass_scale: envs with a Playground randomizer that this app exposes parametrically: Go1 (5 envs),
  G1 (2), Berkeley Humanoid (2), T1 (2). Playground's own randomizers also jitter frictionloss, armature, torso
  COM, qpos0 (and T1 actuator gains / ankle damping); those fixed ranges are NOT applied when the contract's DR is
  used: only the requested fields are randomised, the rest stays nominal.
* push: envs whose config has ``push_config`` (Apollo, Berkeley Humanoid, G1, T1). Go1 has no push mechanism.
* Not supported (rejected, never silently ignored): all Brax envs (no randomizer API), dm_control_suite, manipulation
  (LeapCube/AeroCube randomizers exist but randomise hand/cube-specific fields, not exposed), Spot, Barkour, H1, Op3.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

FRICTION_MASS_ENVS = frozenset({
    "Go1JoystickFlatTerrain", "Go1JoystickRoughTerrain", "Go1Getup", "Go1Handstand", "Go1Footstand",
    "G1JoystickFlatTerrain", "G1JoystickRoughTerrain",
    "BerkeleyHumanoidJoystickFlatTerrain", "BerkeleyHumanoidJoystickRoughTerrain",
    "T1JoystickFlatTerrain", "T1JoystickRoughTerrain",
})
PUSH_ENVS = frozenset({
    "ApolloJoystickFlatTerrain",
    "G1JoystickFlatTerrain", "G1JoystickRoughTerrain",
    "BerkeleyHumanoidJoystickFlatTerrain", "BerkeleyHumanoidJoystickRoughTerrain",
    "T1JoystickFlatTerrain", "T1JoystickRoughTerrain",
})
# G1 randomises contact-pair friction (its floor contact is a <pair>), the others the floor geom's friction.
PAIR_FRICTION_ENVS = frozenset({"G1JoystickFlatTerrain", "G1JoystickRoughTerrain"})


def playground_name(environment_id: str) -> Optional[str]:
    return environment_id[len("Playground-"):] if environment_id.startswith("Playground-") else None


def dr_support(environment_id: str) -> Dict[str, bool]:
    """``{"friction": bool, "mass_scale": bool, "push": bool}`` for a catalog env id."""
    name = playground_name(environment_id)
    fm = name in FRICTION_MASS_ENVS
    return {"friction": fm, "mass_scale": fm, "push": name in PUSH_ENVS}


def _spec_dict(dr: Any) -> Dict[str, Any]:
    if dr is None:
        return {}
    return dr.model_dump() if hasattr(dr, "model_dump") else dict(dr)


def validate_domain_randomization(dr: Any, environment_id: str) -> List[str]:
    """Errors (empty = ok). An unsupported field on an env is an error, never silently dropped."""
    d = _spec_dict(dr)
    requested = [k for k in ("friction", "mass_scale", "push") if d.get(k) is not None]
    if not requested:
        return []
    from training.trainer_backends import is_gpu_env
    if not is_gpu_env(environment_id):
        return [f"domain_randomization needs a GPU (mjx) environment; {environment_id} trains on the CPU backend"]
    sup = dr_support(environment_id)
    if playground_name(environment_id) is None:
        return [f"domain_randomization is not supported on {environment_id} (Brax envs have no randomizer here); "
                f"supported: {', '.join(sorted(FRICTION_MASS_ENVS | PUSH_ENVS))}"]
    errs = []
    for k in requested:
        if not sup[k]:
            ok = sorted(FRICTION_MASS_ENVS if k != "push" else PUSH_ENVS)
            errs.append(f"domain_randomization.{k} is not supported on {environment_id}; envs that support it: "
                        f"{', '.join(ok)}")
    return errs


def validate_halving(h: Any, environment_id: str, candidate_count: Optional[int] = None) -> List[str]:
    enabled = bool(h.get("enabled") if isinstance(h, dict) else getattr(h, "enabled", False))
    if not enabled:
        return []
    from training.trainer_backends import is_gpu_env
    if not is_gpu_env(environment_id):
        return [f"successive_halving needs a GPU (mjx) environment; {environment_id} trains on the CPU backend"]
    if candidate_count is not None and candidate_count < 2:
        return [f"successive_halving needs at least 2 candidates per generation (preset gives {candidate_count})"]
    return []


# ---- successive halving schedule (pure)
def plan_rungs(total_steps: int, n_candidates: int, rungs: int = 3) -> Optional[List[Dict[str, int]]]:
    """Cumulative step budget per rung, or None when halving cannot apply (fewer than 2 candidates).

    Budgets are geometric (eta = 2): total / 2^(R-1), ..., total / 2, total. The number of rungs is capped so the
    last rung can hold one candidate: ``floor(log2(n)) + 1``. ``increment`` is what each rung adds on top of the
    previous one (survivors resume from their params, they are not restarted).
    """
    if n_candidates < 2 or total_steps <= 0:
        return None
    r = max(2, min(int(rungs), int(math.floor(math.log2(n_candidates))) + 1))
    cum = [max(1, int(round(total_steps / (2 ** (r - 1 - i))))) for i in range(r)]
    cum[-1] = int(total_steps)
    plan, prev = [], 0
    for i, c in enumerate(cum):
        plan.append({"rung": i, "cumulative_steps": c, "increment_steps": c - prev})
        prev = c
    return plan


def select_survivors(scores: Dict[str, float], direction: str = "maximize",
                     progress: Optional[Dict[str, float]] = None,
                     funnel: Optional[Dict[str, float]] = None) -> Tuple[List[str], List[str]]:
    """Keep the top ceil(n/2) candidates by fitness; ties go to the higher milestone ``funnel`` depth, then to the
    higher graded ``progress``, then to the id."""
    progress, funnel = progress or {}, funnel or {}
    sign = -1.0 if direction == "minimize" else 1.0
    order = sorted(scores, key=lambda cid: (-sign * float(scores[cid]), -float(funnel.get(cid) or 0.0),
                                            -float(progress.get(cid) or 0.0), cid))
    keep = max(1, int(math.ceil(len(order) / 2)))
    return order[:keep], order[keep:]


def evaluation_fitness(eval_data: Optional[Dict[str, Any]]) -> Optional[float]:
    """Mean fitness of a ``forge_evaluation.json`` payload (None when it carries none)."""
    for k in ("fitness_mean", "mean_fitness"):
        v = (eval_data or {}).get(k)
        if isinstance(v, (int, float)) and math.isfinite(v):
            return float(v)
    return None


def aggregate_robustness(items: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Mean per scenario across several robustness results (validation seeds). None when there are none."""
    items = [i for i in items if i and i.get("scenarios")]
    if not items:
        return None
    names = [s["name"] for s in items[0]["scenarios"]]
    rows = []
    for n in names:
        vals = [s for it in items for s in it["scenarios"] if s["name"] == n and s.get("mean_return_native") is not None]
        if not vals:
            continue
        rows.append({"name": n, "params": vals[0].get("params"),
                     "mean_return_native": round(sum(v["mean_return_native"] for v in vals) / len(vals), 4),
                     "mean_length": round(sum(v.get("mean_length", 0.0) for v in vals) / len(vals), 2),
                     "termination_rate": round(sum(v.get("termination_rate", 0.0) for v in vals) / len(vals), 4),
                     "n_runs": len(vals)})
    nominal = next((r["mean_return_native"] for r in rows if r["name"] == "nominal"), None)
    for r in rows:
        r["delta_vs_nominal"] = (round(r["mean_return_native"] - nominal, 4) if nominal is not None else None)
    perturbed = [r for r in rows if r["name"] != "nominal"]
    worst = min(perturbed, key=lambda r: r["mean_return_native"]) if perturbed else None
    return {"label": items[0].get("label"), "dr_config": items[0].get("dr_config"), "protocol": items[0].get("protocol"),
            "n_runs": len(items), "scenarios": rows, "worst_case": worst["name"] if worst else None,
            "worst_case_return": worst["mean_return_native"] if worst else None,
            "nominal_return": nominal,
            "retained_fraction": (round(worst["mean_return_native"] / nominal, 4)
                                  if worst and nominal and nominal > 0 else None)}
