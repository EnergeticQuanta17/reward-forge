"""JAX worker main: train with Brax PPO on a Brax/MJX or MuJoCo Playground env, evaluate, render.

Usage (inside backend/venv-jax):  python -m gpu_worker <spec.json>

Spec (JSON)::

  {"env_id": "Brax-Hopper" | "Playground-Go1JoystickFlatTerrain" | ...,
   "output_dir": "...", "seed": 0, "total_timesteps": 5000000, "num_envs": 2048,
   "ppo": {...brax ppo.train overrides...},          # optional; defaults from gpu_worker.envs.default_ppo
   "num_evals": 10,                                  # progress/eval points during training
   "env_config": {...},                              # optional Playground config overrides (e.g. naconmax)
   "command_override": null | [vx, vy, wz],          # Playground joystick envs: constant command (train + eval)
   "reward": null | {"mode": "add"|"replace", "scale": "auto"|"dt"|"none",
                     "terms": [{"name","expression","weight"}]},   # scale: see gpu_worker/reward.py
   "eval": {"seeds": [42, 43, 44], "horizon": 1000, "video": true, "video_seed_index": 0,
            "width": 480, "height": 360},
   "domain_randomization": null | {"friction": [lo, hi], "mass_scale": [lo, hi],
                                   "push": {"magnitude_range": [lo, hi], "interval_range_s": [lo, hi]},
                                   "robustness_eval": true},   # Playground locomotion envs only (gpu_worker/randomize.py)
   "checkpoint": true, "keep_checkpoints": 3, "auto_resume": true,   # params after every epoch -> output_dir/ckpt/;
                                                     # a rerun of the same spec resumes from ckpt/latest.json
   "resume": null | {"params_path": "<params.msgpack of an earlier rung>", "steps_before": N},   # successive halving
   "robustness": true,       # run the robustness scenarios when domain_randomization is set (default true)
   "require_gpu": true}

Stdout protocol: lines ``RLS_EVENT {json}`` with types ``start``, ``progress``, ``checkpoint``, ``phase``, ``result``, ``error``.
Artifacts in ``output_dir``: result.json, params.msgpack, policy_numpy.npz, eval_trace.npz, eval.mp4, worker.log.
Exit code 0 on success, 2 on error (an ``error`` event is emitted first), 3 when a GPU was required but missing.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from typing import Any, Dict, List

from .common import configure_xla_env, emit, finite, install_brax_jax_shims, sanitize, versions

EXIT_ERROR, EXIT_NO_GPU = 2, 3


def _gpu_info(jax) -> Dict[str, Any]:
    dev = jax.devices()[0]
    return {"backend": jax.default_backend(), "device": str(dev), "device_kind": getattr(dev, "device_kind", None),
            "platform": dev.platform}


def _peak_mem_mb(jax):
    try:
        return round((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 2**20, 1)
    except Exception:
        return None


def run(spec: Dict[str, Any]) -> Dict[str, Any]:
    require_gpu = bool(spec.get("require_gpu", True))
    configure_xla_env(require_gpu)
    out_dir = spec["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    import jax
    import numpy as np
    install_brax_jax_shims()
    dev = _gpu_info(jax)
    if require_gpu and dev["platform"] not in ("gpu", "cuda", "rocm"):
        emit("error", message=f"GPU required but JAX only sees {dev['device']} (platform={dev['platform']}); "
             "no CPU fallback is performed", code="no_gpu")
        sys.exit(EXIT_NO_GPU)

    from brax.training.agents.ppo import train as ppo
    from . import envs as E
    from .evaluate import run_eval, summarize_eval
    from .export import export_numpy_policy, load_params, save_params
    from .render import render_qpos_mp4
    from .reward import make_reward_injector

    env_id = spec["env_id"]
    seed = int(spec.get("seed", 0))
    cfg = E.default_ppo(env_id)
    nk = cfg.get("network_kwargs", {}) or {}
    policy_obs_key = nk.get("policy_obs_key")
    kw = E.ppo_train_kwargs(cfg, spec.get("ppo"), spec.get("total_timesteps"), spec.get("num_envs"), seed,
                            num_evals=spec.get("num_evals"))
    meta = kw.pop("_meta")
    # ---- checkpoints: params saved after every training epoch (before each in-training eval) to
    # <output_dir>/ckpt/, so a crash late in training keeps a policy. On a rerun of the same spec (crash, requeue,
    # preemption) training resumes from ckpt/latest.json with the remaining steps (network + normalizer restored;
    # optimizer state restarts, as with "resume"). Disable with "checkpoint": false / "auto_resume": false.
    ckpt_dir = os.path.join(out_dir, "ckpt")
    want_ckpt = spec.get("checkpoint", True) is not False
    resume = spec.get("resume") or None
    steps_before = 0
    latest_path = os.path.join(ckpt_dir, "latest.json")
    keep_ckpts = int(spec.get("keep_checkpoints", 3))     # 0 = keep every checkpoint
    import hashlib
    spec_hash = hashlib.sha256(json.dumps({k: v for k, v in spec.items() if k not in ("output_dir",)},
                                          sort_keys=True, default=str).encode()).hexdigest()[:16]
    if want_ckpt and resume is None and spec.get("auto_resume", True) is not False and os.path.exists(latest_path):
        with open(latest_path) as f:
            latest = json.load(f)
        done = int(latest["step"])
        if latest.get("spec_hash") != spec_hash:
            emit("phase", name="auto_resume_skipped", reason="ckpt/latest.json was written by a different spec")
        elif done > 0 and done < int(meta["step_budget"]["planned"]):
            steps_before = done
            resume = {"params_path": latest["params_path"], "steps_before": done, "auto": True}
            remaining = int(meta["step_budget"]["requested"]) - done
            kw = E.ppo_train_kwargs(cfg, spec.get("ppo"), max(remaining, 1), spec.get("num_envs"), seed,
                                    num_evals=spec.get("num_evals"))
            meta = kw.pop("_meta")
            emit("phase", name="auto_resume", from_step=done, remaining_requested=remaining,
                 params_path=latest["params_path"])
    budget = meta["step_budget"]
    requested_steps = int(kw["num_timesteps"])
    planned_steps = int(budget["planned"])      # what Brax will really run (>= requested, see fit_step_budget)
    suite = E.parse_env_id(env_id)[0]

    reward_spec = spec.get("reward")
    from . import randomize as R
    dr = spec.get("domain_randomization") or None
    if dr and not any(dr.get(k) for k in ("friction", "mass_scale", "push")):
        dr = None
    env_name = E.parse_env_id(env_id)[1]
    if dr:
        try:
            R.check_supported(env_id, dr)
        except ValueError as e:
            emit("error", message=str(e), code="dr_unsupported")
            sys.exit(EXIT_ERROR)
    randomizer = R.training_randomizer(env_name, dr)
    push_cfg = R.push_overrides(dr)

    from .command import apply_command_override, parse_command_override
    cmd_override = parse_command_override(spec.get("command_override"))
    if cmd_override is not None and suite != "playground":
        emit("error", message="command_override is only supported for Playground joystick envs", code="bad_spec")
        sys.exit(EXIT_ERROR)

    def build_env(extra_overrides=None, with_push=True, num_envs=None):
        """``with_push``: training / in-training-eval env carry the contract's push; the final nominal evaluation does not."""
        cfg = R.merge_overrides(spec.get("env_config"), push_cfg if with_push else {})
        cfg = R.merge_overrides(cfg, extra_overrides or {})
        env, mj_model, dt, _, _ = E.load_base_env(env_id, num_envs=int(num_envs or kw["num_envs"]), config_overrides=cfg)
        if cmd_override is not None:
            apply_command_override(env, cmd_override, env_id)
        if reward_spec and reward_spec.get("terms"):
            env = make_reward_injector(env, env_id=env_id, mj_model=mj_model, dt=dt, reward_spec=reward_spec,
                                       policy_obs_key=policy_obs_key)
        return env, mj_model, dt

    env, mj_model, dt = build_env()
    reward_terms = list(getattr(env, "reward_terms", []))
    emit("start", env_id=env_id, suite=suite, device=dev, num_envs=kw["num_envs"], num_timesteps=requested_steps,
         planned_timesteps=planned_steps, step_budget=budget,
         episode_length=kw.get("episode_length"), reward_terms=reward_terms, domain_randomization=dr,
         resume=resume)

    t_train0 = time.time()
    curve: List[Dict[str, Any]] = []

    def progress(step, metrics):
        row = {"step": int(step), "t": round(time.time() - t_train0, 2)}
        for k, v in metrics.items():
            fv = finite(v)
            if fv is not None:
                row[k] = fv
        curve.append(row)
        elapsed = time.time() - t_train0
        step = int(step) + steps_before
        row["step"] = step
        total = planned_steps + steps_before
        frac = min(1.0, step / total) if total else 0.0
        emit("progress", step=int(step), total_steps=int(total), progress=round(frac, 4), elapsed_s=round(elapsed, 2),
             eta_s=(round(elapsed * (total - step) / (step - steps_before), 1) if step > steps_before else None),
             eval_reward=row.get("eval/episode_reward"), eval_length=row.get("eval/avg_episode_length"),
             sps=row.get("training/sps"), metrics=row)

    train_kwargs = dict(kw)
    train_kwargs.pop("network_kwargs", None)
    if suite == "playground":
        # The in-training eval runs num_eval_envs (Brax default 128) worlds: size its Warp contact buffer for that
        # batch, not for the 8192 training worlds. With the full-size buffer every eval unroll allocated ~99 MB
        # (G1 handstand, naconmax 24*8192) and the 16th eval died with a Warp OOM (jobs 276/277/298).
        eval_env, _, _ = build_env(num_envs=int(kw.get("num_eval_envs") or 128))
        train_kwargs.update(wrap_env_fn=R.wrap_for_training, eval_env=eval_env)
        if randomizer is not None:
            train_kwargs["randomization_fn"] = randomizer
    if resume:
        train_kwargs["restore_params"] = load_params(resume["params_path"])
    if want_ckpt:
        os.makedirs(ckpt_dir, exist_ok=True)

        def policy_params_fn(step, _make_policy, p):
            step = int(step) + steps_before
            if step <= steps_before:      # the initial call (untrained or just-restored params)
                return
            path = os.path.join(ckpt_dir, f"params_step{step:012d}.msgpack")
            tmp = save_params(p, ckpt_dir)["params_msgpack"]      # writes ckpt/params.msgpack
            os.replace(tmp, path)
            meta_tmp = latest_path + ".tmp"
            with open(meta_tmp, "w") as f:
                json.dump({"step": step, "params_path": path, "spec_hash": spec_hash,
                           "t": round(time.time() - t_train0, 2)}, f)
            os.replace(meta_tmp, latest_path)
            if keep_ckpts > 0:
                old = sorted(n for n in os.listdir(ckpt_dir) if n.startswith("params_step"))[:-keep_ckpts]
                for n in old:
                    os.remove(os.path.join(ckpt_dir, n))
            emit("checkpoint", step=step, path=path)

        train_kwargs["policy_params_fn"] = policy_params_fn
    make_policy, params, _metrics = ppo.train(environment=env, progress_fn=progress, **train_kwargs)
    jax.block_until_ready(jax.tree_util.tree_leaves(params)[0])
    train_wall = time.time() - t_train0
    peak_train_mb = _peak_mem_mb(jax)
    final_step = curve[-1]["step"] if curve else requested_steps + steps_before
    emit("phase", name="trained", train_wall_s=round(train_wall, 2), peak_vram_mb=peak_train_mb)

    artifacts: Dict[str, str] = {}
    artifacts.update(save_params(params, out_dir))
    from rewards.state_schema_mjx import GYM_TWINS, TWIN_OBS_SHIFT, TWIN_QPOS_OFFSET
    twin_id = GYM_TWINS.get(env_id)
    provenance_common = {"env_id": env_id, "suite": suite, "obs_key": policy_obs_key, "gym_twin": twin_id,
                         "gym_obs_shift": {str(k): v for k, v in TWIN_OBS_SHIFT.get(twin_id, {}).items()},
                         "gym_qpos_offset": {str(k): v for k, v in TWIN_QPOS_OFFSET.get(twin_id, {}).items()}}
    npz_path = os.path.join(out_dir, "policy_numpy.npz")
    np_meta = export_numpy_policy(params, policy_obs_key, npz_path, provenance_common)
    artifacts["policy_numpy"] = npz_path

    # ---- deterministic evaluation (no auto-reset, fixed seeds and horizon)
    ev_spec = spec.get("eval", {}) or {}
    seeds = [int(s) for s in ev_spec.get("seeds", [42, 43, 44])]
    horizon = int(ev_spec.get("horizon", kw.get("episode_length") or 1000))
    t_ev = time.time()
    eval_env, _, _ = build_env(with_push=False)
    ev = run_eval(eval_env, make_policy, params, seeds, horizon, policy_obs_key, reward_terms)
    eval_wall = time.time() - t_ev
    summary = summarize_eval(ev)
    fitness_eval = None
    fit_spec = spec.get("fitness") or None
    if fit_spec and fit_spec.get("per_step_expression"):
        # Contract fitness on the GPU env itself (envs without a verified Gymnasium twin): same named-state
        # compiler as the training reward, evaluated per step over the same deterministic rollout protocol.
        from .evaluate import run_fitness_eval
        fcfg = R.merge_overrides(spec.get("env_config"), {})
        fenv, fmj, fdt, _, _ = E.load_base_env(env_id, num_envs=int(kw["num_envs"]), config_overrides=fcfg)
        if cmd_override is not None:
            apply_command_override(fenv, cmd_override, env_id)
        # scale "none": fitness values are the raw per-step expression (never dt-scaled)
        fterms = [{"name": "fitness", "expression": fit_spec["per_step_expression"], "weight": 1.0}]

        def score(terms):
            wrapped = make_reward_injector(fenv, env_id=env_id, mj_model=fmj, dt=fdt, policy_obs_key=policy_obs_key,
                                           reward_spec={"mode": "replace", "scale": "none", "terms": terms})
            return run_fitness_eval(wrapped, make_policy, params, seeds, horizon, policy_obs_key, fit_spec)

        pexpr = fit_spec.get("progress_expression")
        from .evaluate import PROGRESS_WEIGHT
        from .funnel import milestone_terms
        pterms = ([{"name": "progress", "expression": pexpr, "weight": PROGRESS_WEIGHT}] if pexpr else [])
        fterms_x = milestone_terms(fit_spec.get("milestones"), fit_spec.get("exploit_checks"))
        # Optional extras (progress, milestones, exploit checks) share ONE rollout; a failure in any of them must not
        # cost the run, so retry with fewer in turn: all -> progress only -> milestones/checks only -> none.
        for label, extra in (("fitness_extras", pterms + fterms_x), ("progress_expression", pterms),
                             ("milestones", fterms_x)):
            if not extra or fitness_eval is not None or (label == "milestones" and not pterms):
                continue   # (nothing to retry: with no progress term the first attempt was already milestones only)
            try:
                fitness_eval = score(fterms + extra)
            except Exception as e:  # noqa: BLE001 - the extras are optional; a bad expression must not cost the run
                emit("phase", name=f"{label}_failed", error=f"{type(e).__name__}: {str(e)[:300]}")
        if fitness_eval is None:
            fitness_eval = score(fterms)
    robustness = None
    if dr and dr.get("robustness_eval", True) and spec.get("robustness", True):
        t_rb = time.time()
        robustness = R.run_robustness(env_id=env_id, dr=dr, build_env=lambda extra: build_env(extra, with_push=False),
                                      make_policy=make_policy, params=params, seeds=seeds, horizon=horizon,
                                      policy_obs_key=policy_obs_key, reward_terms=reward_terms,
                                      nominal_summary=summary)
        emit("phase", name="robustness", wall_clock_s=round(time.time() - t_rb, 2),
             worst_case=robustness["worst_case"], retained_fraction=robustness["retained_fraction"])
    trace_path = os.path.join(out_dir, "eval_trace.npz")
    np.savez_compressed(trace_path, **{k: ev[k] for k in ("qpos", "qvel", "xpos1", "obs", "action", "reward", "native",
                                                            "length", "terminated", "return_native",
                                                            "return_shaped")}, seeds=np.array(seeds), dt=np.array(dt))
    artifacts["eval_trace"] = trace_path

    # exporter self-check: numpy forward == jax deterministic policy on recorded observations
    from .export import numpy_forward
    sample = ev["obs"][: min(50, ev["obs"].shape[0]), 0]
    infer = make_policy(params, deterministic=True)
    if isinstance(params[0].mean, dict):   # dict observations: other keys are unused by the policy (zeros)
        obs_in = {k: (sample if k == (policy_obs_key or "state") else np.zeros((sample.shape[0],) + tuple(v.shape),
                                                                              np.float32))
                  for k, v in params[0].mean.items()}
    else:
        obs_in = sample
    jax_act = np.asarray(infer(obs_in, jax.random.PRNGKey(0))[0])
    numpy_check = float(np.max(np.abs(numpy_forward(npz_path, sample) - jax_act)))

    video = None
    ev_video = bool(ev_spec.get("video", True))
    if ev_video:
        vi = int(ev_spec.get("video_seed_index", 0))
        n = int(ev["length"][vi]) + 1
        try:
            video = render_qpos_mp4(mj_model, ev["qpos"][:n, vi], os.path.join(out_dir, "eval.mp4"), dt,
                                    width=int(ev_spec.get("width", 480)), height=int(ev_spec.get("height", 360)))
            video["seed"] = seeds[vi]
            artifacts["eval_video"] = video["path"]
        except Exception as e:  # rendering is best effort; the eval numbers stand on their own
            video = {"error": f"{type(e).__name__}: {e}"}

    total_wall = time.time() - t_train0
    result = {
        "ok": True, "env_id": env_id, "suite": suite, "output_dir": out_dir,
        "command_override": cmd_override,
        "reward": ({"mode": reward_spec.get("mode", "add"), "terms": reward_spec["terms"],
                    "scale": reward_spec.get("scale", "auto"), "scale_factor": getattr(env, "scale_factor", 1.0),
                    "term_names": reward_terms} if reward_terms else {"mode": "default_env_reward", "terms": []}),
        "training": {"timesteps_requested": requested_steps, "timesteps_planned": planned_steps,
                     "timesteps_done": int(final_step), "step_budget": budget,
                     "resumed_from_step": steps_before, "checkpoints_dir": ckpt_dir if want_ckpt else None,
                     "wall_clock_s": round(train_wall, 2),
                     "steps_per_s": round(final_step / train_wall) if train_wall > 0 else None,
                     "brax_last_sps": curve[-1].get("training/sps") if curve else None,
                     "final_train_eval_reward": curve[-1].get("eval/episode_reward") if curve else None,
                     "curve": curve, "peak_vram_mb": peak_train_mb},
        "eval": {**summary, "wall_clock_s": round(eval_wall, 2), "native_return_definition":
                 "sum of the env's own reward over the episode (original_reward when a custom reward is injected)"},
        "video": video,
        "fitness": fitness_eval,
        "domain_randomization": ({"spec": dr, "applied_to": "training envs and the in-training eval env",
                                  "randomized_fields": [k for k in ("friction", "mass_scale") if dr.get(k)] +
                                                       (["push"] if dr.get("push") else []),
                                  "note": "only the contract's fields are randomised; Playground's own fixed "
                                          "randomisation (frictionloss, armature, COM, qpos0) is NOT applied; the final "
                                          "evaluation uses the env's default dynamics"} if dr else None),
        "robustness": robustness,
        "resume": ({**resume, "note": "network + observation-normalizer params restored; optimizer state and LR "
                                       "schedule restart"} if resume else None),
        "numpy_policy": {"path": npz_path, "max_abs_diff_vs_jax": numpy_check, "meta": np_meta},
        "artifacts": artifacts, "total_wall_clock_s": round(total_wall, 2),
        "provenance": {
            "backend": "brax_mjx", "versions": versions(), "gpu": dev, "num_envs": int(kw["num_envs"]),
            "seed": seed, "ppo_hyperparameters": {k: (v if not callable(v) else "<callable>") for k, v in kw.items()
                                                   if k not in ("network_factory",)},
            "ppo_params_source": meta["params_source"], "network_kwargs": meta["network_kwargs"],
            "ignored_config_keys": meta["ignored_keys"],
            "float_precision": {"simulation": "float32", "reward_terms": "float32 (compile_jax, jax_enable_x64=False)",
                                "note": "canonical fitness evaluation uses the float64 reference interpreter"},
            "xla_env": {k: v for k, v in os.environ.items() if k.startswith(("XLA", "JAX"))},
            "eval_protocol": {"seeds": seeds, "horizon": horizon, "deterministic": True},
        },
    }
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(sanitize(result), f, indent=2, default=str, allow_nan=False)
    emit("result", path=os.path.join(out_dir, "result.json"), mean_return_native=summary["mean_return_native"],
         wall_clock_s=result["training"]["wall_clock_s"], steps_per_s=result["training"]["steps_per_s"])
    return result


def main(argv: List[str]) -> int:
    if len(argv) != 1:
        print("usage: python -m gpu_worker <spec.json>", file=sys.stderr)
        return 64
    with open(argv[0]) as f:
        spec = json.load(f)
    try:
        run(spec)
        return 0
    except SystemExit as e:
        return int(e.code or 0)
    except BaseException as e:  # noqa: BLE001 - report everything to the parent
        tb = traceback.format_exc()
        sys.stderr.write(tb)
        emit("error", message=f"{type(e).__name__}: {str(e)[:800]}", traceback=tb[-3000:], code="exception")
        return EXIT_ERROR
