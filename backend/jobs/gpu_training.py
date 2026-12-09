"""RQ job path for GPU (mjx) training: runs the JAX worker instead of RLManager/SB3.

Selected by ``is_gpu_job(job)``: the env is a GPU catalog env (``Brax-*``/``Playground-*``), or the trainer
backend resolves to ``mjx`` for a Tier A Gymnasium env (``FORGE_TRAINER_BACKEND=mjx``). Never a silent
fallback: if the GPU backend cannot run, the job fails with the worker's message.
"""
from __future__ import annotations

import asyncio
import json
import logging
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from forge.config import FORGE_EVAL_MAX_STEPS
from jobs.models import JobStatus
from training.run_artifacts import RunArtifacts

logger = logging.getLogger(__name__)


def is_gpu_job(job) -> bool:
    from training.trainer_backends import is_gpu_env, resolve_trainer_backend
    if is_gpu_env(job.environment):
        return True
    try:
        return resolve_trainer_backend(environment_id=job.environment) == "mjx"
    except ValueError:
        return False


def _forge_eval_seeds(job) -> list:
    role = (job.tags or {}).get("role", "search")
    if role in ("validation", "baseline"):
        return [11, 23, 37, 41, 59]
    try:
        n = max(1, int((job.tags or {}).get("eval_episodes", 5)))
    except (TypeError, ValueError):
        n = 5
    return [42 + i for i in range(n)]


def _persist_session(job, session_id: str, status: str, **extra) -> None:
    """Session row in SessionStore, so the run shows up in /sessions and the experiments hub like SB3 runs."""
    try:
        from database.session_store import get_session_store
        total = job.totalTimesteps or None
        get_session_store().upsert(session_id=session_id, name=job.name, environment_id=job.environment,
                                   algorithm_name=job.algorithm or "PPO", status=status,
                                   total_timesteps=total, max_episodes=job.episodes,
                                   hyperparameters={**(job.hyperparameters or {}), "backend": "mjx"}, **extra)
    except Exception as e:  # noqa: BLE001  bookkeeping must never fail a training run
        logger.warning("session persist failed: %s", e)


def _job_fitness_spec(job, reward_policy) -> Optional[Dict[str, Any]]:
    """The forge contract fitness for this job (search / validation / baseline carry it), else None."""
    spec = (job.hyperparameters or {}).get("fitness_spec")
    if not spec and (job.tags or {}).get("fitness_spec"):
        spec = json.loads(job.tags["fitness_spec"])
    if not spec and reward_policy is not None and reward_policy.metadata:
        spec = reward_policy.metadata.get("fitness_spec")
    return spec if isinstance(spec, dict) and spec.get("per_step_expression") else None


def execute_gpu_job(executor, job_id: str) -> Dict[str, Any]:
    """Run one GPU job end to end (train -> artifacts -> forge evaluation). Mirrors execute_training_job."""
    from training.backends.brax_mjx import BraxMJXBackend, resolve_gpu_env_id, twin_evaluation
    from rewards.policy_manager import get_reward_policy_manager

    job = executor.load_job_from_redis(job_id)
    session_id = job.sessionId or (job.tags or {}).get("session_id") or f"gpu-{uuid.uuid4().hex[:12]}"
    run_id = f"run-{uuid.uuid4().hex[:12]}"
    job.sessionId = session_id
    job.status = JobStatus.RUNNING
    job.startedAt = datetime.utcnow().isoformat()
    executor.save_job_to_redis(job)
    _persist_session(job, session_id, "training", created_at=job.startedAt, started_at=job.startedAt)
    executor.publish_job_event("job_started", job.id, {"session_id": session_id, "job": job.to_dict()})
    try:
        reward_policy = None
        if job.rewardPolicyId:
            reward_policy = get_reward_policy_manager().load_policy(job.environment, job.rewardPolicyId)
        total = job.totalTimesteps if job.totalTimesteps and job.totalTimesteps > 0 else 2_000_000
        hp = dict(job.hyperparameters or {})
        import os
        # Forge-level options travel in the job's hyperparameters; they are not PPO overrides.
        dr = hp.pop("domain_randomization", None)
        resume_path = hp.pop("resume_params_path", None)
        resume_steps = hp.pop("resume_steps_before", 0)
        robustness = hp.pop("robustness_eval", None)
        command_override = hp.pop("command_override", None)  # Playground joystick: fixed [vx, vy, wz] (forge baseline arm)
        compute = {"num_envs": hp.pop("num_envs", None) or int(os.getenv("FORGE_MJX_NUM_ENVS") or 0) or None, "ppo": hp.pop("ppo", None) or hp or None,
                   "domain_randomization": dr, "robustness": robustness, "command_override": command_override,
                   "resume": {"params_path": resume_path, "steps_before": int(resume_steps or 0)} if resume_path else None}
        artifacts = RunArtifacts()
        out_dir = artifacts._directory(session_id, run_id)
        out_dir.mkdir(parents=True, exist_ok=True)

        def progress(message: str):
            try:
                data = json.loads(message)["data"]
                job.update_progress(current_episode=data.get("episode", 0), average_reward=data.get("average_reward", 0.0),
                                    best_reward=data.get("best_reward", 0.0),
                                    time_elapsed=int(data.get("elapsed_time_seconds", 0)),
                                    estimated_time_remaining=int(data.get("estimated_time_remaining_seconds", 0)))
                executor.save_job_to_redis(job)
                executor.publish_job_event("job_updated", job.id, {"job": job.to_dict(), "metrics": data})
            except Exception as e:  # never break training over a UI update
                logger.warning("progress publish failed: %s", e)

        fitness_spec = _job_fitness_spec(job, reward_policy)
        res = BraxMJXBackend().train(environment_id=job.environment, algorithm=job.algorithm or "PPO",
                                     reward_policy=reward_policy, total_timesteps=total, seed=job.seed or 0,
                                     compute=compute, output_dir=str(out_dir / "mjx"), progress_callback=progress,
                                     session_id=session_id, fitness=fitness_spec,
                                     eval_seeds=_forge_eval_seeds(job) if (job.tags or {}).get("evaluate") == "forge" else None)
        result = res["result"]
        shutil.copyfile(res["checkpoint_path"], out_dir / "policy_numpy.npz")
        artifacts.save_json(session_id, run_id, "mjx_result.json", result)
        artifacts.save_json(session_id, run_id, "metrics.json", {"training": result["training"], "eval": result["eval"]})
        artifacts.save_json(session_id, run_id, "config.json", {"environment": job.environment, "algorithm": "PPO",
                                                                "backend": "mjx", "provenance": result["provenance"]})
        manifest = {"session_id": session_id, "run_id": run_id, "model_available": False, "backend": "mjx",
                    "policy_numpy": "policy_numpy.npz"}
        artifacts.save_json(session_id, run_id, "manifest.json", manifest)
        artifacts._json(artifacts._session(session_id) / "latest.json", {"run_id": run_id})
        if res.get("video_path"):
            artifacts.record_video(session_id, run_id, res["video_path"])
        lines = [json.dumps(t) for t in res["episode_terms"]]
        artifacts.save_text(session_id, run_id, "episode_terms.jsonl", "\n".join(lines))

        final_metrics: Dict[str, Any] = {
            "backend": "mjx", "episodes_completed": len(res["episode_terms"]),
            "average_reward": result["eval"]["mean_return_shaped"], "best_reward": result["eval"]["mean_return_native"],
            "total_time": result["training"]["wall_clock_s"], "episode_terms": res["episode_terms"],
            "mjx_result_path": res["result_path"]}

        if (job.tags or {}).get("evaluate") == "forge":
            final_metrics["forge_evaluation"] = _forge_evaluation(job, res, reward_policy, resolve_gpu_env_id,
                                                                  twin_evaluation, artifacts, session_id, run_id)
        job.status = JobStatus.COMPLETED
        job.completedAt = datetime.utcnow().isoformat()
        job.modelPath = str(out_dir / "policy_numpy.npz")
        art = artifacts.latest(session_id)
        job.videoPath = (art or {}).get("video_url") or job.videoPath
        executor.save_job_to_redis(job)
        _persist_session(job, session_id, "completed", completed_at=job.completedAt,
                         episodes_completed=len(res["episode_terms"]),
                         current_timestep=result["training"]["timesteps_done"],
                         final_reward=result["eval"]["mean_return_native"],
                         duration_seconds=result["training"]["wall_clock_s"],
                         metrics_snapshot={"backend": "mjx", "eval": result["eval"],
                                           "training": {k: v for k, v in result["training"].items() if k != "curve"}})
        executor.publish_job_event("job_completed", job.id, {"job": job.to_dict(), "final_metrics": final_metrics,
                                                             "model_path": job.modelPath, "video_path": job.videoPath})
        return final_metrics
    except Exception as e:
        logger.exception("GPU job %s failed", job_id)
        job = executor.load_job_from_redis(job_id)
        job.status = JobStatus.FAILED
        job.errorMessage = str(e)
        job.completedAt = datetime.utcnow().isoformat()
        executor.save_job_to_redis(job)
        _persist_session(job, session_id, "failed", completed_at=job.completedAt, error_message=str(e)[:1000])
        executor.publish_job_event("job_failed", job.id, {"job": job.to_dict(), "error": str(e)})
        raise


def _keyframes_from_video(video_path, out_dir: Path, stem: str, n: int = 6) -> Dict[str, list]:
    """Evenly spaced stills from the mjx evaluation mp4 (judge frames for envs without a Gymnasium twin)."""
    import imageio.v2 as imageio
    out_dir.mkdir(parents=True, exist_ok=True)
    reader = imageio.get_reader(str(video_path))
    try:
        frames = [f for f in reader]
    finally:
        reader.close()
    if not frames:
        return {"paths": [], "urls": []}
    idx = sorted({int(round(i * (len(frames) - 1) / max(1, n - 1))) for i in range(n)})
    paths, urls = [], []
    for k, i in enumerate(idx):
        path = out_dir / f"{stem}-frame-{k}.jpg"
        imageio.imwrite(path, frames[i])
        paths.append(str(path))
        urls.append(f"/videos/{path.name}")
    return {"paths": paths, "urls": urls}


def _publish_eval_video(video_path, job_id) -> Optional[str]:
    """Copy the mjx eval mp4 into the served videos dir so showcase export bundles it (the per-run artifact
    URL is not under VIDEO_SAVE_PATH, which left GPU showcases without demo videos)."""
    if not video_path or not Path(video_path).is_file():
        return None
    try:
        from core.config import VIDEO_SAVE_PATH
        dest_dir = Path(VIDEO_SAVE_PATH)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"forge-eval-{job_id}.mp4"
        shutil.copyfile(video_path, dest)
        return f"/videos/{dest.name}"
    except Exception as e:  # noqa: BLE001
        logger.warning("could not publish eval video: %s", e)
        return None


def _forge_evaluation(job, res, reward_policy, resolve_gpu_env_id, twin_evaluation, artifacts, session_id, run_id):
    """forge_evaluation.json for a GPU run.

    Evaluator of record (plan 3.3): the Gymnasium v5 twin when it exists AND its observation layout is verified
    identical to what the policy saw on the GPU; otherwise the MJX env itself in deterministic eval mode (fixed
    seeds, fixed horizon). Both numbers are kept; ``evaluator_of_record`` says which one is the headline.
    """
    from rewards.state_schema_mjx import GYM_TWINS
    from training.trainer_backends import gpu_twin_of, is_gpu_env
    result = res["result"]
    gpu_env = res["gpu_env_id"]
    twin_id = job.environment if not is_gpu_env(job.environment) else GYM_TWINS.get(gpu_env)
    mjx_eval = result["eval"]
    out: Dict[str, Any] = {"environment_id": job.environment, "gpu_environment_id": gpu_env, "algorithm_id": "PPO",
                           "trainer_backend": "mjx", "mjx_evaluation": mjx_eval,
                           "training_compute": res["training_compute"], "provenance": result["provenance"],
                           "domain_randomization": result.get("domain_randomization"),
                           "robustness": result.get("robustness"), "resume": result.get("resume"),
                           "params_msgpack": (result.get("artifacts") or {}).get("params_msgpack")}
    twin = None
    if twin_id:
        fitness_spec = (job.hyperparameters or {}).get("fitness_spec")
        if not fitness_spec and (job.tags or {}).get("fitness_spec"):
            fitness_spec = json.loads(job.tags["fitness_spec"])
        if not fitness_spec and reward_policy is not None and reward_policy.metadata:
            fitness_spec = reward_policy.metadata.get("fitness_spec")
        try:
            twin = twin_evaluation(res, twin_id, seeds=mjx_eval["seeds"], max_steps=FORGE_EVAL_MAX_STEPS,
                                   fitness_spec=fitness_spec, reward_policy=reward_policy,
                                   video_dir=Path(__import__("core.config", fromlist=["VIDEO_SAVE_PATH"]).VIDEO_SAVE_PATH),
                                   video_stem=f"forge-eval-{job.id}")
        except Exception as e:  # noqa: BLE001
            twin = {"available": False, "reason": f"twin evaluation failed: {type(e).__name__}: {e}"}
    out["twin_evaluation"] = twin
    if twin and twin.get("available"):
        ev = twin["evaluation"]
        out.update({k: v for k, v in ev.items() if k not in ("environment_id", "algorithm_id")})
        out["evaluator_of_record"] = f"gymnasium:{twin_id}"
    else:
        gfit = result.get("fitness")
        if gfit:
            # No verified twin: the contract fitness is evaluated on the MJX env (same named-state compiler as
            # the training reward), so treatment and baseline are scored by the goal, not by the env's native reward.
            by_seed = {e["seed"]: e for e in gfit["episodes"]}
            eps = [{"seed": e["seed"], "return_env": e["return_native"], "return_shaped": e["return_shaped"],
                    "fitness": by_seed[e["seed"]]["fitness"], "length": e["length"], "terminated": e["terminated"],
                    "term_sums": e.get("term_sums", {})} for e in mjx_eval["episodes"]]
            fit_mean, fit_std = gfit["mean"], gfit["std"]
            note = (f"fitness = contract fitness ({gfit['aggregate']} of `{gfit['per_step_expression']}`) evaluated on "
                    "the MJX env with named state; env_return_mean is the env's native return, for reference")
        else:
            eps = [{"seed": e["seed"], "return_env": e["return_native"], "return_shaped": e["return_shaped"],
                    "fitness": e["return_native"], "length": e["length"], "terminated": e["terminated"],
                    "term_sums": e.get("term_sums", {})} for e in mjx_eval["episodes"]]
            fit_mean = mjx_eval["mean_return_native"]
            fit_std = None
            note = ("fitness = native env return on the MJX env (no contract fitness was supplied for this run)")
        out.update({"seeds": mjx_eval["seeds"], "episodes": eps, "env_return_mean": mjx_eval["mean_return_native"],
                    "mean_return": mjx_eval["mean_return_native"], "mean_fitness": fit_mean,
                    "fitness_mean": fit_mean, "progress_mean": (gfit or {}).get("progress_mean"),
                    **{k: (gfit or {})[k] for k in ("milestones", "funnel_depth_mean", "exploit_checks") if (gfit or {}).get(k) is not None},
                    "shaped_return_mean": mjx_eval["mean_return_shaped"],
                    "episode_length_mean": mjx_eval["mean_length"], "termination_rate": mjx_eval["termination_rate"],
                    "video_url": _publish_eval_video(res.get("video_path"), job.id)
                                 or (artifacts.latest(session_id) or {}).get("video_url"),
                    "evaluator_of_record": f"mjx:{gpu_env}",
                    "fitness_note": note})
        if twin:
            out["twin_unavailable_reason"] = twin.get("reason")
        import numpy as np
        out["fitness_std"] = (fit_std if fit_std is not None
                              else round(float(np.std([e["return_native"] for e in mjx_eval["episodes"]])), 4))
        for k in ("keyframe_paths", "keyframe_urls"):
            out.setdefault(k, [])
        if res.get("video_path"):
            try:
                from core.config import VIDEO_SAVE_PATH
                kf = _keyframes_from_video(res["video_path"], Path(VIDEO_SAVE_PATH), f"forge-eval-{job.id}")
                out["keyframe_paths"], out["keyframe_urls"] = kf["paths"], kf["urls"]
            except Exception as e:  # noqa: BLE001  judge falls back to telemetry-only
                out["keyframe_error"] = f"{type(e).__name__}: {e}"
    artifacts.save_json(session_id, run_id, "forge_evaluation.json", out)
    return out
