"""``mjx`` trainer backend (alias ``brax_mjx``): Brax PPO on MJX / MuJoCo Playground envs, on the GPU.

The main app (backend/venv: torch, SB3, NO jax) never imports JAX. A training run is:

  1. build a JSON job spec (env, reward terms, PPO overrides, num_envs, seed, step budget, output dir),
  2. take the exclusive GPU lock (forge/gpu_lock.py; the local VLM server holds it exclusively too),
  3. launch ``<venv-jax python> -m gpu_worker spec.json`` as a subprocess,
  4. stream its ``RLS_EVENT {json}`` stdout lines to the same ``training_update`` progress messages the SB3 path
     emits (live run page), and
  5. collect artifacts (result.json, policy npz, params, eval trace, eval mp4).

The worker exits when the job ends, which is the only reliable way to return all JAX/XLA memory.
There is NO silent CPU fallback: a missing venv-jax, a missing GPU or a worker crash raises
``GPUBackendError`` with the worker's message.

Env vars: ``RLSTUDIO_JAX_PYTHON`` (python of the JAX venv; default ``backend/venv-jax/bin/python``).
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parents[2]
EVENT_PREFIX = "RLS_EVENT "
DEFAULT_EVAL_SEEDS = [42, 43, 44]


class GPUBackendError(RuntimeError):
    """The GPU worker could not run or failed (message carries the reason)."""


class GPUBackendUnavailable(GPUBackendError):
    """venv-jax missing (or not runnable)."""


def jax_python() -> str:
    path = os.getenv("RLSTUDIO_JAX_PYTHON") or str(BACKEND_DIR / "venv-jax" / "bin" / "python")
    return path


def jax_venv_available() -> bool:
    p = jax_python()
    return os.path.isfile(p) and os.access(p, os.X_OK)


def reward_spec_from_policy(reward_policy: Any) -> Optional[Dict[str, Any]]:
    """RewardPolicy -> worker reward spec (``None`` for the env's default reward / baseline arm)."""
    if reward_policy is None:
        return None
    terms = []
    for rule in reward_policy.rules:
        if rule.condition != "Expression":
            raise ValueError(f"GPU backend supports expression rules only; rule {rule.name or rule.id!r} uses "
                             f"condition {rule.condition!r}")
        terms.append({"name": rule.name or rule.id, "expression": rule.expression, "weight": float(rule.reward)})
    if not terms:
        return None
    return {"mode": getattr(reward_policy, "base_reward_mode", "add"), "terms": terms}


def resolve_gpu_env_id(environment_id: str) -> str:
    """Catalog id the worker trains: GPU ids as-is, Gymnasium Tier A ids via their Brax twin."""
    from training.trainer_backends import gpu_twin_of, is_gpu_env
    if is_gpu_env(environment_id):
        return environment_id
    twin = gpu_twin_of(environment_id)
    if twin is None:
        raise GPUBackendError(f"{environment_id} has no GPU (Brax/MJX/Playground) implementation")
    return twin


def build_job_spec(*, gpu_env_id: str, reward_spec: Optional[Dict[str, Any]], total_timesteps: int, seed: int,
                   output_dir: str, num_envs: Optional[int] = None, ppo: Optional[Dict[str, Any]] = None,
                   num_evals: Optional[int] = None, eval_seeds: Optional[List[int]] = None,
                   eval_horizon: Optional[int] = None, video: bool = True, require_gpu: bool = True,
                   env_config: Optional[Dict[str, Any]] = None, domain_randomization: Optional[Dict[str, Any]] = None,
                   resume: Optional[Dict[str, Any]] = None, robustness: Optional[bool] = None,
                   fitness: Optional[Dict[str, Any]] = None,
                   command_override: Optional[List[float]] = None) -> Dict[str, Any]:
    spec: Dict[str, Any] = {"env_id": gpu_env_id, "output_dir": output_dir, "seed": int(seed),
                            "total_timesteps": int(total_timesteps), "reward": reward_spec,
                            "require_gpu": bool(require_gpu),
                            "eval": {"seeds": list(eval_seeds or DEFAULT_EVAL_SEEDS), "video": bool(video)}}
    if num_envs:
        spec["num_envs"] = int(num_envs)
    if env_config:
        spec["env_config"] = dict(env_config)
    if ppo:
        spec["ppo"] = dict(ppo)
    if domain_randomization:
        spec["domain_randomization"] = dict(domain_randomization)
    if resume:
        spec["resume"] = dict(resume)
    if robustness is not None:
        spec["robustness"] = bool(robustness)
    if fitness:
        spec["fitness"] = {"per_step_expression": fitness["per_step_expression"],
                           "aggregate": fitness.get("aggregate", "mean")}
        if fitness.get("termination_value") is not None:
            spec["fitness"]["termination_value"] = float(fitness["termination_value"])
        if fitness.get("progress_expression"):
            spec["fitness"]["progress_expression"] = str(fitness["progress_expression"])
        for k in ("milestones", "exploit_checks"):   # funnel / shortcut probes ride in the fitness rollout
            if fitness.get(k):
                spec["fitness"][k] = [dict(x) for x in fitness[k]]
    if command_override:
        spec["command_override"] = [float(v) for v in command_override]
    if num_evals:
        spec["num_evals"] = int(num_evals)
    if eval_horizon:
        spec["eval"]["horizon"] = int(eval_horizon)
    return spec


def progress_message(event: Dict[str, Any], session_id: Optional[str], best_reward: float,
                     num_envs: Optional[int] = None) -> str:
    """Worker ``progress`` event -> the ``training_update`` JSON message the SB3 path publishes."""
    from utils.serialization import create_websocket_message
    reward = event.get("eval_reward")
    data = {
        "session_id": session_id, "backend": "mjx", "num_envs": num_envs,
        "episode": int(event.get("step", 0)), "current_timestep": int(event.get("step", 0)),
        "total_timesteps": int(event.get("total_steps", 0)),
        "average_reward": reward if reward is not None else 0.0,
        "current_reward": reward if reward is not None else 0.0,
        "best_reward": best_reward,
        "progress_percentage": round(100.0 * float(event.get("progress", 0.0)), 2),
        "elapsed_time_seconds": int(event.get("elapsed_s", 0) or 0),
        "estimated_time_remaining_seconds": int(event.get("eta_s") or 0),
        "steps_per_second": event.get("sps"),
        "episode_length_mean": event.get("eval_length"),
    }
    return create_websocket_message("training_update", data)


WORKER_LOG_MAX_BYTES = int(float(os.getenv("RLSTUDIO_WORKER_LOG_MAX_MB", "20")) * 1024 * 1024)
_NOISE_MARKERS = ("solver iterations limit reached", "To disable the print warning",
                  "linesearch iterations limit reached")


class BoundedLog:
    """Thread-safe ``worker.log`` writer that cannot fill a disk or kill the reader threads.

    * lines repeating one of the last few written lines are collapsed into ``[repeated N times]`` (a printf in a
      GPU kernel alternates two lines, so plain "same as previous line" is not enough),
    * total bytes are capped (``RLSTUDIO_WORKER_LOG_MAX_MB``, default 20); after that a single truncation note is
      written and further lines are only counted,
    * any OSError (ENOSPC, ...) disables file output for the rest of the run instead of raising; the run goes on,
    * the last ~2 KB of lines is kept in memory for error messages even when the file is truncated or unwritable.
    """

    def __init__(self, path: Path, max_bytes: int = WORKER_LOG_MAX_BYTES, window: int = 4):
        self.path, self.max_bytes, self.window = Path(path), int(max_bytes), window
        self._lock = threading.Lock()
        self._fh = None
        self._recent: List[str] = []
        self._repeats: Dict[str, int] = {}
        self.bytes_written = 0
        self.dropped_lines = 0
        self.truncated = False
        self.io_error: Optional[str] = None
        self._tail = ""
        try:
            self._fh = open(self.path, "w")
        except OSError as e:
            self.io_error = f"{type(e).__name__}: {e}"

    def _emit(self, text: str) -> None:
        self._tail = (self._tail + text)[-2000:]
        if self._fh is None:
            self.dropped_lines += 1
            return
        if self.bytes_written + len(text) > self.max_bytes:
            if not self.truncated:
                self.truncated = True
                note = f"[worker.log truncated at {self.max_bytes // (1024 * 1024)} MB; further output dropped]\n"
                self._raw(note)
            self.dropped_lines += 1
            return
        self._raw(text)

    def _raw(self, text: str) -> None:
        try:
            self._fh.write(text)
            self._fh.flush()
            self.bytes_written += len(text)
        except (OSError, ValueError) as e:
            self.io_error = f"{type(e).__name__}: {e}"
            logger.error("worker.log write failed (%s); log output disabled for this run", self.io_error)
            try:
                self._fh.close()
            except Exception:  # noqa: BLE001
                pass
            self._fh = None

    def _flush_repeats(self) -> None:
        for line, n in self._repeats.items():
            if n:
                self._emit(f"[repeated {n} times] {line.rstrip()[:120]}\n")
        self._repeats = {}

    def write(self, line: str) -> None:
        if not line.endswith("\n"):
            line += "\n"
        with self._lock:
            if line in self._recent:
                self._repeats[line] = self._repeats.get(line, 0) + 1
                return
            self._flush_repeats()
            self._recent = (self._recent + [line])[-self.window:]
            self._emit(line)

    def tail(self, n: int = 600) -> str:
        with self._lock:
            return self._tail[-n:]

    def close(self) -> None:
        with self._lock:
            self._flush_repeats()
            if self.dropped_lines and self.io_error:
                self._tail += f"[log output disabled: {self.io_error}]\n"
            if self._fh is not None:
                try:
                    self._fh.close()
                except OSError:
                    pass
                self._fh = None


def _clean_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env["PYTHONPATH"] = str(BACKEND_DIR)          # ROS & co leak through PYTHONPATH; the worker only needs this tree
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.85")
    env.setdefault("MUJOCO_GL", "egl")
    env["PYTHONUNBUFFERED"] = "1"
    env.update(extra or {})
    return env


def run_worker(spec: Dict[str, Any], *, on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
               cancel: Optional[threading.Event] = None, timeout_s: Optional[float] = None,
               extra_env: Optional[Dict[str, str]] = None, python: Optional[str] = None) -> Dict[str, Any]:
    """Run the JAX worker for ``spec``; returns the parsed ``result.json``. Raises GPUBackendError on failure."""
    py = python or jax_python()
    if not (os.path.isfile(py) and os.access(py, os.X_OK)):
        raise GPUBackendUnavailable(
            f"JAX GPU environment not found at {py}. Create it with `uv venv venv-jax --python 3.12 && "
            "uv pip install --python venv-jax/bin/python -r requirements-jax.txt` (see SETUP.md), or set "
            "RLSTUDIO_JAX_PYTHON. The GPU backend never falls back to CPU.")
    out_dir = Path(spec["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_path = out_dir / "job_spec.json"
    spec_path.write_text(json.dumps(spec, indent=2))
    log_path = out_dir / "worker.log"
    events: List[Dict[str, Any]] = []
    log = BoundedLog(log_path)
    proc = subprocess.Popen([py, "-u", "-m", "gpu_worker", str(spec_path)], cwd=str(BACKEND_DIR),
                            env=_clean_env(extra_env), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            errors="replace", bufsize=1)

    def read_stdout():
        try:
            for line in proc.stdout:
                if line.startswith(EVENT_PREFIX):
                    try:
                        ev = json.loads(line[len(EVENT_PREFIX):])
                    except ValueError:
                        continue
                    events.append(ev)
                    if on_event:
                        try:
                            on_event(ev)
                        except Exception:  # a broken UI callback must not kill the training run
                            logger.exception("progress callback failed")
                else:
                    log.write(line)
        except Exception:  # noqa: BLE001 - keep draining; a dead reader would block the worker on a full pipe
            logger.exception("worker stdout reader failed")
            for _ in proc.stdout:
                pass

    def read_stderr():
        try:
            for line in proc.stderr:
                log.write(line)
        except Exception:  # noqa: BLE001
            logger.exception("worker stderr reader failed")
            for _ in proc.stderr:
                pass

    threads = [threading.Thread(target=read_stdout, daemon=True), threading.Thread(target=read_stderr, daemon=True)]
    for t in threads:
        t.start()
    started = time.time()
    reason = None
    while proc.poll() is None:
        if cancel is not None and cancel.is_set():
            reason = "cancelled"
        elif timeout_s and time.time() - started > timeout_s:
            reason = f"timed out after {timeout_s:.0f}s"
        if reason:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
            break
        time.sleep(0.2)
    proc.wait()
    for t in threads:
        t.join(timeout=10)
    log.close()
    if reason:
        raise GPUBackendError(f"GPU worker {reason}")
    errors = [e for e in events if e.get("type") == "error"]
    if proc.returncode != 0 or errors:
        msg = errors[-1]["message"] if errors else f"worker exited with code {proc.returncode}"
        code = errors[-1].get("code") if errors else None
        tail = ""
        if not errors:
            tail = " | log tail: " + log.tail()
        raise GPUBackendError(f"GPU worker failed ({code or 'exit ' + str(proc.returncode)}): {msg}{tail}")
    result_path = out_dir / "result.json"
    if not result_path.is_file():
        raise GPUBackendError(f"GPU worker finished without writing {result_path}")
    return json.loads(result_path.read_text())


class BraxMJXBackend:
    name = "mjx"

    def supports(self, environment_id: str, algorithm: str) -> bool:
        from training.trainer_backends import gpu_twin_of, is_gpu_env
        return algorithm.upper() == "PPO" and (is_gpu_env(environment_id) or gpu_twin_of(environment_id) is not None)

    def train(self, *, environment_id: str, algorithm: str = "PPO", reward_policy: Any = None,
              total_timesteps: int, seed: int = 0, compute: Optional[Dict[str, Any]] = None,
              output_dir: Optional[str] = None, progress_callback: Optional[Callable[[str], None]] = None,
              session_id: Optional[str] = None, cancel: Optional[threading.Event] = None,
              timeout_s: Optional[float] = None, **spec_kwargs) -> Dict[str, Any]:
        """Train and evaluate on the GPU. ``compute`` may carry ``num_envs``, ``ppo`` (hyperparameter overrides),
        ``domain_randomization`` (contract DR dict), ``resume`` ({"params_path", "steps_before"}, successive
        halving), ``robustness`` (False skips the robustness scenarios), ``gpu_lock`` (False only in tests),
        ``lock_timeout_s``, ``env`` (extra worker env vars) and
        ``require_gpu`` (False only for CPU plumbing tests).

        Returns {"checkpoint_path" (numpy policy .npz), "result", "result_path", "video_path", "episode_terms",
        "gpu_env_id", "output_dir"}.
        """
        if algorithm.upper() != "PPO":
            raise GPUBackendError(f"The GPU backend implements PPO only (got {algorithm})")
        compute = dict(compute or {})
        gpu_env = resolve_gpu_env_id(environment_id)
        out_dir = output_dir or tempfile.mkdtemp(prefix=f"mjx-{gpu_env}-", dir=str(BACKEND_DIR / "runs")
                                                 if (BACKEND_DIR / "runs").is_dir() else None)
        spec = build_job_spec(gpu_env_id=gpu_env, reward_spec=reward_spec_from_policy(reward_policy),
                              total_timesteps=total_timesteps, seed=seed, output_dir=str(out_dir),
                              num_envs=compute.get("num_envs"), ppo=compute.get("ppo"),
                              env_config=compute.get("env_config"), require_gpu=compute.get("require_gpu", True),
                              domain_randomization=compute.get("domain_randomization"), resume=compute.get("resume"),
                              robustness=compute.get("robustness"),
                              command_override=compute.get("command_override"), **spec_kwargs)
        best = [float("-inf")]
        n_envs = [spec.get("num_envs")]

        def on_event(ev):
            if ev.get("type") == "start" and ev.get("num_envs"):
                n_envs[0] = ev["num_envs"]
            if ev.get("type") == "progress" and progress_callback is not None:
                r = ev.get("eval_reward")
                if r is not None:
                    best[0] = max(best[0], r)
                progress_callback(progress_message(ev, session_id, best[0] if best[0] > float("-inf") else 0.0, n_envs[0]))

        lock = None
        if compute.get("gpu_lock", True):
            from forge.gpu_lock import GPULock
            lock = GPULock().acquire(shared=False, timeout=compute.get("lock_timeout_s"),
                                     what=f"mjx training {gpu_env}")
        try:
            result = run_worker(spec, on_event=on_event, cancel=cancel, timeout_s=timeout_s,
                                extra_env=compute.get("env"))
        finally:
            if lock is not None:
                lock.release()
        terms = []
        for ep in result["eval"]["episodes"]:
            terms.append({"seed": ep["seed"], "length": ep["length"], "reward": ep["return_shaped"],
                          "original_reward": ep["return_native"], "terms": ep.get("term_sums", {})})
        art = result["artifacts"]
        return {"checkpoint_path": art["policy_numpy"], "result": result,
                "result_path": str(Path(out_dir) / "result.json"), "video_path": art.get("eval_video"),
                "episode_terms": terms, "gpu_env_id": gpu_env, "output_dir": str(out_dir),
                "training_compute": {"trainer_backend": "mjx", "device": result["provenance"]["gpu"]["device"],
                                     "n_envs": result["provenance"]["num_envs"], "vec_env": "jax-vmap",
                                     "steps_per_s": result["training"]["steps_per_s"]}}


def twin_evaluation(train_result: Dict[str, Any], gym_env_id: str, *, seeds: List[int], max_steps: int,
                    fitness_spec: Any = None, reward_policy: Any = None, video_dir: Optional[Path] = None,
                    video_stem: str = "mjx-twin-eval") -> Dict[str, Any]:
    """Evaluate a Tier A policy on its Gymnasium v5 twin (the evaluator of record), if the observation layout
    is verified identical. Returns ``{"available": False, "reason": ...}`` otherwise; never invents numbers."""
    from training.backends.numpy_policy import TWIN_ENV_KWARGS, check_obs_parity
    trace = train_result["result"]["artifacts"]["eval_trace"]
    parity = check_obs_parity(trace, gym_env_id)
    if not parity["ok"]:
        return {"available": False, "reason": parity["reason"], "parity": parity}
    from policy_loop.evaluator import evaluate_generic
    ev = evaluate_generic(checkpoint_path=Path(train_result["checkpoint_path"]), environment_id=gym_env_id,
                          algorithm_id="PPO", seeds=seeds, max_steps=max_steps, fitness_spec=fitness_spec,
                          reward_policy=reward_policy, video_dir=video_dir, video_stem=video_stem,
                          environment_kwargs=TWIN_ENV_KWARGS.get(gym_env_id))
    return {"available": True, "parity": parity, "evaluation": ev}


def dry_run_candidate(gpu_env_id: str, reward_spec: Optional[Dict[str, Any]], *, episodes: int = 2, steps: int = 60,
                      timeout_s: float = 600.0) -> Dict[str, Any]:
    """CPU-only dry run of reward terms on a GPU catalog env (forge validation; never touches the GPU/lock).

    Returns {"errors", "warnings", "random_native_return", ...}. Raises GPUBackendUnavailable without venv-jax.
    """
    py = jax_python()
    if not (os.path.isfile(py) and os.access(py, os.X_OK)):
        raise GPUBackendUnavailable(f"JAX environment not found at {py}; GPU envs need venv-jax (see SETUP.md)")
    with tempfile.TemporaryDirectory(prefix="mjx-dryrun-") as td:
        spec_path = Path(td) / "spec.json"
        spec_path.write_text(json.dumps({"env_id": gpu_env_id, "reward": reward_spec, "episodes": episodes,
                                         "steps": steps}))
        env = _clean_env({"JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": ""})
        try:
            proc = subprocess.run([py, "-u", "-m", "gpu_worker.dryrun", str(spec_path)], cwd=str(BACKEND_DIR),
                                  env=env, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {"errors": [f"dry run timed out after {timeout_s:.0f}s"], "warnings": [],
                    "random_native_return": None}
    for line in proc.stdout.splitlines():
        if line.startswith(EVENT_PREFIX):
            ev = json.loads(line[len(EVENT_PREFIX):])
            if ev.get("type") == "dryrun":
                return ev
    return {"errors": [f"dry run produced no result (exit {proc.returncode}): {proc.stderr[-400:]}"], "warnings": [],
            "random_native_return": None}
