"""Helpers for colab/rl_studio_colab.ipynb (no project code is modified; this only drives it).

Design: the repo's GPU trainer is a *subprocess* (``python -m gpu_worker spec.json`` in a JAX venv, see
backend/training/backends/brax_mjx.py). The notebook does the same on Colab: it builds a private venv
(default /content/venv-jax) with the pinned JAX/MJX/Brax/Playground stack, so Colab's own preinstalled
numpy/jax/tensorflow are never touched, and runs the worker with ``cwd=backend``.
Events from the worker arrive as ``RLS_EVENT {json}`` stdout lines (same protocol the web app uses).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

EVENT_PREFIX = "RLS_EVENT "
JAX_VERSION = "0.12.1"
HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- environment / setup
def in_colab() -> bool:
    return "google.colab" in sys.modules or bool(os.environ.get("COLAB_RELEASE_TAG"))


def sh(cmd: str, check: bool = True, env: Optional[Dict[str, str]] = None, quiet: bool = False) -> str:
    """Run a shell command, stream its output into the cell, raise with the tail on failure."""
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env={**os.environ, **(env or {})}, executable="/bin/bash")
    lines: List[str] = []
    for line in p.stdout:  # type: ignore[union-attr]
        lines.append(line)
        if not quiet:
            print(line, end="")
    p.wait()
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {cmd}\n" + "".join(lines[-25:]))
    return "".join(lines)


def ensure_kernel_deps(packages=("anthropic", "pydantic", "imageio", "imageio-ffmpeg")) -> None:
    """Install into the *notebook kernel* only what is missing (the forge's designer/judge run there)."""
    import importlib.util
    mods = {"anthropic": "anthropic", "pydantic": "pydantic", "imageio": "imageio", "imageio-ffmpeg": "imageio_ffmpeg"}
    missing = [p for p in packages if importlib.util.find_spec(mods[p]) is None]
    if not missing:
        return
    have_pip = importlib.util.find_spec("pip") is not None
    cmd = (f"{sys.executable} -m pip install -q " if have_pip else f"uv pip install -q --python {sys.executable} ") + " ".join(missing)
    sh(cmd, check=False)


def nvidia_info() -> Dict[str, Any]:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap",
                                       "--format=csv,noheader"], text=True, stderr=subprocess.DEVNULL).strip()
        name, drv, mem, cc = [x.strip() for x in out.splitlines()[0].split(",")]
        return {"name": name, "driver": drv, "memory": mem, "compute_cap": cc}
    except Exception:
        return {}


def choose_jax_extra(requested: str = "auto") -> str:
    """'cuda13' | 'cuda12' | 'cpu'. auto: cpu without NVIDIA GPU, cuda13 for driver >= 580, else cuda12."""
    if requested != "auto":
        return requested
    info = nvidia_info()
    if not info:
        return "cpu"
    try:
        major = int(info["driver"].split(".")[0])
    except ValueError:
        major = 0
    return "cuda13" if major >= 580 else "cuda12"


def venv_python(venv_dir: str) -> str:
    return str(Path(venv_dir) / "bin" / "python")


def install_stack(venv_dir: str, jax_extra: str = "auto") -> str:
    """Create/refresh the worker venv. Idempotent: a venv stamped with the same pins is left alone."""
    extra = choose_jax_extra(jax_extra)
    jax_req = f"jax=={JAX_VERSION}" if extra == "cpu" else f"jax[{extra}]=={JAX_VERSION}"
    reqs = (HERE / "requirements-colab.txt").read_text()
    stamp_text = jax_req + "\n" + reqs
    py, stamp = venv_python(venv_dir), Path(venv_dir) / ".rls_stamp"
    if os.path.exists(py) and stamp.exists() and stamp.read_text() == stamp_text:
        print(f"worker venv up to date ({jax_req}): {venv_dir}")
        return py
    if shutil.which("uv") is None:
        sh(f"{sys.executable} -m pip install -q uv")
    uv = shutil.which("uv") or f"{sys.executable} -m uv"
    pyver = f"{sys.version_info.major}.{sys.version_info.minor}"
    shutil.rmtree(venv_dir, ignore_errors=True)
    sh(f"{uv} venv {venv_dir} --python {pyver} -q")
    req_file = Path(venv_dir) / "requirements.txt"
    req_file.write_text(jax_req + "\n" + "\n".join(l for l in reqs.splitlines() if l and not l.startswith("#")) + "\n")
    t0 = time.time()
    sh(f"{uv} pip install -q --python {py} -r {req_file}")
    stamp.write_text(stamp_text)
    print(f"installed {jax_req} + MuJoCo/MJX/Brax/Playground in {time.time() - t0:.0f}s -> {venv_dir}")
    return py


def setup_rendering() -> str:
    """Pick a MuJoCo GL backend: EGL (GPU runtimes) or OSMesa (CPU runtimes). Returns the backend name."""
    if in_colab() and shutil.which("apt-get"):
        sh("apt-get -qq install -y libegl1 libgl1 libosmesa6 > /dev/null 2>&1", check=False, quiet=True)
    gl = "egl" if nvidia_info() or os.path.exists("/usr/lib/x86_64-linux-gnu/libEGL.so.1") else "osmesa"
    os.environ["MUJOCO_GL"] = gl
    return gl


def worker_env(backend_dir: str, cpu: bool = False) -> Dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env.update(PYTHONPATH=str(backend_dir), PYTHONUNBUFFERED="1", XLA_PYTHON_CLIENT_PREALLOCATE="false",
               XLA_PYTHON_CLIENT_MEM_FRACTION=env.get("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.8"),
               MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"))
    if cpu:
        env["JAX_PLATFORMS"] = "cpu"
    return env


def gpu_check(py: str, backend_dir: str) -> Dict[str, Any]:
    code = ("import jax, json; d=jax.devices()[0]; "
            "print(json.dumps({'jax': jax.__version__, 'backend': jax.default_backend(), 'device': str(d), "
            "'kind': getattr(d,'device_kind',None)}))")
    out = subprocess.run([py, "-c", code], capture_output=True, text=True, env=worker_env(backend_dir), cwd=backend_dir)
    if out.returncode != 0:
        raise RuntimeError("JAX failed to start in the worker venv:\n" + out.stderr[-1500:])
    return json.loads(out.stdout.strip().splitlines()[-1])


# --------------------------------------------------------------------------- catalog / schema
def load_catalog(backend_dir: str) -> List[Dict[str, Any]]:
    return json.loads((Path(backend_dir) / "configs" / "gpu" / "gpu_env_catalog.json").read_text())["envs"]


def catalog_table(backend_dir: str, contains: str = "", only_with_schema: bool = True) -> str:
    """Plain-text table of the GPU catalog (id, obs, actions, default PPO budget). Marks envs that have named state."""
    rows = []
    for e in load_catalog(backend_dir):
        if contains.lower() not in e["env_id"].lower():
            continue
        rows.append((e["env_id"], e["suite"], e["obs_shape"], e["action_size"], e.get("default_num_envs"),
                     e.get("default_num_timesteps")))
    w = max([len(r[0]) for r in rows] + [6])
    lines = [f"{'env_id':<{w}}  obs        act  default_envs  default_steps"]
    for r in rows:
        lines.append(f"{r[0]:<{w}}  {str(r[2]):<9}  {r[3]:<3}  {str(r[4]):<12}  {r[5]}")
    return "\n".join(lines) + f"\n({len(rows)} envs)"


def _run_py(py: str, backend_dir: str, code: str, cpu: bool = True, timeout: int = 600) -> str:
    r = subprocess.run([py, "-c", code], capture_output=True, text=True, env=worker_env(backend_dir, cpu=cpu),
                       cwd=backend_dir, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-2000:])
    return r.stdout


def schema_text(py: str, backend_dir: str, env_id: str) -> str:
    """The named state variables a reward expression may use for ``env_id`` (the same text the forge designer sees)."""
    code = ("import rewards.state_schema_mjx\nfrom rewards.state_schema import get_schema\n"
            f"s = get_schema({env_id!r}, 'mjx')\nprint(s.describe() if s else 'NO_SCHEMA')")
    out = _run_py(py, backend_dir, code).strip()
    if out == "NO_SCHEMA":
        return (f"{env_id} has no named-state schema: reward expressions can only use obs[i], action[i], t, "
                "original_reward and info[...] there.")
    return out


def check_reward(py: str, backend_dir: str, env_id: str, terms: List[Dict[str, Any]], mode: str, work_dir: str) -> Dict[str, Any]:
    """Compile with rewards.compile_jax and run the terms on the env with random actions (CPU, ~1 min first time)."""
    spec = {"env_id": env_id, "reward": {"mode": mode, "terms": terms}, "episodes": 2, "steps": 60}
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    p = Path(work_dir) / "dryrun_spec.json"
    p.write_text(json.dumps(spec))
    r = subprocess.run([py, "-m", "gpu_worker.dryrun", str(p)], capture_output=True, text=True,
                       env=worker_env(backend_dir, cpu=True), cwd=backend_dir, timeout=900)
    for line in r.stdout.splitlines():
        if line.startswith(EVENT_PREFIX):
            ev = json.loads(line[len(EVENT_PREFIX):])
            if ev.get("type") == "dryrun":
                return ev
    return {"errors": ["dry run produced no result: " + r.stderr[-800:]], "warnings": []}


# --------------------------------------------------------------------------- training
def build_spec(env_id: str, out_dir: str, steps: int, num_envs: Optional[int], seed: int, terms=None, mode="add",
               num_evals: int = 6, eval_seeds=(42, 43), horizon: Optional[int] = None, fitness=None,
               require_gpu: bool = True, video: bool = True, ppo: Optional[dict] = None) -> Dict[str, Any]:
    spec: Dict[str, Any] = {"env_id": env_id, "output_dir": out_dir, "seed": int(seed), "total_timesteps": int(steps),
                            "reward": {"mode": mode, "terms": terms} if terms else None,
                            "require_gpu": require_gpu, "num_evals": int(num_evals),
                            "eval": {"seeds": list(eval_seeds), "video": video}}
    if num_envs:
        spec["num_envs"] = int(num_envs)
    if horizon:
        spec["eval"]["horizon"] = int(horizon)
    if fitness:
        spec["fitness"] = {"per_step_expression": fitness["per_step_expression"], "aggregate": fitness.get("aggregate", "mean")}
    if ppo:
        spec["ppo"] = ppo
    return spec


def _display_available():
    try:
        from IPython.display import HTML, display  # noqa: F401
        return True
    except Exception:
        return False


def run_worker(py: str, backend_dir: str, spec: Dict[str, Any], label: str = "train", timeout_s: Optional[float] = None,
               live: bool = True, cpu: bool = False) -> Dict[str, Any]:
    """Run one worker job with a live progress bar; returns the parsed result.json. Raises RuntimeError on failure."""
    out_dir = Path(spec["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_path = out_dir / "job_spec.json"
    spec_path.write_text(json.dumps(spec, indent=2))
    proc = subprocess.Popen([py, "-u", "-m", "gpu_worker", str(spec_path)], cwd=backend_dir,
                            env=worker_env(backend_dir, cpu=cpu), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace", bufsize=1)
    handle = None
    if live and _display_available():
        from IPython.display import HTML, display
        handle = display(HTML(f"<pre>[{label}] starting (JIT compile of PPO takes 1-3 min before the first progress)...</pre>"),
                         display_id=True)
    events, log_tail, errors = [], [], []
    t0 = time.time()
    last_print = 0.0
    for line in proc.stdout:  # type: ignore[union-attr]
        if line.startswith(EVENT_PREFIX):
            try:
                ev = json.loads(line[len(EVENT_PREFIX):])
            except ValueError:
                continue
            events.append(ev)
            t = ev.get("type")
            if t == "error":
                errors.append(ev.get("message", "error"))
            if t == "progress":
                frac = float(ev.get("progress") or 0)
                bar = "#" * int(30 * frac) + "." * (30 - int(30 * frac))
                rew = ev.get("eval_reward")
                msg = (f"[{label}] [{bar}] {100 * frac:5.1f}%  step {ev.get('step'):,}/{ev.get('total_steps'):,}  "
                       f"eval_reward {rew if rew is None else round(rew, 2)}  sps {int(ev.get('sps') or 0):,}  "
                       f"elapsed {ev.get('elapsed_s')}s eta {ev.get('eta_s')}s")
                if handle is not None:
                    handle.update(HTML(f"<pre>{msg}</pre>"))
                elif time.time() - last_print > 5 or frac >= 1:
                    print(msg, flush=True)
                    last_print = time.time()
            elif t == "start":
                print(f"[{label}] worker started on {ev.get('device', {}).get('device')} | num_envs={ev.get('num_envs')} "
                      f"planned_steps={ev.get('planned_timesteps'):,} reward_terms={ev.get('reward_terms')}", flush=True)
        else:
            log_tail = (log_tail + [line.rstrip()])[-15:]
        if timeout_s and time.time() - t0 > timeout_s:
            proc.kill()
            raise RuntimeError(f"worker timed out after {timeout_s}s")
    proc.wait()
    if proc.returncode != 0 or errors:
        raise RuntimeError(f"worker failed (exit {proc.returncode}): {errors[-1] if errors else ''}\n" + "\n".join(log_tail))
    return json.loads((out_dir / "result.json").read_text())


def train_cached(py: str, backend_dir: str, spec: Dict[str, Any], label: str = "train", force: bool = False,
                 **kw) -> Dict[str, Any]:
    """Idempotent wrapper: if ``output_dir`` already holds a result for the identical spec, reuse it."""
    out = Path(spec["output_dir"])
    prev, res = out / "job_spec.json", out / "result.json"
    if not force and prev.exists() and res.exists() and json.loads(prev.read_text()) == json.loads(json.dumps(spec)):
        print(f"[{label}] identical finished run found in {out}; reusing it (pass force=True to retrain)")
        return json.loads(res.read_text())
    return run_worker(py, backend_dir, spec, label=label, **kw)


def summarize(res: Dict[str, Any]) -> Dict[str, Any]:
    ev, tr = res["eval"], res["training"]
    return {"reward_mode": res["reward"]["mode"], "steps": tr["timesteps_done"], "train_s": tr["wall_clock_s"],
            "steps_per_s": tr["steps_per_s"], "eval_native_return": ev["mean_return_native"],
            "eval_len": ev.get("mean_length"), "fitness": (res.get("fitness") or {}).get("mean"),
            "video": (res.get("video") or {}).get("path")}


# --------------------------------------------------------------------------- display
def show_video(path: Optional[str], width: int = 480):
    from IPython.display import Video, display
    if path and Path(path).is_file():
        display(Video(path, embed=True, width=width, html_attributes="controls loop autoplay muted"))
    else:
        print("no video was rendered (see worker log); rendering is best-effort")


def plot_curves(results: Dict[str, Dict[str, Any]], title: str = ""):
    import matplotlib
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for name, res in results.items():
        c = [r for r in res["training"]["curve"] if "eval/episode_reward" in r]
        if c:
            ax.plot([r["step"] for r in c], [r["eval/episode_reward"] for r in c], marker="o", label=name)
    ax.set_xlabel("environment steps")
    ax.set_ylabel("eval episode reward (what each run optimises)")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=.3)
    plt.show()


def compare_table(results: Dict[str, Dict[str, Any]]) -> str:
    """Native (env's own) return is the only apples-to-apples number: training rewards differ between runs."""
    rows = ["run".ljust(18) + "native_return  ep_len  steps        train_s  steps/s"]
    for n, r in results.items():
        s = summarize(r)
        rows.append(f"{n:<18}{s['eval_native_return']:<14.2f} {s['eval_len'] if s['eval_len'] is not None else '-':<6} "
                    f"{s['steps']:<12,} {s['train_s']:<8} {s['steps_per_s']}")
    return "\n".join(rows)


# --------------------------------------------------------------------------- UI via Colab proxy
def start_backend_ui(backend_dir: str, port: int = 8000) -> subprocess.Popen:
    """Start the FastAPI backend (needs the heavy main requirements.txt, see colab/README.md)."""
    return subprocess.Popen([sys.executable, "-m", "uvicorn", "main:app", "--port", str(port)], cwd=backend_dir,
                            env={**os.environ, "PYTHONPATH": str(backend_dir)})
