"""Lifecycle manager for the local OpenAI-compatible model server.

One model is resident at a time. ``ensure(profile)`` starts it if needed (stopping a different
resident profile first), waits for ``/health`` and ``/v1/models``, and holds the exclusive GPU lock
while a GPU-resident server runs and forge training uses CUDA. ``end_generation()`` stops it
unless keep-alive applies (``FORGE_LOCAL_KEEP_ALIVE``: auto = keep only when training is on CPU).
"""
from __future__ import annotations

import atexit
import logging
import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import List, Optional

import requests

from .gpu_lock import GPULock, training_uses_gpu
from .local_models import ModelProfile, local_port

logger = logging.getLogger(__name__)

LOG_DIR = Path(__file__).resolve().parents[1] / "logs"


class LocalServerError(RuntimeError):
    pass


def startup_timeout_s() -> float:
    try:
        return float(os.getenv("FORGE_LOCAL_STARTUP_TIMEOUT_S", "600"))
    except ValueError:
        return 600.0


def keep_alive_enabled(environment_id: Optional[str] = None) -> bool:
    value = os.getenv("FORGE_LOCAL_KEEP_ALIVE", "auto").strip().lower()
    gpu_training = training_uses_gpu(environment_id)
    if value in ("1", "true", "yes", "on"):
        if gpu_training:
            logger.warning("FORGE_LOCAL_KEEP_ALIVE=true ignored: forge training uses CUDA, so the model "
                           "server must leave the GPU before the next generation trains.")
            return False
        return True
    if value in ("0", "false", "no", "off"):
        return False
    return not gpu_training  # auto


def build_command(profile: ModelProfile, port: int, host: str = "127.0.0.1") -> List[str]:
    """Command line that serves ``profile`` (managed servers only)."""
    if profile.command:
        return [str(a).format(port=port, host=host, ctx=profile.ctx, model_name=profile.model_name)
                for a in profile.command]
    if profile.server == "llama.cpp":
        binary = os.getenv("FORGE_LOCAL_LLAMA_SERVER", "llama-server")
        models_dir = os.getenv("FORGE_LOCAL_MODELS_DIR")
        cmd = [binary]
        local_gguf = Path(models_dir, profile.gguf_file) if models_dir and profile.gguf_file else None
        if local_gguf and local_gguf.is_file():
            cmd += ["-m", str(local_gguf)]
            if profile.mmproj and profile.supports_images:
                mm = Path(models_dir, profile.mmproj)
                if not mm.is_file():
                    raise LocalServerError(f"mmproj {mm} not found next to {local_gguf}")
                cmd += ["--mmproj", str(mm)]
        elif profile.hf_repo and profile.quant:
            # -hf repo:QUANT downloads the GGUF and its mmproj (vision projector) into the HF cache.
            cmd += ["-hf", f"{profile.hf_repo}:{profile.quant}"]
            if not profile.supports_images:
                cmd += ["--no-mmproj"]
        else:
            raise LocalServerError(f"Profile {profile.id} has neither a local gguf_file nor hf_repo+quant")
        cmd += ["--host", host, "--port", str(port), "-c", str(profile.ctx), "--alias", profile.model_name]
        return cmd + list(profile.launch_args)
    if profile.server == "vllm":
        return ["vllm", "serve", profile.hf_repo or profile.model_name, "--host", host, "--port", str(port),
                "--served-model-name", profile.model_name] + list(profile.launch_args)
    raise LocalServerError(f"Profile {profile.id} (server={profile.server}) is not started by RL Studio")


def base_url_for(profile: ModelProfile, port: Optional[int] = None) -> str:
    if profile.is_managed:
        return f"http://127.0.0.1:{port or local_port()}/v1"
    if not profile.base_url:
        raise LocalServerError(f"Profile {profile.id} needs a base_url")
    return profile.base_url.rstrip("/")


def _root(base_url: str) -> str:
    return base_url[:-3] if base_url.endswith("/v1") else base_url


def check_health(base_url: str, timeout: float = 5.0, check_health_endpoint: bool = True) -> bool:
    """True when the server answers /health (if it has one) and /v1/models with 200."""
    try:
        if check_health_endpoint:
            r = requests.get(f"{_root(base_url)}/health", timeout=timeout)
            if r.status_code != 200:
                return False
        r = requests.get(f"{base_url}/models", timeout=timeout)
        return r.status_code == 200
    except requests.RequestException:
        return False


class LocalModelManager:
    def __init__(self):
        self._lock = threading.RLock()
        self.profile: Optional[ModelProfile] = None
        self.base_url: Optional[str] = None
        self.process: Optional[subprocess.Popen] = None
        self.owned = False
        self._gpu_lock = GPULock()
        self._log_file = None
        self.starts = 0  # for tests / diagnostics
        self.environment_id: Optional[str] = None  # forge env of the latest call: GPU envs always train on CUDA

    # -- public ---------------------------------------------------------------------------
    def ensure(self, profile: ModelProfile, environment_id: Optional[str] = None) -> str:
        """Make ``profile`` the resident, healthy model and return its base URL."""
        with self._lock:
            if environment_id:
                self.environment_id = environment_id
            if self.profile is not None and self.profile.id == profile.id and self.base_url:
                if self.process is None or self.process.poll() is None:
                    if check_health(self.base_url, check_health_endpoint=profile.is_managed):
                        return self.base_url
                logger.warning("Local model %s is no longer healthy; restarting", profile.id)
            self._stop_locked()
            return self._start_locked(profile)

    def end_generation(self) -> None:
        """Call when a generation's judge/design work is done (and before training starts)."""
        with self._lock:
            if self.profile is None:
                self._gpu_lock.release()
                return
            if keep_alive_enabled(self.environment_id):
                logger.info("Keeping local model %s alive (training does not use the GPU)", self.profile.id)
                self._gpu_lock.release()
                return
            self._stop_locked()

    def shutdown(self) -> None:
        with self._lock:
            self._stop_locked()

    @property
    def resident_profile_id(self) -> Optional[str]:
        return self.profile.id if self.profile else None

    # -- internals ------------------------------------------------------------------------
    def _uses_gpu(self, profile: ModelProfile) -> bool:
        return profile.server in ("llama.cpp", "vllm", "ollama")

    def _start_locked(self, profile: ModelProfile) -> str:
        if self._uses_gpu(profile) and training_uses_gpu(self.environment_id):
            # Wait for every CUDA training job to finish; block new ones while resident.
            self._gpu_lock.acquire(shared=False, what=f"local model {profile.id}")
        base_url = base_url_for(profile)
        try:
            if not profile.is_managed:
                # External/Ollama endpoints may not expose /health; /v1/models is the common check.
                if not check_health(base_url, check_health_endpoint=False):
                    raise LocalServerError(f"{profile.server} endpoint {base_url} is not reachable")
                self.profile, self.base_url, self.process, self.owned = profile, base_url, None, False
                return base_url
            if check_health(base_url):
                logger.warning("A server already answers on %s; using it as-is (not started or stopped by RL "
                               "Studio). Use the 'external' profile to make this explicit.", base_url)
                self.profile, self.base_url, self.process, self.owned = profile, base_url, None, False
                return base_url
            cmd = build_command(profile, local_port())
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            log_path = LOG_DIR / f"local-model-{profile.id}.log"
            self._log_file = open(log_path, "ab")
            logger.info("Starting local model %s: %s (log: %s)", profile.id, " ".join(cmd), log_path)
            self.process = subprocess.Popen(cmd, stdout=self._log_file, stderr=subprocess.STDOUT,
                                            start_new_session=True)
            self.owned = True
            self.starts += 1
            deadline = time.monotonic() + startup_timeout_s()
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise LocalServerError(
                        f"Local model server for {profile.id} exited with code {self.process.returncode}; see {log_path}")
                if check_health(base_url, timeout=2.0):
                    self.profile, self.base_url = profile, base_url
                    logger.info("Local model %s is ready at %s", profile.id, base_url)
                    return base_url
                time.sleep(1.0)
            raise LocalServerError(f"Local model {profile.id} not healthy after {startup_timeout_s():.0f}s; see {log_path}")
        except Exception:
            self.profile = profile
            self._stop_locked()
            raise

    def _stop_locked(self) -> None:
        profile, proc = self.profile, self.process
        try:
            if proc is not None and self.owned and proc.poll() is None:
                logger.info("Stopping local model %s (pid %s)", profile.id if profile else "?", proc.pid)
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError):
                    proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        proc.kill()
                    proc.wait(timeout=10)
            elif profile is not None and profile.server == "ollama" and self.base_url:
                try:  # unload weights from VRAM; the daemon itself keeps running
                    requests.post(f"{_root(self.base_url)}/api/generate",
                                  json={"model": profile.model_name, "keep_alive": 0}, timeout=30)
                except requests.RequestException as e:
                    logger.warning("Could not unload Ollama model %s: %s", profile.model_name, e)
        finally:
            if self._log_file is not None:
                try:
                    self._log_file.close()
                except Exception:
                    pass
                self._log_file = None
            self.profile, self.base_url, self.process, self.owned = None, None, None, False
            # Only after the process has exited (VRAM returned) may CUDA training proceed.
            self._gpu_lock.release()


_MANAGER: Optional[LocalModelManager] = None
_MANAGER_LOCK = threading.Lock()


def get_manager() -> LocalModelManager:
    global _MANAGER
    with _MANAGER_LOCK:
        if _MANAGER is None:
            _MANAGER = LocalModelManager()
            atexit.register(_MANAGER.shutdown)
        return _MANAGER
