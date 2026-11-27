"""Cross-process GPU reader/writer lock (fcntl.flock on a shared file).

* CUDA training jobs hold a SHARED lock (several workers may train on the GPU together).
* The local model server holds an EXCLUSIVE lock while it is resident on the GPU.

So a VLM/LLM server never co-resides with CUDA training: the server waits until every CUDA
training job has released its shared lock, and new CUDA training jobs wait until the server has
stopped. CPU-only training never takes the lock. The lock is tied to an open file description,
so it is released automatically if the holding process dies.
"""
from __future__ import annotations

import fcntl
import logging
import os
import tempfile
import time
from contextlib import contextmanager
from typing import Iterator, Optional

logger = logging.getLogger(__name__)


class GPULockTimeout(TimeoutError):
    pass


def lock_path() -> str:
    return os.getenv("FORGE_GPU_LOCK_PATH") or os.path.join(tempfile.gettempdir(), "rl-studio-gpu.lock")


def lock_timeout_s() -> float:
    try:
        return float(os.getenv("FORGE_GPU_LOCK_TIMEOUT_S", "14400"))
    except ValueError:
        return 14400.0


class GPULock:
    """One handle = one lock holder. ``acquire(shared=...)`` / ``release()``; reentrant-safe no-ops."""

    def __init__(self, path: Optional[str] = None):
        self.path = path or lock_path()
        self._fd: Optional[int] = None
        self.mode: Optional[str] = None

    @property
    def held(self) -> bool:
        return self._fd is not None

    def acquire(self, shared: bool, timeout: Optional[float] = None, poll_s: float = 0.5,
                what: str = "") -> "GPULock":
        if self._fd is not None:
            return self
        timeout = lock_timeout_s() if timeout is None else timeout
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o666)
        flag = (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB
        deadline = time.monotonic() + timeout
        last_log = 0.0
        while True:
            try:
                fcntl.flock(fd, flag)
                self._fd = fd
                self.mode = "shared" if shared else "exclusive"
                return self
            except BlockingIOError:
                now = time.monotonic()
                if now >= deadline:
                    os.close(fd)
                    raise GPULockTimeout(
                        f"Timed out after {timeout:.0f}s waiting for the {'shared' if shared else 'exclusive'} "
                        f"GPU lock {self.path} ({what or 'unnamed'}); another process holds the GPU.")
                if now - last_log > 30:
                    logger.info("Waiting for %s GPU lock (%s)...", "shared" if shared else "exclusive", what)
                    last_log = now
                time.sleep(poll_s)

    def release(self) -> None:
        if self._fd is None:
            return
        try:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
        finally:
            os.close(self._fd)
            self._fd = None
            self.mode = None


@contextmanager
def gpu_lock(shared: bool, timeout: Optional[float] = None, what: str = "") -> Iterator[GPULock]:
    lock = GPULock().acquire(shared=shared, timeout=timeout, what=what)
    try:
        yield lock
    finally:
        lock.release()


def training_uses_gpu(environment_id: Optional[str] = None) -> bool:
    """Whether forge training resolves to CUDA: always for GPU catalog envs (Brax-*/Playground-*, trained by
    the JAX worker whatever FORGE_DEVICE says), otherwise FORGE_DEVICE / FORGE_TRAINER_BACKEND."""
    try:
        from training.trainer_backends import is_gpu_env
        if is_gpu_env(environment_id):
            return True
        from training.compute import resolve_device
        from training.trainer_backends import ALIASES
        if ALIASES.get(os.getenv("FORGE_TRAINER_BACKEND", "").strip().lower(),
                       os.getenv("FORGE_TRAINER_BACKEND", "").strip().lower()) == "mjx":
            return True     # the JAX worker uses the GPU regardless of FORGE_DEVICE
        return resolve_device().startswith("cuda")
    except Exception:
        return False
