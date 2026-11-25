"""Read-only GPU telemetry: utilisation, VRAM, and who currently holds the GPU lock.

Uses NVML (pynvml) when importable, else an ``nvidia-smi --query-gpu`` subprocess. Never raises:
without a GPU the snapshot is ``{"available": False, "reason": ...}``.

The owner comes from the cross-process GPU lock (forge/gpu_lock.py). Lock state is read from
/proc/locks (non-intrusive: the lock is never acquired), so a SHARED holder means CUDA/MJX
training and an EXCLUSIVE holder means the local judge model server.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from typing import Any, Dict, Optional


def _query_nvml() -> Optional[Dict[str, Any]]:
    try:
        import pynvml  # type: ignore
    except Exception:
        return None
    try:
        pynvml.nvmlInit()
        try:
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            name = pynvml.nvmlDeviceGetName(h)
            if isinstance(name, bytes):
                name = name.decode()
            return {"name": name, "utilization_pct": float(util.gpu),
                    "memory_used_mb": mem.used / 2**20, "memory_total_mb": mem.total / 2**20}
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return None


def _query_smi() -> Optional[Dict[str, Any]]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True).stdout
        line = out.strip().splitlines()[0]
        name, util, used, total = [p.strip() for p in line.split(",")]
        return {"name": name, "utilization_pct": float(util),
                "memory_used_mb": float(used), "memory_total_mb": float(total)}
    except Exception:
        return None


_JUDGE_MARKERS = ("llama-server", "llama.cpp", "vllm", "ollama")


def _cmdline(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode(errors="ignore")
    except OSError:
        return ""


def _is_judge_holder(pid: int, proc_root: str = "/proc") -> bool:
    """The local model server holds the exclusive lock from the backend process, which owns a
    llama-server/vllm/ollama child. MJX training also takes it exclusively, so tell them apart
    by the holder (or one of its direct children) being a model server."""
    if any(m in _cmdline(pid) for m in _JUDGE_MARKERS):
        return True
    try:
        for name in os.listdir(proc_root):
            if not name.isdigit():
                continue
            try:
                with open(f"{proc_root}/{name}/stat") as f:
                    stat = f.read()
                ppid = int(stat.rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                continue
            if ppid == pid and any(m in _cmdline(int(name)) for m in _JUDGE_MARKERS):
                return True
    except OSError:
        pass
    return False


def lock_owner(path: Optional[str] = None, proc_locks: str = "/proc/locks") -> Dict[str, Any]:
    """Return {"owner": "training"|"judge"|"idle"|"unknown", "holders": n}."""
    try:
        from forge.gpu_lock import lock_path
        path = path or lock_path()
        if not os.path.exists(path):
            return {"owner": "idle", "holders": 0}
        inode = os.stat(path).st_ino
        shared = 0
        excl_pids = []
        with open(proc_locks) as f:
            for line in f:
                p = line.split()
                # "1: FLOCK ADVISORY READ 1234 08:01:131072 0 EOF"
                if len(p) < 6 or p[1] != "FLOCK":
                    continue
                try:
                    if int(p[5].split(":")[-1]) != inode:
                        continue
                except ValueError:
                    continue
                if p[3] == "WRITE":
                    excl_pids.append(int(p[4]))
                elif p[3] == "READ":
                    shared += 1
        if excl_pids:
            judge = any(_is_judge_holder(pid) for pid in excl_pids)
            return {"owner": "judge" if judge else "training", "holders": len(excl_pids)}
        if shared:
            return {"owner": "training", "holders": shared}
        return {"owner": "idle", "holders": 0}
    except Exception:
        return {"owner": "unknown", "holders": 0}


def snapshot() -> Dict[str, Any]:
    data = _query_nvml() or _query_smi()
    if not data:
        return {"available": False, "reason": "no NVIDIA GPU / NVML / nvidia-smi", "timestamp": time.time()}
    total = data["memory_total_mb"] or 0.0
    return {
        "available": True,
        **{k: (round(v, 1) if isinstance(v, float) else v) for k, v in data.items()},
        "memory_pct": round(100.0 * data["memory_used_mb"] / total, 1) if total else None,
        **lock_owner(),
        "timestamp": time.time(),
    }
