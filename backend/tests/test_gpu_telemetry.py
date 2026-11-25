import os
import subprocess
from unittest import mock

from utils import gpu_telemetry as gt


def test_unavailable_without_gpu():
    with mock.patch.object(gt, "_query_nvml", return_value=None), mock.patch.object(gt, "_query_smi", return_value=None):
        s = gt.snapshot()
    assert s["available"] is False and "reason" in s


def test_smi_parse():
    out = subprocess.CompletedProcess([], 0, stdout="RTX 5070 Ti, 37, 4096, 16303\n")
    with mock.patch.object(gt.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
            mock.patch.object(gt.subprocess, "run", return_value=out):
        d = gt._query_smi()
    assert d == {"name": "RTX 5070 Ti", "utilization_pct": 37.0, "memory_used_mb": 4096.0, "memory_total_mb": 16303.0}


def test_smi_failure_returns_none():
    with mock.patch.object(gt.shutil, "which", return_value="/x"), \
            mock.patch.object(gt.subprocess, "run", side_effect=subprocess.TimeoutExpired("x", 5)):
        assert gt._query_smi() is None


def test_snapshot_fields():
    data = {"name": "G", "utilization_pct": 50.0, "memory_used_mb": 4000.0, "memory_total_mb": 16000.0}
    with mock.patch.object(gt, "_query_nvml", return_value=data), \
            mock.patch.object(gt, "lock_owner", return_value={"owner": "training", "holders": 1}):
        s = gt.snapshot()
    assert s["available"] and s["memory_pct"] == 25.0 and s["owner"] == "training"


def _locks(tmp_path, mode, path):
    ino = os.stat(path).st_ino
    f = tmp_path / "locks"
    f.write_text(f"1: FLOCK  ADVISORY  {mode} 123 08:01:{ino} 0 EOF\n2: FLOCK ADVISORY READ 5 08:01:999999 0 EOF\n")
    return str(f)


def test_lock_owner(tmp_path):
    lock = tmp_path / "gpu.lock"
    assert gt.lock_owner(str(lock))["owner"] == "idle"
    lock.write_text("")
    assert gt.lock_owner(str(lock), _locks(tmp_path, "READ", lock))["owner"] == "training"
    # exclusive holder: MJX training unless it is (or parents) a model server
    with mock.patch.object(gt, "_is_judge_holder", return_value=False):
        assert gt.lock_owner(str(lock), _locks(tmp_path, "WRITE", lock))["owner"] == "training"
    with mock.patch.object(gt, "_is_judge_holder", return_value=True):
        assert gt.lock_owner(str(lock), _locks(tmp_path, "WRITE", lock))["owner"] == "judge"
    (tmp_path / "empty").write_text("")
    assert gt.lock_owner(str(lock), str(tmp_path / "empty"))["owner"] == "idle"


def test_endpoint():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.api import health
    app = FastAPI(); app.include_router(health.router)
    with mock.patch.object(gt, "_query_nvml", return_value=None), mock.patch.object(gt, "_query_smi", return_value=None):
        r = TestClient(app).get("/api/gpu/telemetry")
    assert r.status_code == 200 and r.json()["available"] is False


def test_is_judge_holder(tmp_path):
    for pid, ppid, cmd in [(10, 1, "python main.py"), (11, 10, "llama-server -m x"), (20, 1, "python sweep"), (21, 20, "python gpu_worker")]:
        d = tmp_path / str(pid); d.mkdir()
        (d / "stat").write_text(f"{pid} (x y) S {ppid} 0 0")
        (d / "cmdline").write_bytes(cmd.replace(" ", "\0").encode())
    with mock.patch.object(gt, "_cmdline", side_effect=lambda pid: {10: "python main.py", 11: "llama-server -m x", 20: "python sweep", 21: "gpu_worker"}.get(pid, "")):
        assert gt._is_judge_holder(10, str(tmp_path)) is True
        assert gt._is_judge_holder(20, str(tmp_path)) is False
