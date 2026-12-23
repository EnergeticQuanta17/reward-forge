"""Global test isolation.

Runs before any test module is imported, so ``core.config`` picks these up:
- every SQLite store points at a throwaway directory (tests must never write to the
  real forge/policy/lineage/session DBs that the dev server and UI read), and
- Redis defaults to DB 15 so integration tests never feed jobs to the dev RQ workers, and
- generated reward policies go to the throwaway directory instead of backend/reward_policies, and
- recorded videos and run artifacts go there too instead of backend/videos and backend/runs, and
- MuJoCo renders off-screen through EGL when there is no display (CI, SSH).
"""
import atexit
import os
import shutil
import sys
import tempfile

_TEST_DB_DIR = tempfile.mkdtemp(prefix="rl-studio-tests-")
atexit.register(shutil.rmtree, _TEST_DB_DIR, ignore_errors=True)

for _var, _name in (
    ("FORGE_DB_PATH", "forge.db"),
    ("POLICY_DB_PATH", "policies.db"),
    ("LINEAGE_DB_PATH", "lineage.db"),
    ("SESSION_DB_PATH", "sessions.db"),
):
    os.environ[_var] = os.path.join(_TEST_DB_DIR, _name)

os.environ.setdefault("REDIS_DB", os.environ.get("TEST_REDIS_DB", "15"))
os.environ["REWARD_POLICY_DIR"] = os.path.join(_TEST_DB_DIR, "reward_policies")
for _var, _name in (("VIDEO_SAVE_PATH", "videos"), ("RUN_SAVE_PATH", "runs")):
    os.environ[_var] = os.path.join(_TEST_DB_DIR, _name)
    os.makedirs(os.environ[_var], exist_ok=True)
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")
# Private GPU lock so tests never queue behind (or block) real training/VLM jobs on this machine.
# With RLSTUDIO_GPU_TESTS=1 (gflow runs) the real machine-wide lock is used.
if os.environ.get("RLSTUDIO_GPU_TESTS") != "1":
    os.environ["FORGE_GPU_LOCK_PATH"] = os.path.join(_TEST_DB_DIR, "gpu.lock")


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: needs the real GPU (set RLSTUDIO_GPU_TESTS=1; run through gflow)")


def pytest_collection_modifyitems(config, items):
    import pytest
    if os.environ.get("RLSTUDIO_GPU_TESTS") != "1":
        skip = pytest.mark.skip(reason="gpu test: set RLSTUDIO_GPU_TESTS=1 and run through gflow")
        for item in items:
            if "gpu" in item.keywords:
                item.add_marker(skip)


def pytest_runtest_setup(item):
    # The LLM rate limiter counts per process, so without this a full run trips the limit half way through.
    security = sys.modules.get("app.security")
    if security is not None:
        security.rate_limiter.reset()
