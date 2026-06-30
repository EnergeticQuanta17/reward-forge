"""T7 — Verify new files exist and old root-level originals are deleted."""
import os, sys
from pathlib import Path

BACKEND_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
results = []

print("\n=== T7: File Structure ===\n")


def must_exist(rel_path):
    full = Path(BACKEND_ROOT) / rel_path
    if full.exists():
        results.append((True, f"EXISTS   {rel_path}"))
        print(f"  {PASS}  EXISTS   {rel_path}")
    else:
        results.append((False, f"EXISTS   {rel_path}"))
        print(f"  {FAIL}  MISSING  {rel_path}")


def must_not_exist(rel_path):
    full = Path(BACKEND_ROOT) / rel_path
    if not full.exists():
        results.append((True, f"DELETED  {rel_path}"))
        print(f"  {PASS}  DELETED  {rel_path}")
    else:
        results.append((False, f"DELETED  {rel_path}"))
        print(f"  {FAIL}  STILL EXISTS  {rel_path}")


print("--- New package files (must exist) ---\n")

# core
must_exist("core/__init__.py")
must_exist("core/config.py")

# training
must_exist("training/__init__.py")
must_exist("training/rl_manager.py")
must_exist("training/algorithm_manager.py")
must_exist("training/environment_manager.py")
must_exist("training/config_loader.py")
must_exist("training/algorithm_configs.py")
must_exist("training/data_structures.py")

# multiagent
must_exist("multiagent/__init__.py")
must_exist("multiagent/algorithm_manager.py")
must_exist("multiagent/data_structures.py")
must_exist("multiagent/rl_manager_ext.py")
must_exist("multiagent/environment_wrapper.py")
must_exist("multiagent/pettingzoo_adapter.py")

# rewards
must_exist("rewards/__init__.py")
must_exist("rewards/policy_manager.py")
must_exist("rewards/templates.py")
must_exist("rewards/env_wrapper.py")

# explainability
must_exist("explainability/__init__.py")
must_exist("explainability/handler.py")

# jobs
must_exist("jobs/__init__.py")
must_exist("jobs/models.py")
must_exist("jobs/queue_manager.py")
must_exist("jobs/integration.py")
must_exist("jobs/worker.py")

# rendering
must_exist("rendering/__init__.py")
must_exist("rendering/frame_cache.py")
must_exist("rendering/mujoco_renderer.py")

# schemas
must_exist("schemas/__init__.py")
must_exist("schemas/xrl.py")

# app layer
must_exist("app/__init__.py")
must_exist("app/state.py")
must_exist("app/application.py")
must_exist("app/websocket/__init__.py")
must_exist("app/websocket/connection_manager.py")
must_exist("app/websocket/endpoint.py")
must_exist("app/websocket/handlers/__init__.py")
must_exist("app/websocket/handlers/training.py")
must_exist("app/websocket/handlers/demo.py")
must_exist("app/websocket/handlers/model_io.py")
must_exist("app/websocket/handlers/config_queries.py")
must_exist("app/websocket/handlers/xrl.py")
must_exist("app/websocket/handlers/jobs.py")
must_exist("app/websocket/handlers/reward.py")
must_exist("app/websocket/handlers/system.py")
must_exist("app/api/__init__.py")
must_exist("app/api/health.py")
must_exist("app/api/sessions.py")
must_exist("app/api/environments.py")
must_exist("app/api/algorithms.py")
must_exist("app/api/models.py")
must_exist("app/api/xrl.py")
must_exist("app/api/jobs.py")

# scripts
must_exist("scripts/example_client.py")
must_exist("scripts/generate_preview.py")

# tests (moved from root)
must_exist("tests/test_stage1_foundation.py")
must_exist("tests/test_stage2_multiagent.py")
must_exist("tests/test_job_queue.py")
must_exist("tests/test_mujoco_integration.py")
must_exist("tests/test_continue_training.py")
must_exist("tests/test_session_fix_root.py")

print("\n--- Old root-level files (must be deleted) ---\n")

must_not_exist("config.py")
must_not_exist("config_loader.py")
must_not_exist("algorithm_configs.py")
must_not_exist("training_data_structures.py")
must_not_exist("rl_manager.py")
must_not_exist("algorithm_manager.py")
must_not_exist("environment_manager.py")
must_not_exist("multi_agent_algorithm_manager.py")
must_not_exist("multi_agent_data_structures.py")
must_not_exist("rl_manager_multiagent_ext.py")
must_not_exist("pettingzoo_adapter.py")
must_not_exist("unified_environment_wrapper.py")
must_not_exist("reward_policy_manager.py")
must_not_exist("reward_templates.py")
must_not_exist("custom_reward_wrapper.py")
must_not_exist("explainable_ai_handler.py")
must_not_exist("job_models.py")
must_not_exist("job_queue_manager.py")
must_not_exist("job_queue_integration.py")
must_not_exist("job_worker.py")
must_not_exist("frame_cache.py")
must_not_exist("mujoco_subprocess_renderer.py")
must_not_exist("example_client.py")

print("\n--- Deleted debug scripts (must be gone) ---\n")

must_not_exist("quick_test.py")
must_not_exist("simple_test_fix.py")
must_not_exist("safe_test_fix.py")
must_not_exist("verify_fix.py")

# --- Summary ---
passed = sum(1 for r in results if r[0])
failed = sum(1 for r in results if not r[0])
total = len(results)
print(f"\nResult: {passed}/{total} file structure checks passed", end="")
if failed:
    print(f"  ({failed} FAILED)")
    sys.exit(1)
else:
    print()
    sys.exit(0)
