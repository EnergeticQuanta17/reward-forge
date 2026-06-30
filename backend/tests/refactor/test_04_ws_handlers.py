"""T4 — Verify every expected WebSocket message type is mapped to a callable."""
import os, warnings, sys, inspect

os.environ['SDL_VIDEODRIVER'] = 'dummy'
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
if 'DISPLAY' in os.environ:
    del os.environ['DISPLAY']
warnings.filterwarnings('ignore')

BACKEND_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BACKEND_ROOT not in sys.path:
    sys.path.insert(0, BACKEND_ROOT)

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
results = []

print("\n=== T4: WebSocket Handler Map ===\n")

from app.websocket.endpoint import message_handlers

EXPECTED_HANDLERS = [
    # session / training
    "initialize_session",
    "create_session",
    "start_training",
    "stop_training",
    "pause_training",
    "resume_training",
    "get_session_status",
    "list_sessions",
    # config queries
    "get_environments",
    "get_algorithms",
    "get_environment_details",
    "get_algorithm_details",
    "validate_hyperparameters",
    "get_config_statistics",
    # model IO
    "save_model",
    "save_model_package",
    "load_model",
    "load_model_package",
    # system
    "get_system_status",
    "chart_config_request",
    "export_data_request",
    # demo
    "run_demo",
    "pause_demo",
    "resume_demo",
    "stop_demo",
    "change_demo_speed",
    "seek_to_step",
    # XRL
    "get_explainable_episode_data",
    "explain_action",
    "get_step_frame",
    # jobs
    "create_job",
    "start_watching_job",
    "stop_watching_job",
    # rewards
    "save_reward_policy",
    "load_reward_policy",
    "list_reward_policies",
    "delete_reward_policy",
    "get_reward_templates",
    "load_reward_template",
]


def check(msg_type):
    if msg_type not in message_handlers:
        results.append((False, msg_type, "key missing"))
        print(f"  {FAIL}  {msg_type}  ← KEY MISSING")
        return
    handler = message_handlers[msg_type]
    if not callable(handler):
        results.append((False, msg_type, f"not callable: {type(handler)}"))
        print(f"  {FAIL}  {msg_type}  ← NOT CALLABLE ({type(handler)})")
        return
    if not inspect.iscoroutinefunction(handler):
        results.append((False, msg_type, "not async"))
        print(f"  {FAIL}  {msg_type}  ← NOT ASYNC")
        return
    results.append((True, msg_type))
    print(f"  {PASS}  {msg_type}")


for msg_type in EXPECTED_HANDLERS:
    check(msg_type)

# Check for unexpected extra keys (informational)
extra = set(message_handlers.keys()) - set(EXPECTED_HANDLERS)
if extra:
    print(f"\n  INFO: Extra keys in message_handlers (not in expected list): {sorted(extra)}")

# --- Summary ---
passed = sum(1 for r in results if r[0])
failed = sum(1 for r in results if not r[0])
total = len(results)
print(f"\nResult: {passed}/{total} handlers present and async", end="")
if failed:
    print(f"  ({failed} FAILED)")
    sys.exit(1)
else:
    print()
    sys.exit(0)
