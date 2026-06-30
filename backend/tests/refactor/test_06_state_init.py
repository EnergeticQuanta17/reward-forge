"""T6 — Verify app.state is fully populated after create_app()."""
import os, warnings, sys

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
WARN = "\033[33mWARN\033[0m"
results = []

print("\n=== T6: State Initialization ===\n")

from app.application import create_app
from app import state

app = create_app()


def check(label, fn, warn_only=False):
    try:
        fn()
        results.append((True, label))
        print(f"  {PASS}  {label}")
    except Exception as e:
        if warn_only:
            results.append((None, label, str(e)))
            print(f"  {WARN}  {label}  ({e})")
        else:
            results.append((False, label, str(e)))
            print(f"  {FAIL}  {label}")
            print(f"        {e}")


from app.websocket.connection_manager import ConnectionManager
from training.rl_manager import RLManager
from explainability.handler import ExplainableAIHandler
from jobs.queue_manager import JobQueueManager
from redis import Redis

check("state.manager is ConnectionManager",
      lambda: None if isinstance(state.manager, ConnectionManager)
      else (_ for _ in ()).throw(AssertionError(f"type={type(state.manager)}")))

check("state.rl_manager is RLManager",
      lambda: None if isinstance(state.rl_manager, RLManager)
      else (_ for _ in ()).throw(AssertionError(f"type={type(state.rl_manager)}")))

check("state.explainable_ai_handler is ExplainableAIHandler",
      lambda: None if isinstance(state.explainable_ai_handler, ExplainableAIHandler)
      else (_ for _ in ()).throw(AssertionError(f"type={type(state.explainable_ai_handler)}")))

check("state.redis_conn is Redis",
      lambda: None if isinstance(state.redis_conn, Redis)
      else (_ for _ in ()).throw(AssertionError(f"type={type(state.redis_conn)}")))

check("state.job_queue_manager is JobQueueManager (requires Redis)",
      lambda: None if isinstance(state.job_queue_manager, JobQueueManager)
      else (_ for _ in ()).throw(AssertionError(f"type={type(state.job_queue_manager)}")),
      warn_only=True)

# Verify ConnectionManager has expected API
check("ConnectionManager has active_connections dict",
      lambda: None if isinstance(state.manager.active_connections, dict)
      else (_ for _ in ()).throw(AssertionError()))

check("ConnectionManager has session_connections dict",
      lambda: None if isinstance(state.manager.session_connections, dict)
      else (_ for _ in ()).throw(AssertionError()))

# Verify ExplainableAIHandler was given rl_manager
check("explainable_ai_handler.rl_manager is state.rl_manager",
      lambda: None if state.explainable_ai_handler.rl_manager is state.rl_manager
      else (_ for _ in ()).throw(AssertionError("rl_manager reference mismatch")))

# --- Summary ---
passed = sum(1 for r in results if r[0] is True)
warned = sum(1 for r in results if r[0] is None)
failed = sum(1 for r in results if r[0] is False)
total = len(results)
print(f"\nResult: {passed}/{total} passed, {warned} warnings, {failed} failed", end="")
if failed:
    print()
    sys.exit(1)
else:
    print()
    sys.exit(0)
