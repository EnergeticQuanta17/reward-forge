"""T2 — Verify create_app() builds the FastAPI app correctly and initializes state."""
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


print("\n=== T2: App Factory ===\n")

from app.application import create_app
from fastapi import FastAPI
from app import state

app = None

check("create_app() returns FastAPI instance", lambda: (
    globals().__setitem__('app', create_app()) or
    (_ for _ in ()).throw(AssertionError("create_app() returned None")) if create_app() is None else None
))

# Re-create to populate state
app = create_app()

check("Returns FastAPI type", lambda: (
    None if isinstance(app, FastAPI) else (_ for _ in ()).throw(AssertionError(f"Got {type(app)}"))
))

check("state.manager is not None", lambda: (
    None if state.manager is not None else (_ for _ in ()).throw(AssertionError("state.manager is None"))
))

check("state.rl_manager is not None", lambda: (
    None if state.rl_manager is not None else (_ for _ in ()).throw(AssertionError("state.rl_manager is None"))
))

check("state.explainable_ai_handler is not None", lambda: (
    None if state.explainable_ai_handler is not None else (_ for _ in ()).throw(AssertionError("state.explainable_ai_handler is None"))
))

check("state.redis_conn is not None", lambda: (
    None if state.redis_conn is not None else (_ for _ in ()).throw(AssertionError("state.redis_conn is None"))
))

check("state.job_queue_manager is not None (requires Redis)", lambda: (
    None if state.job_queue_manager is not None else (_ for _ in ()).throw(AssertionError("state.job_queue_manager is None"))
), warn_only=True)

# Verify types
from app.websocket.connection_manager import ConnectionManager
from training.rl_manager import RLManager
from explainability.handler import ExplainableAIHandler
from jobs.queue_manager import JobQueueManager

check("state.manager is ConnectionManager", lambda: (
    None if isinstance(state.manager, ConnectionManager) else (_ for _ in ()).throw(AssertionError(f"Got {type(state.manager)}"))
))

check("state.rl_manager is RLManager", lambda: (
    None if isinstance(state.rl_manager, RLManager) else (_ for _ in ()).throw(AssertionError(f"Got {type(state.rl_manager)}"))
))

check("state.explainable_ai_handler is ExplainableAIHandler", lambda: (
    None if isinstance(state.explainable_ai_handler, ExplainableAIHandler)
    else (_ for _ in ()).throw(AssertionError(f"Got {type(state.explainable_ai_handler)}"))
))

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
