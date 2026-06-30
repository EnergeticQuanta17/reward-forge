"""T3 — Verify all expected REST routes and /ws WebSocket route are registered."""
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
results = []

print("\n=== T3: Route Registration ===\n")

from app.application import create_app
app = create_app()

# Collect all registered route paths
registered_paths = set()
for route in app.routes:
    if hasattr(route, 'path'):
        registered_paths.add(route.path)

print(f"  Registered routes ({len(registered_paths)}):")
for p in sorted(registered_paths):
    print(f"    {p}")
print()

EXPECTED_ROUTES = [
    # health
    "/",
    "/health",
    "/api/health",
    # environments
    "/environments",
    # algorithms
    "/algorithms",
    # models
    "/models",
    # sessions
    "/sessions",
    "/sessions/{session_id}/status",
    # XRL
    "/xrl/episodes",
    "/xrl/episodes/{episode_id}",
    "/xrl/episodes/{episode_id}/steps/{step}",
    # jobs
    "/api/jobs",
    "/api/jobs/{job_id}",
    "/api/jobs/{job_id}/history",
    "/api/jobs/reorder",
    "/api/jobs/clear-completed",
    # queue
    "/api/queue/stats",
    "/api/queue/max-concurrent",
    # websocket
    "/ws",
]


def check(path):
    if path in registered_paths:
        results.append((True, path))
        print(f"  {PASS}  {path}")
    else:
        results.append((False, path))
        print(f"  {FAIL}  {path}  ← NOT FOUND")


for path in EXPECTED_ROUTES:
    check(path)

# --- Summary ---
passed = sum(1 for r in results if r[0])
failed = sum(1 for r in results if not r[0])
total = len(results)
print(f"\nResult: {passed}/{total} routes present", end="")
if failed:
    print(f"  ({failed} MISSING)")
    sys.exit(1)
else:
    print()
    sys.exit(0)
