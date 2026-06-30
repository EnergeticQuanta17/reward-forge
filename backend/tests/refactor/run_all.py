"""Run all refactor verification tests and print a final summary."""
import os, sys, subprocess
from pathlib import Path

BACKEND_ROOT = Path(__file__).parent.parent.parent
os.chdir(BACKEND_ROOT)

TESTS = [
    ("T1", "test_01_imports.py",       "Package Imports"),
    ("T2", "test_02_app_factory.py",   "App Factory"),
    ("T3", "test_03_routes.py",        "Route Registration"),
    ("T4", "test_04_ws_handlers.py",   "WebSocket Handler Map"),
    ("T5", "test_05_config_paths.py",  "Config Paths"),
    ("T6", "test_06_state_init.py",    "State Initialization"),
    ("T7", "test_07_file_structure.py","File Structure"),
    ("T8", "test_08_lazy_imports.py",  "Lazy/Inline Imports"),
]

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"

summary = []
script_dir = Path(__file__).parent

print("\n" + "=" * 60)
print("  Backend Refactor — Full Test Run")
print("=" * 60)

for tag, filename, description in TESTS:
    script = script_dir / filename
    result = subprocess.run(
        [sys.executable, str(script)],
        capture_output=False,   # let output stream to terminal
    )
    ok = result.returncode == 0
    summary.append((tag, description, ok))

print("\n" + "=" * 60)
print("  Summary")
print("=" * 60)
for tag, description, ok in summary:
    status = PASS if ok else FAIL
    print(f"  {status}  {tag}: {description}")

passed = sum(1 for _, _, ok in summary if ok)
total = len(summary)
print(f"\n  {passed}/{total} test suites passed")

if passed < total:
    sys.exit(1)
else:
    print("  All checks passed!\n")
    sys.exit(0)
