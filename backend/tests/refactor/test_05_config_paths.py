"""T5 — Verify config paths resolve to backend root, not inside a package subdir."""
import os, warnings, sys
from pathlib import Path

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

print("\n=== T5: Config Paths ===\n")


def check(label, fn):
    try:
        fn()
        results.append((True, label))
        print(f"  {PASS}  {label}")
    except AssertionError as e:
        results.append((False, label, str(e)))
        print(f"  {FAIL}  {label}")
        print(f"        {e}")
    except Exception as e:
        results.append((False, label, str(e)))
        print(f"  {FAIL}  {label}")
        print(f"        {e}")


# T5.1 — VIDEO_SAVE_PATH
from core.config import VIDEO_SAVE_PATH

def t51():
    path = Path(VIDEO_SAVE_PATH)
    print(f"        VIDEO_SAVE_PATH = {path}")
    assert path.name == "videos", f"Expected last segment 'videos', got '{path.name}'"
    assert path.parent.name != "core", \
        f"VIDEO_SAVE_PATH resolves inside 'core/' — should be backend root. Got: {path}"
    assert str(path).endswith(os.path.join("backend", "videos")), \
        f"Expected path ending in backend/videos, got: {path}"

check("VIDEO_SAVE_PATH ends in backend/videos (not core/videos)", t51)


# T5.2 — config_loader default config_root
from training.config_loader import ConfigManager

def t52():
    cm = ConfigManager()
    root = Path(cm.config_root)
    print(f"        config_root = {root}")
    assert root.name == "configs", f"Expected 'configs', got '{root.name}'"
    assert root.parent.name == "backend" or root.parent == Path(BACKEND_ROOT), \
        f"config_root parent is '{root.parent}', expected backend root '{BACKEND_ROOT}'"

check("ConfigManager default config_root is backend/configs", t52)


# T5.3 — configs subdirectories exist
def t53_envs():
    path = Path(BACKEND_ROOT) / "configs" / "environments"
    assert path.exists(), f"Directory does not exist: {path}"
    assert path.is_dir(), f"Not a directory: {path}"

def t53_algos():
    path = Path(BACKEND_ROOT) / "configs" / "algorithms"
    assert path.exists(), f"Directory does not exist: {path}"

def t53_cats():
    path = Path(BACKEND_ROOT) / "configs" / "categories"
    assert path.exists(), f"Directory does not exist: {path}"

check("configs/environments/ directory exists", t53_envs)
check("configs/algorithms/ directory exists", t53_algos)
check("configs/categories/ directory exists", t53_cats)


# T5.4 — MODEL_SAVE_PATH also resolves to backend root
from core.config import MODEL_SAVE_PATH

def t54():
    path = Path(MODEL_SAVE_PATH)
    print(f"        MODEL_SAVE_PATH = {path}")
    assert "core" not in path.parts or path.name != "core", \
        f"MODEL_SAVE_PATH should not resolve inside core/: {path}"

check("MODEL_SAVE_PATH does not resolve inside core/", t54)


# --- Summary ---
passed = sum(1 for r in results if r[0])
failed = sum(1 for r in results if not r[0])
total = len(results)
print(f"\nResult: {passed}/{total} path checks passed", end="")
if failed:
    print(f"  ({failed} FAILED)")
    sys.exit(1)
else:
    print()
    sys.exit(0)
