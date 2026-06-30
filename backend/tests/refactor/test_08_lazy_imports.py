"""T8 — Verify lazy/inline imports inside function bodies use new paths."""
import os, warnings, sys, ast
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

print("\n=== T8: Lazy / Inline Imports ===\n")


def check(label, fn):
    try:
        fn()
        results.append((True, label))
        print(f"  {PASS}  {label}")
    except Exception as e:
        results.append((False, label, str(e)))
        print(f"  {FAIL}  {label}")
        print(f"        {e}")


# T8.1 — utils/serialization.py lazy import of algorithm_configs executes correctly
def t81():
    from utils.serialization import validate_hyperparameters
    result = validate_hyperparameters("DQN", {"learning_rate": 0.001})
    # Should not raise; returns dict of validated/normalized hyperparams
    assert isinstance(result, dict), f"Expected dict, got {type(result)}"

check("validate_hyperparameters() triggers lazy import of training.algorithm_configs", t81)


# T8.2 — No references to OLD module paths in lazy/inline imports in moved files
OLD_MODULE_NAMES = [
    "config",          # → core.config
    "config_loader",   # → training.config_loader
    "algorithm_configs",  # → training.algorithm_configs
    "training_data_structures",  # → training.data_structures
    "rl_manager",      # → training.rl_manager
    "algorithm_manager",  # → training.algorithm_manager
    "environment_manager",  # → training.environment_manager
    "multi_agent_algorithm_manager",  # → multiagent.algorithm_manager
    "multi_agent_data_structures",  # → multiagent.data_structures
    "rl_manager_multiagent_ext",  # → multiagent.rl_manager_ext
    "unified_environment_wrapper",  # → multiagent.environment_wrapper
    "pettingzoo_adapter",  # → multiagent.pettingzoo_adapter
    "reward_policy_manager",  # → rewards.policy_manager
    "reward_templates",  # → rewards.templates
    "custom_reward_wrapper",  # → rewards.env_wrapper
    "explainable_ai_handler",  # → explainability.handler
    "job_models",      # → jobs.models
    "job_queue_manager",  # → jobs.queue_manager
    "job_queue_integration",  # → jobs.integration
    "job_worker",      # → jobs.worker
    "frame_cache",     # → rendering.frame_cache
    "mujoco_subprocess_renderer",  # → rendering.mujoco_renderer
]

# Files to scan for stale inline imports
FILES_TO_SCAN = [
    "training/rl_manager.py",
    "training/algorithm_manager.py",
    "training/environment_manager.py",
    "multiagent/rl_manager_ext.py",
    "multiagent/algorithm_manager.py",
    "multiagent/pettingzoo_adapter.py",
    "utils/serialization.py",
    "jobs/worker.py",
    "app/websocket/handlers/demo.py",
]


def collect_inline_imports(filepath):
    """Walk AST and collect imports found inside function/method bodies."""
    source = Path(BACKEND_ROOT, filepath).read_text()
    tree = ast.parse(source)
    inline = []

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in ast.walk(node):
                if isinstance(child, (ast.Import, ast.ImportFrom)):
                    inline.append(child)
    return inline


def t82_file(rel_path):
    full = Path(BACKEND_ROOT) / rel_path
    if not full.exists():
        raise FileNotFoundError(f"{rel_path} does not exist")

    inline_imports = collect_inline_imports(rel_path)
    stale = []

    for imp in inline_imports:
        if isinstance(imp, ast.ImportFrom):
            module = imp.module or ""
        else:
            module = " ".join(alias.name for alias in imp.names)

        for old_name in OLD_MODULE_NAMES:
            # Match if the import is exactly the old module name (top-level, no package prefix)
            if module == old_name or module.startswith(old_name + "."):
                stale.append((old_name, module))

    if stale:
        raise AssertionError(
            f"Stale inline import(s) found in {rel_path}: " +
            ", ".join(f"'{m}'" for _, m in stale)
        )


for f in FILES_TO_SCAN:
    check(f"No stale inline imports in {f}", lambda fp=f: t82_file(fp))


# T8.3 — rendering.mujoco_renderer importable (lazy-loaded by algorithm_manager)
def t83():
    from rendering.mujoco_renderer import MuJoCoSubprocessRenderer
    assert MuJoCoSubprocessRenderer is not None

check("rendering.mujoco_renderer.MuJoCoSubprocessRenderer importable", t83)


# T8.4 — multiagent.rl_manager_ext importable (has inline imports inside functions)
def t84():
    import multiagent.rl_manager_ext
    assert multiagent.rl_manager_ext is not None

check("multiagent.rl_manager_ext module importable", t84)


# --- Summary ---
passed = sum(1 for r in results if r[0])
failed = sum(1 for r in results if not r[0])
total = len(results)
print(f"\nResult: {passed}/{total} lazy import checks passed", end="")
if failed:
    print(f"  ({failed} FAILED)")
    sys.exit(1)
else:
    print()
    sys.exit(0)
