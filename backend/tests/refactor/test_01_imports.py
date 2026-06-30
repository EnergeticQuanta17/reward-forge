"""T1 — Verify every new package path imports without error."""
import os, warnings, sys

os.environ['SDL_VIDEODRIVER'] = 'dummy'
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
if 'DISPLAY' in os.environ:
    del os.environ['DISPLAY']
warnings.filterwarnings('ignore')

# Make sure we run from backend root
BACKEND_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BACKEND_ROOT not in sys.path:
    sys.path.insert(0, BACKEND_ROOT)

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
results = []


def check(label: str, import_fn):
    try:
        import_fn()
        results.append((True, label))
        print(f"  {PASS}  {label}")
    except Exception as e:
        results.append((False, label, str(e)))
        print(f"  {FAIL}  {label}")
        print(f"        {e}")


print("\n=== T1: Package Imports ===\n")

# core
check("core.config", lambda: __import__('core.config', fromlist=['ALLOWED_ORIGINS']))

# training
check("training.config_loader", lambda: __import__('training.config_loader', fromlist=['get_config_manager']))
check("training.algorithm_configs", lambda: __import__('training.algorithm_configs', fromlist=['ALGORITHM_CONFIGS']))
check("training.data_structures", lambda: __import__('training.data_structures', fromlist=['ComprehensiveTrainingMetrics']))
check("training.rl_manager", lambda: __import__('training.rl_manager', fromlist=['RLManager']))
check("training.algorithm_manager", lambda: __import__('training.algorithm_manager', fromlist=['AlgorithmManager']))
check("training.environment_manager", lambda: __import__('training.environment_manager', fromlist=['EnvironmentManager']))

# multiagent
check("multiagent.data_structures", lambda: __import__('multiagent.data_structures', fromlist=['AgentStatus']))
check("multiagent.environment_wrapper", lambda: __import__('multiagent.environment_wrapper', fromlist=['UnifiedEnvironmentWrapper']))
check("multiagent.algorithm_manager", lambda: __import__('multiagent.algorithm_manager', fromlist=['IndependentPPOTrainer']))
check("multiagent.rl_manager_ext", lambda: __import__('multiagent.rl_manager_ext'))
check("multiagent.pettingzoo_adapter", lambda: __import__('multiagent.pettingzoo_adapter', fromlist=['PettingZooParallelWrapper']))

# rewards
check("rewards.policy_manager", lambda: __import__('rewards.policy_manager', fromlist=['get_reward_policy_manager', 'RewardPolicy']))
check("rewards.templates", lambda: __import__('rewards.templates', fromlist=['get_available_templates', 'create_template']))
check("rewards.env_wrapper", lambda: __import__('rewards.env_wrapper', fromlist=['CustomRewardWrapper']))

# explainability
check("explainability.handler", lambda: __import__('explainability.handler', fromlist=['ExplainableAIHandler']))

# jobs
check("jobs.models", lambda: __import__('jobs.models', fromlist=['Job', 'JobStatus', 'CreateJobRequest']))
check("jobs.queue_manager", lambda: __import__('jobs.queue_manager', fromlist=['JobQueueManager']))
check("jobs.integration", lambda: __import__('jobs.integration'))
check("jobs.worker", lambda: __import__('jobs.worker', fromlist=['JobExecutor']))

# rendering
check("rendering.frame_cache", lambda: __import__('rendering.frame_cache', fromlist=['get_frame_cache']))
check("rendering.mujoco_renderer", lambda: __import__('rendering.mujoco_renderer', fromlist=['MuJoCoSubprocessRenderer']))

# schemas
check("schemas.xrl", lambda: __import__('schemas.xrl', fromlist=['EpisodeData', 'EpisodeSummary', 'TimelineStep']))

# app layer
check("app.state", lambda: __import__('app.state'))
check("app.application", lambda: __import__('app.application', fromlist=['create_app']))
check("app.websocket.connection_manager", lambda: __import__('app.websocket.connection_manager', fromlist=['ConnectionManager']))
check("app.websocket.endpoint", lambda: __import__('app.websocket.endpoint', fromlist=['websocket_endpoint', 'message_handlers']))
check("app.websocket.handlers.training", lambda: __import__('app.websocket.handlers.training'))
check("app.websocket.handlers.demo", lambda: __import__('app.websocket.handlers.demo'))
check("app.websocket.handlers.model_io", lambda: __import__('app.websocket.handlers.model_io'))
check("app.websocket.handlers.config_queries", lambda: __import__('app.websocket.handlers.config_queries'))
check("app.websocket.handlers.xrl", lambda: __import__('app.websocket.handlers.xrl'))
check("app.websocket.handlers.jobs", lambda: __import__('app.websocket.handlers.jobs'))
check("app.websocket.handlers.reward", lambda: __import__('app.websocket.handlers.reward'))
check("app.websocket.handlers.system", lambda: __import__('app.websocket.handlers.system'))
check("app.api.health", lambda: __import__('app.api.health', fromlist=['router']))
check("app.api.sessions", lambda: __import__('app.api.sessions', fromlist=['router']))
check("app.api.environments", lambda: __import__('app.api.environments', fromlist=['router']))
check("app.api.algorithms", lambda: __import__('app.api.algorithms', fromlist=['router']))
check("app.api.models", lambda: __import__('app.api.models', fromlist=['router']))
check("app.api.xrl", lambda: __import__('app.api.xrl', fromlist=['router']))
check("app.api.jobs", lambda: __import__('app.api.jobs', fromlist=['router']))

# --- Summary ---
passed = sum(1 for r in results if r[0])
failed = sum(1 for r in results if not r[0])
total = len(results)
print(f"\nResult: {passed}/{total} passed", end="")
if failed:
    print(f"  ({failed} FAILED)")
    sys.exit(1)
else:
    print()
    sys.exit(0)
