import ast
import importlib.util
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
from gymnasium.envs.registration import register, registry
import numpy as np

logger = logging.getLogger(__name__)

CUSTOM_ENV_DIR = Path(__file__).resolve().parent.parent / "custom_environments"
REGISTRY_METADATA_FILE = CUSTOM_ENV_DIR / "plugins_metadata.json"

# Template 1: Custom GridWorld
TEMPLATE_GRIDWORLD = '''import gymnasium as gym
from gymnasium import spaces
import numpy as np

class CustomGridWorldEnv(gym.Env):
    """
    5x5 GridWorld navigation environment with obstacles and target reward.
    Observation: Box(2,) -> [x, y] coordinates
    Action: Discrete(4) -> 0: Up, 1: Right, 2: Down, 3: Left
    """
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(self, render_mode="rgb_array"):
        super().__init__()
        self.grid_size = 5
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(4)
        # Coordinates [x, y]
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0], dtype=np.float32),
            high=np.array([4.0, 4.0], dtype=np.float32),
            dtype=np.float32
        )
        self.target_pos = np.array([4, 4], dtype=np.int32)
        self.hazards = [np.array([1, 1]), np.array([2, 3]), np.array([3, 2])]
        self.agent_pos = np.array([0, 0], dtype=np.int32)
        self.steps = 0
        self.max_steps = 100

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.agent_pos = np.array([0, 0], dtype=np.int32)
        self.steps = 0
        return self._get_obs(), {"distance": float(np.linalg.norm(self.agent_pos - self.target_pos))}

    def _get_obs(self):
        return self.agent_pos.astype(np.float32)

    def step(self, action):
        self.steps += 1
        delta = {0: np.array([0, 1]), 1: np.array([1, 0]), 2: np.array([0, -1]), 3: np.array([-1, 0])}.get(int(action), np.array([0, 0]))
        self.agent_pos = np.clip(self.agent_pos + delta, 0, self.grid_size - 1)

        terminated = False
        truncated = self.steps >= self.max_steps
        reward = -0.05  # Step penalty to encourage fastest path

        # Check hazard
        for h in self.hazards:
            if np.array_equal(self.agent_pos, h):
                reward -= 3.0

        # Check goal
        if np.array_equal(self.agent_pos, self.target_pos):
            reward += 10.0
            terminated = True

        info = {"is_success": bool(terminated and np.array_equal(self.agent_pos, self.target_pos)), "steps": self.steps}
        return self._get_obs(), float(reward), terminated, truncated, info

    def render(self):
        # Generate 64x64 rgb array
        grid = np.ones((64, 64, 3), dtype=np.uint8) * 30
        cell_size = 64 // self.grid_size
        
        # Draw hazards (red)
        for h in self.hazards:
            hx, hy = h[0] * cell_size, h[1] * cell_size
            grid[hy:hy+cell_size, hx:hx+cell_size] = [220, 50, 50]

        # Draw target (emerald)
        tx, ty = self.target_pos[0] * cell_size, self.target_pos[1] * cell_size
        grid[ty:ty+cell_size, tx:tx+cell_size] = [40, 210, 120]

        # Draw agent (electric blue)
        ax, ay = self.agent_pos[0] * cell_size, self.agent_pos[1] * cell_size
        grid[ay+2:ay+cell_size-2, ax+2:ax+cell_size-2] = [60, 140, 255]

        return grid
'''

# Template 2: Custom Trading Environment
TEMPLATE_TRADING = '''import gymnasium as gym
from gymnasium import spaces
import numpy as np

class CustomTradingEnv(gym.Env):
    """
    Algorithmic Portfolio Trading Environment.
    Observation: Box(5,) -> [Normalized Cash, Asset Holding, Current Price, Price Momentum, Volatility]
    Action: Discrete(3) -> 0: Hold, 1: Buy (Long), 2: Sell (Liquidate)
    """
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(self, render_mode="rgb_array"):
        super().__init__()
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, -10.0, 0.0], dtype=np.float32),
            high=np.array([100000.0, 100.0, 1000.0, 10.0, 100.0], dtype=np.float32),
            dtype=np.float32
        )
        self.initial_balance = 10000.0
        self.max_steps = 200
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.balance = float(self.initial_balance)
        self.holdings = 0.0
        self.price = 100.0
        self.step_idx = 0
        self.price_history = [self.price]
        return self._get_obs(), {"portfolio_value": self.balance}

    def _get_obs(self):
        momentum = float(self.price - self.price_history[-5] if len(self.price_history) >= 5 else 0.0)
        volatility = float(np.std(self.price_history[-10:]) if len(self.price_history) >= 10 else 1.0)
        return np.array([self.balance, self.holdings, self.price, momentum, volatility], dtype=np.float32)

    def step(self, action):
        self.step_idx += 1
        prev_portfolio = self.balance + (self.holdings * self.price)

        # Simulate price jump
        shock = np.random.normal(0.05, 1.2)
        self.price = max(1.0, float(self.price + shock))
        self.price_history.append(self.price)

        # Execute action
        if int(action) == 1 and self.balance >= self.price:  # Buy 1 unit
            self.holdings += 1.0
            self.balance -= self.price
        elif int(action) == 2 and self.holdings >= 1.0:  # Sell 1 unit
            self.holdings -= 1.0
            self.balance += self.price

        current_portfolio = self.balance + (self.holdings * self.price)
        reward = (current_portfolio - prev_portfolio) / 100.0  # Normalized return

        terminated = self.balance <= 100.0 and self.holdings == 0
        truncated = self.step_idx >= self.max_steps
        info = {
            "portfolio_value": current_portfolio,
            "profit": current_portfolio - self.initial_balance,
            "is_success": bool(current_portfolio > self.initial_balance * 1.1)
        }
        return self._get_obs(), float(reward), terminated, truncated, info

    def render(self):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        color = [40, 200, 100] if self.price >= self.price_history[0] else [230, 60, 60]
        y_val = int(np.clip(32 - int((self.price - 100) * 0.5), 4, 60))
        frame[y_val-2:y_val+2, :] = color
        return frame
'''

# Template 3: Windy Pendulum Variant
TEMPLATE_WINDY_PENDULUM = '''import gymnasium as gym
from gymnasium import spaces
import numpy as np

class WindyPendulumEnv(gym.Env):
    """
    Continuous Inverted Pendulum with dynamic stochastic crosswind bursts.
    Observation: Box(3,) -> [cos(theta), sin(theta), angular_velocity]
    Action: Box(1,) -> torque applied [-2.0, 2.0]
    """
    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(self, render_mode="rgb_array"):
        super().__init__()
        self.render_mode = render_mode
        self.max_speed = 8.0
        self.max_torque = 2.0
        self.dt = 0.05
        self.g = 10.0
        self.m = 1.0
        self.l = 1.0

        self.action_space = spaces.Box(
            low=-self.max_torque, high=self.max_torque, shape=(1,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=np.array([-1.0, -1.0, -self.max_speed], dtype=np.float32),
            high=np.array([1.0, 1.0, self.max_speed], dtype=np.float32),
            dtype=np.float32
        )
        self.state = None
        self.steps = 0
        self.max_steps = 200

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        high = np.array([np.pi, 1.0])
        self.state = np.random.uniform(low=-high, high=high)
        self.steps = 0
        return self._get_obs(), {}

    def _get_obs(self):
        th, thdot = self.state
        return np.array([np.cos(th), np.sin(th), thdot], dtype=np.float32)

    def step(self, action):
        self.steps += 1
        th, thdot = self.state
        u = float(np.clip(action[0] if isinstance(action, (np.ndarray, list)) else action, -self.max_torque, self.max_torque))

        # Add random wind gust force
        wind = float(np.random.normal(0.0, 0.3))
        u_total = u + wind

        cost = ((th + np.pi) % (2 * np.pi) - np.pi) ** 2 + 0.1 * (thdot ** 2) + 0.001 * (u ** 2)
        newthdot = thdot + (3 * self.g / (2 * self.l) * np.sin(th) + 3.0 / (self.m * self.l ** 2) * u_total) * self.dt
        newthdot = np.clip(newthdot, -self.max_speed, self.max_speed)
        newth = th + newthdot * self.dt

        self.state = np.array([newth, newthdot])
        reward = -float(cost)
        terminated = False
        truncated = self.steps >= self.max_steps

        return self._get_obs(), reward, terminated, truncated, {"wind_intensity": wind}

    def render(self):
        frame = np.ones((64, 64, 3), dtype=np.uint8) * 20
        th, _ = self.state if self.state is not None else (0.0, 0.0)
        cx, cy = 32, 32
        length = 24
        ex = int(cx + length * np.sin(th))
        ey = int(cy - length * np.cos(th))
        if 0 <= ex < 64 and 0 <= ey < 64:
            frame[max(0, ey-2):min(64, ey+3), max(0, ex-2):min(64, ex+3)] = [255, 180, 50]
        return frame
'''

TEMPLATES = [
    {
        "id": "template_gridworld",
        "name": "Custom GridWorld",
        "category": "Navigation",
        "description": "5x5 discrete navigation arena with obstacles, hazards, step penalties, and target reward.",
        "action_space": "Discrete(4)",
        "observation_space": "Box(2,)",
        "code": TEMPLATE_GRIDWORLD.strip(),
    },
    {
        "id": "template_trading",
        "name": "Portfolio Crypto Trader",
        "category": "Finance & Economics",
        "description": "Dynamic price movement environment simulating buy/sell/hold mechanics, volatility, and returns.",
        "action_space": "Discrete(3)",
        "observation_space": "Box(5,)",
        "code": TEMPLATE_TRADING.strip(),
    },
    {
        "id": "template_windy_pendulum",
        "name": "Windy Inverted Pendulum",
        "category": "Continuous Control",
        "description": "Continuous physics pendulum with stochastic crosswind disturbances and torque control.",
        "action_space": "Box(1,)",
        "observation_space": "Box(3,)",
        "code": TEMPLATE_WINDY_PENDULUM.strip(),
    },
]

FORBIDDEN_MODULES = {
    "os.system", "subprocess", "socket", "http.server", "urllib.request",
    "shutil.rmtree", "posix", "ctypes", "pickle"
}


class ASTSafetyValidator(ast.NodeVisitor):
    """Inspects Python AST to ensure no malicious system operations."""

    def __init__(self):
        self.errors = []
        self.found_classes = []

    def visit_Import(self, node):
        for alias in node.names:
            if alias.name in {"subprocess", "socket", "ctypes", "pickle"}:
                self.errors.append(f"Forbidden security import: '{alias.name}'")
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        if node.module in {"subprocess", "socket", "ctypes", "pickle"}:
            self.errors.append(f"Forbidden security import from: '{node.module}'")
        self.generic_visit(node)

    def visit_ClassDef(self, node):
        self.found_classes.append(node.name)
        self.generic_visit(node)

    def visit_Call(self, node):
        if isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name):
                func_call = f"{node.func.value.id}.{node.func.attr}"
                if func_call in FORBIDDEN_MODULES:
                    self.errors.append(f"Forbidden function call: '{func_call}'")
        elif isinstance(node.func, ast.Name):
            if node.func.id in {"eval", "__import__"}:
                self.errors.append(f"Forbidden execution call: '{node.func.id}()'")
        self.generic_visit(node)


class EnvironmentPluginManager:
    """Manages custom environment plugins, compilation, testing, and registration."""

    def __init__(self):
        CUSTOM_ENV_DIR.mkdir(parents=True, exist_ok=True)
        self.registered_plugins: Dict[str, Dict[str, Any]] = {}
        self._load_persisted_metadata()

    def get_starter_templates(self) -> List[Dict[str, Any]]:
        """Return available starter templates."""
        return TEMPLATES

    def _load_persisted_metadata(self):
        """Loads metadata for previously registered plugins."""
        if REGISTRY_METADATA_FILE.exists():
            try:
                with open(REGISTRY_METADATA_FILE, "r") as f:
                    self.registered_plugins = json.load(f)
            except Exception as e:
                logger.error(f"Failed to load plugins metadata: {e}")
                self.registered_plugins = {}

    def _save_persisted_metadata(self):
        """Saves plugin metadata to disk."""
        try:
            with open(REGISTRY_METADATA_FILE, "w") as f:
                json.dump(self.registered_plugins, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to write plugins metadata: {e}")

    def load_all_persisted_plugins(self, env_manager=None):
        """Loads and registers all saved custom plugin environments on server startup."""
        for env_id, meta in list(self.registered_plugins.items()):
            file_path = CUSTOM_ENV_DIR / meta.get("filename", f"{env_id}.py")
            if file_path.exists():
                try:
                    with open(file_path, "r") as f:
                        code = f.read()
                    self.validate_and_register_plugin(
                        code=code,
                        env_id=env_id,
                        env_name=meta.get("name"),
                        persist=False,
                        env_manager=env_manager
                    )
                    logger.info(f"Loaded persisted environment plugin: {env_id}")
                except Exception as e:
                    logger.warning(f"Could not reload plugin {env_id}: {e}")

    def validate_and_register_plugin(
        self,
        code: str,
        env_id: Optional[str] = None,
        env_name: Optional[str] = None,
        max_episode_steps: int = 200,
        persist: bool = True,
        env_manager = None
    ) -> Dict[str, Any]:
        """
        Parses, safety-checks, compiles, executes dry-run rollouts, and registers
        a custom Gymnasium environment.
        """
        if not code or not code.strip():
            raise ValueError("Environment Python code cannot be empty.")

        # 1. AST Validation
        try:
            tree = ast.parse(code)
        except SyntaxError as syn_err:
            raise ValueError(f"Syntax error in code: {syn_err.msg} (Line {syn_err.lineno})")

        validator = ASTSafetyValidator()
        validator.visit(tree)

        if validator.errors:
            raise ValueError(f"Security validation failed: {'; '.join(validator.errors)}")

        if not validator.found_classes:
            raise ValueError("No class definition found in code. Please define a subclass of gymnasium.Env.")

        # 2. Dynamic Compilation into unique module namespace
        clean_class_name = validator.found_classes[0]
        if not env_name:
            env_name = re.sub(r'([a-z])([A-Z])', r'\1 \2', clean_class_name).replace("Env", "").strip()
            if not env_name:
                env_name = clean_class_name

        if not env_id:
            raw_id = clean_class_name
            if not raw_id.endswith("-v0") and not raw_id.endswith("-v1"):
                raw_id = f"{raw_id}-v0"
            env_id = raw_id

        module_name = f"rl_studio_plugins_{env_id.lower().replace('-', '_').replace('.', '_')}"
        module_spec = importlib.util.spec_from_loader(module_name, loader=None)
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[module_name] = module

        try:
            exec(code, module.__dict__)
        except Exception as exec_err:
            raise ValueError(f"Failed executing module code: {exec_err}")

        env_class = getattr(module, clean_class_name, None)
        if not env_class or not callable(env_class):
            raise ValueError(f"Class '{clean_class_name}' is not callable.")

        # 3. Dry-Run Rollout Verification (5 steps)
        test_instance = None
        t_start = time.perf_counter()
        try:
            try:
                test_instance = env_class(render_mode="rgb_array")
            except TypeError:
                test_instance = env_class()

            obs, info = test_instance.reset(seed=42)
            obs_space = test_instance.observation_space
            act_space = test_instance.action_space

            if obs_space is None or act_space is None:
                raise ValueError("Environment must declare observation_space and action_space.")

            # Perform 5 test steps
            for step_idx in range(5):
                sample_action = act_space.sample()
                step_result = test_instance.step(sample_action)
                if len(step_result) != 5:
                    raise ValueError(f"step() must return 5 values (obs, reward, terminated, truncated, info), got {len(step_result)}")
                obs_next, r, term, trunc, inf = step_result

            # Test render support
            render_supported = False
            try:
                frame = test_instance.render()
                if frame is not None and isinstance(frame, np.ndarray) and frame.ndim >= 2:
                    render_supported = True
            except Exception:
                render_supported = False

        except Exception as rollout_err:
            raise ValueError(f"Environment runtime dry-run failed: {rollout_err}")
        finally:
            if test_instance:
                try:
                    test_instance.close()
                except Exception:
                    pass

        t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        # 4. Introspect Spaces
        act_type = "Discrete" if isinstance(act_space, gym.spaces.Discrete) else "Box" if isinstance(act_space, gym.spaces.Box) else str(act_space)
        act_desc = f"Discrete({act_space.n})" if isinstance(act_space, gym.spaces.Discrete) else f"Box(shape={act_space.shape})" if isinstance(act_space, gym.spaces.Box) else str(act_space)

        obs_type = "Box" if isinstance(obs_space, gym.spaces.Box) else "Discrete" if isinstance(obs_space, gym.spaces.Discrete) else str(obs_space)
        obs_desc = f"Box(shape={obs_space.shape})" if isinstance(obs_space, gym.spaces.Box) else str(obs_space)

        compatible_algos = ["DQN", "PPO", "A2C", "Q-Learning", "SARSA"] if isinstance(act_space, gym.spaces.Discrete) else ["PPO", "A2C", "DDPG", "SAC", "TD3"]

        # 5. Register with Gymnasium
        if env_id in registry:
            del registry[env_id]

        register(
            id=env_id,
            entry_point=f"{module_name}:{clean_class_name}",
            max_episode_steps=max_episode_steps,
        )

        filename = f"{env_id}.py"
        plugin_info = {
            "id": env_id,
            "name": env_name,
            "category": "Custom Plugins",
            "category_id": "custom_plugins",
            "class_name": clean_class_name,
            "description": f"Custom plugin environment with {act_desc} action space and {obs_desc} observation space.",
            "action_space": act_desc,
            "action_space_type": act_type.lower(),
            "observation_space": obs_desc,
            "observation_space_type": obs_type.lower(),
            "max_episode_steps": max_episode_steps,
            "difficulty": "Custom",
            "render_supported": render_supported,
            "available": True,
            "compatible_algorithms": compatible_algos,
            "filename": filename,
            "validation_metrics": {
                "dry_run_steps": 5,
                "latency_ms": round(t_elapsed_ms, 2),
                "obs_shape": list(obs_space.shape) if hasattr(obs_space, "shape") and obs_space.shape is not None else None,
                "render_mode_rgb": render_supported
            }
        }

        # 6. Save & Persist if requested
        if persist:
            file_path = CUSTOM_ENV_DIR / filename
            with open(file_path, "w") as f:
                f.write(code)
            self.registered_plugins[env_id] = plugin_info
            self._save_persisted_metadata()

        # 7. Update EnvironmentManager in-memory registry
        if env_manager:
            self._inject_into_env_manager(env_manager, plugin_info)

        return plugin_info

    def _inject_into_env_manager(self, env_manager, plugin_info: Dict[str, Any]):
        """Dynamically injects or updates the environment in EnvironmentManager's catalog."""
        try:
            found = False
            for idx, item in enumerate(env_manager.environment_registry):
                if item.get("id") == plugin_info["id"]:
                    env_manager.environment_registry[idx] = plugin_info
                    found = True
                    break
            if not found:
                env_manager.environment_registry.append(plugin_info)
            logger.info(f"Injected custom plugin {plugin_info['id']} into EnvironmentManager registry")
        except Exception as e:
            logger.warning(f"Could not update in-memory EnvironmentManager registry: {e}")

    def list_plugins(self) -> List[Dict[str, Any]]:
        """Return list of all registered plugin environments."""
        return list(self.registered_plugins.values())

    def get_plugin_code(self, env_id: str) -> Optional[str]:
        """Fetch raw code for a custom environment."""
        meta = self.registered_plugins.get(env_id)
        if not meta:
            return None
        file_path = CUSTOM_ENV_DIR / meta.get("filename", f"{env_id}.py")
        if file_path.exists():
            with open(file_path, "r") as f:
                return f.read()
        return None

    def delete_plugin(self, env_id: str, env_manager=None) -> bool:
        """Deletes a custom plugin from disk and registry."""
        meta = self.registered_plugins.pop(env_id, None)
        if meta:
            self._save_persisted_metadata()
            file_path = CUSTOM_ENV_DIR / meta.get("filename", f"{env_id}.py")
            if file_path.exists():
                try:
                    file_path.unlink()
                except Exception as e:
                    logger.warning(f"Could not delete plugin file: {e}")

            if env_id in registry:
                try:
                    del registry[env_id]
                except Exception:
                    pass

            if env_manager:
                env_manager.environment_registry = [
                    item for item in env_manager.environment_registry if item.get("id") != env_id
                ]
            return True
        return False


# Global singleton
plugin_manager = EnvironmentPluginManager()
