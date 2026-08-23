import gymnasium as gym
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