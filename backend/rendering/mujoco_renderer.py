"""
MuJoCo Subprocess Renderer
Handles MuJoCo rendering in a separate process to avoid macOS main thread issues.
"""

import multiprocessing as mp
import gymnasium as gym
import numpy as np
import pickle
import logging
from typing import Optional, Dict, Any
import traceback
import cloudpickle

logger = logging.getLogger(__name__)


class MuJoCoSubprocessRenderer:
    """Manages a subprocess for MuJoCo rendering."""
    
    def __init__(self, env_name: str, render_mode: str = "rgb_array", env_payload=None):
        self.env_name = env_name
        self.env_payload = env_payload
        self.render_mode = render_mode
        self.process = None
        self.request_queue = None
        self.response_queue = None
        self.is_initialized = False
        
    def start(self):
        """Start the rendering subprocess."""
        if self.is_initialized:
            logger.warning("Subprocess renderer already started")
            return
            
        # Create communication queues
        context = mp.get_context("spawn")
        self.request_queue = context.Queue()
        self.response_queue = context.Queue()
        
        # Start subprocess
        self.process = context.Process(
            target=_render_worker,
            args=(self.env_name, self.render_mode, self.request_queue, self.response_queue, self.env_payload),
            daemon=False
        )
        self.process.start()
        
        # Wait for initialization confirmation
        try:
            response = self.response_queue.get(timeout=10)
            if response['type'] == 'initialized':
                self.is_initialized = True
                logger.info(f"MuJoCo subprocess renderer started (PID: {self.process.pid})")
            else:
                raise RuntimeError(f"Unexpected response: {response}")
        except Exception as e:
            logger.error(f"Failed to initialize subprocess renderer: {e}")
            self.stop()
            raise
    
    def reset(self, seed: Optional[int] = None) -> tuple:
        """Reset the environment in the subprocess."""
        if not self.is_initialized:
            raise RuntimeError("Renderer not initialized. Call start() first.")
        
        self.request_queue.put({
            'command': 'reset',
            'seed': seed
        })
        
        response = self.response_queue.get(timeout=5)
        
        if response['type'] == 'error':
            raise RuntimeError(f"Reset failed: {response['error']}")
        
        return response['obs'], response['info']
    
    def step(self, action) -> tuple:
        """Take a step in the environment."""
        if not self.is_initialized:
            raise RuntimeError("Renderer not initialized. Call start() first.")
        
        # Serialize action
        action_data = pickle.dumps(action)
        
        self.request_queue.put({
            'command': 'step',
            'action': action_data
        })
        
        response = self.response_queue.get(timeout=5)
        
        if response['type'] == 'error':
            raise RuntimeError(f"Step failed: {response['error']}")
        
        return (
            response['obs'],
            response['reward'],
            response['terminated'],
            response['truncated'],
            response['info']
        )
    
    def render(self) -> Optional[np.ndarray]:
        """Render and get the current frame."""
        if not self.is_initialized:
            raise RuntimeError("Renderer not initialized. Call start() first.")
        
        self.request_queue.put({'command': 'render'})
        
        response = self.response_queue.get(timeout=5)
        
        if response['type'] == 'error':
            logger.error(f"Render failed: {response['error']}")
            return None
        
        return response['frame']
    
    def stop(self):
        """Stop the rendering subprocess."""
        if not self.is_initialized:
            return
        
        try:
            self.request_queue.put({'command': 'stop'})
            self.process.join(timeout=5)
            
            if self.process.is_alive():
                logger.warning("Subprocess didn't terminate gracefully, killing it")
                self.process.terminate()
                self.process.join(timeout=2)
                
                if self.process.is_alive():
                    self.process.kill()
                    
        except Exception as e:
            logger.error(f"Error stopping subprocess: {e}")
        finally:
            self.is_initialized = False
            logger.info("MuJoCo subprocess renderer stopped")
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


def _render_worker(env_name: str, render_mode: str, request_queue: mp.Queue, response_queue: mp.Queue, env_payload=None):
    """
    Worker function that runs in the subprocess.
    This runs on the subprocess's main thread, so MuJoCo/OpenGL works fine.
    """
    env = None
    
    try:
        # Create environment with rendering
        env = cloudpickle.loads(env_payload) if env_payload is not None else gym.make(env_name, render_mode=render_mode)
        
        # Send initialization confirmation
        response_queue.put({'type': 'initialized'})
        
        # Process commands
        while True:
            try:
                request = request_queue.get(timeout=60)  # 60 second timeout for idle
                command = request['command']
                
                if command == 'reset':
                    seed = request.get('seed')
                    obs, info = env.reset(seed=seed)
                    response_queue.put({
                        'type': 'reset',
                        'obs': obs,
                        'info': info
                    })
                
                elif command == 'step':
                    action = pickle.loads(request['action'])
                    obs, reward, terminated, truncated, info = env.step(action)
                    response_queue.put({
                        'type': 'step',
                        'obs': obs,
                        'reward': reward,
                        'terminated': terminated,
                        'truncated': truncated,
                        'info': info
                    })
                
                elif command == 'render':
                    frame = env.render()
                    response_queue.put({
                        'type': 'render',
                        'frame': frame
                    })
                
                elif command == 'stop':
                    break
                
                else:
                    response_queue.put({
                        'type': 'error',
                        'error': f'Unknown command: {command}'
                    })
                    
            except Exception as e:
                error_msg = f"Worker error: {e}\n{traceback.format_exc()}"
                logger.error(error_msg)
                response_queue.put({
                    'type': 'error',
                    'error': error_msg
                })
    
    except Exception as e:
        error_msg = f"Worker initialization error: {e}\n{traceback.format_exc()}"
        logger.error(error_msg)
        response_queue.put({
            'type': 'error',
            'error': error_msg
        })
    
    finally:
        if env:
            env.close()


# ============================================================================
# Integration helper functions
# ============================================================================

def is_mujoco_environment(env) -> bool:
    """Detect if an environment is a MuJoCo environment."""
    env_module = str(type(env).__module__)
    env_name = str(type(env).__name__)
    env_spec = str(getattr(env, 'spec', ''))
    
    return any([
        'mujoco' in env_module.lower(),
        'mujoco' in env_name.lower(),
        'mujoco' in env_spec.lower()
    ])


def should_use_subprocess_renderer(env, is_macos: bool, is_main_thread: bool) -> bool:
    """Determine if subprocess renderer should be used."""
    return is_macos and not is_main_thread


def create_subprocess_renderer_if_needed(env, session_id: str) -> Optional[MuJoCoSubprocessRenderer]:
    """
    Create subprocess renderer if needed for MuJoCo on macOS background thread.
    
    Returns:
        MuJoCoSubprocessRenderer if needed, None otherwise
    """
    import threading
    import platform
    
    is_macos = platform.system() == 'Darwin'
    is_main_thread = threading.current_thread() is threading.main_thread()
    
    if should_use_subprocess_renderer(env, is_macos, is_main_thread):
        env_name = env.spec.id if hasattr(env, 'spec') else 'unknown'
        logger.info(f"Creating subprocess renderer for {env_name} (session: {session_id})")
        
        renderer = MuJoCoSubprocessRenderer(
            env_name=env_name,
            render_mode="rgb_array",
            env_payload=cloudpickle.dumps(env),
        )
        
        return renderer
    
    return None