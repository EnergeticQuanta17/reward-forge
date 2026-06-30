import logging
import psutil
import time
from typing import Dict, Any
import threading
from datetime import datetime

logger = logging.getLogger(__name__)

class ResourceMonitor:
    """Monitor system resources during training."""
    
    def __init__(self, max_memory_mb: int = 4096, max_cpu_percent: int = 80):
        self.max_memory_mb = max_memory_mb
        self.max_cpu_percent = max_cpu_percent
        self.process = psutil.Process()
        self.monitoring = False
        self.monitor_thread = None
        self.stats = {
            "memory_usage_mb": [],
            "cpu_percent": [],
            "timestamps": []
        }
    
    def start_monitoring(self, interval: float = 1.0):
        """Start resource monitoring in background thread."""
        if self.monitoring:
            return
        
        self.monitoring = True
        self.monitor_thread = threading.Thread(
            target=self._monitor_loop, 
            args=(interval,),
            daemon=True
        )
        self.monitor_thread.start()
        logger.info("Resource monitoring started")
    
    def stop_monitoring(self):
        """Stop resource monitoring."""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=2.0)
        logger.info("Resource monitoring stopped")
    
    def _monitor_loop(self, interval: float):
        """Main monitoring loop."""
        while self.monitoring:
            try:
                # Get current resource usage
                memory_info = self.process.memory_info()
                memory_mb = memory_info.rss / 1024 / 1024
                cpu_percent = self.process.cpu_percent()
                
                # Store stats
                self.stats["memory_usage_mb"].append(memory_mb)
                self.stats["cpu_percent"].append(cpu_percent)
                self.stats["timestamps"].append(datetime.utcnow().isoformat())
                
                # Keep only last 100 measurements
                if len(self.stats["memory_usage_mb"]) > 100:
                    for key in self.stats:
                        self.stats[key] = self.stats[key][-100:]
                
                # Check for resource limits
                if memory_mb > self.max_memory_mb:
                    logger.warning(f"Memory usage ({memory_mb:.1f} MB) exceeds limit ({self.max_memory_mb} MB)")
                
                if cpu_percent > self.max_cpu_percent:
                    logger.warning(f"CPU usage ({cpu_percent:.1f}%) exceeds limit ({self.max_cpu_percent}%)")
                
                time.sleep(interval)
                
            except Exception as e:
                logger.error(f"Error in resource monitoring: {e}")
                time.sleep(interval)
    
    def get_current_stats(self) -> Dict[str, Any]:
        """Get current resource statistics including per-core CPU usage."""
        try:
            memory_info = self.process.memory_info()
            memory_mb = memory_info.rss / 1024 / 1024
            cpu_percent = self.process.cpu_percent()

            # Get per-core CPU usage (system-wide, not just this process)
            cpu_per_core = psutil.cpu_percent(interval=0.1, percpu=True)
            cpu_cores = psutil.cpu_count(logical=True)

            return {
                "memory_usage_mb": round(memory_mb, 2),
                "cpu_percent": round(cpu_percent, 2),
                "cpu_cores": cpu_cores,
                "cpu_per_core": [round(usage, 1) for usage in cpu_per_core],
                "cpu_average": round(sum(cpu_per_core) / len(cpu_per_core), 1) if cpu_per_core else 0,
                "max_memory_mb": self.max_memory_mb,
                "max_cpu_percent": self.max_cpu_percent,
                "timestamp": datetime.utcnow().isoformat()
            }
        except Exception as e:
            logger.error(f"Error getting current stats: {e}")
            return {
                "memory_usage_mb": 0,
                "cpu_percent": 0,
                "cpu_cores": 0,
                "cpu_per_core": [],
                "cpu_average": 0
            }
    
    def get_historical_stats(self) -> Dict[str, Any]:
        """Get historical resource statistics."""
        return self.stats.copy()

class PerformanceTracker:
    """Track training performance metrics."""
    
    def __init__(self):
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_times = []
        self.loss_values = []
        self.start_time = None
        self.last_update_time = None
    
    def start_tracking(self):
        """Start performance tracking."""
        self.start_time = time.time()
        self.last_update_time = self.start_time
        logger.info("Performance tracking started")
    
    def add_episode(self, reward: float, length: int):
        """Add episode data."""
        current_time = time.time()
        self.episode_rewards.append(reward)
        self.episode_lengths.append(length)
        self.episode_times.append(current_time)
        self.last_update_time = current_time
    
    def add_loss(self, loss: float):
        """Add loss value."""
        self.loss_values.append(loss)
    
    def get_current_metrics(self, lookback: int = 100) -> Dict[str, Any]:
        """Get current performance metrics."""
        if not self.episode_rewards:
            return {
                "episodes_completed": 0,
                "mean_reward": 0.0,
                "std_reward": 0.0,
                "min_reward": 0.0,
                "max_reward": 0.0,
                "mean_length": 0.0,
                "success_rate": 0.0,
                "fps": 0.0,
                "total_time": 0.0
            }
        
        # Get recent episodes
        recent_rewards = self.episode_rewards[-lookback:]
        recent_lengths = self.episode_lengths[-lookback:]
        
        # Calculate metrics
        mean_reward = sum(recent_rewards) / len(recent_rewards)
        std_reward = 0.0
        if len(recent_rewards) > 1:
            variance = sum((r - mean_reward) ** 2 for r in recent_rewards) / len(recent_rewards)
            std_reward = variance ** 0.5
        
        min_reward = min(recent_rewards)
        max_reward = max(recent_rewards)
        mean_length = sum(recent_lengths) / len(recent_lengths)
        
        # Calculate success rate (episodes with positive reward)
        successful_episodes = sum(1 for r in recent_rewards if r > 0)
        success_rate = successful_episodes / len(recent_rewards)
        
        # Calculate FPS
        fps = 0.0
        if len(self.episode_times) > 1:
            time_diff = self.episode_times[-1] - self.episode_times[0]
            if time_diff > 0:
                total_steps = sum(recent_lengths)
                fps = total_steps / time_diff
        
        # Total training time
        total_time = 0.0
        if self.start_time:
            total_time = time.time() - self.start_time
        
        return {
            "episodes_completed": len(self.episode_rewards),
            "mean_reward": round(mean_reward, 4),
            "std_reward": round(std_reward, 4),
            "min_reward": round(min_reward, 4),
            "max_reward": round(max_reward, 4),
            "mean_length": round(mean_length, 2),
            "success_rate": round(success_rate, 4),
            "fps": round(fps, 2),
            "total_time": round(total_time, 2)
        }
    
    def reset(self):
        """Reset all tracking data."""
        self.episode_rewards.clear()
        self.episode_lengths.clear()
        self.episode_times.clear()
        self.loss_values.clear()
        self.start_time = None
        self.last_update_time = None

def setup_logging(log_level: str = "INFO"):
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("rl_backend.log")
        ]
    )
    
    # Reduce noise from some libraries
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("gymnasium").setLevel(logging.WARNING)
    logging.getLogger("stable_baselines3").setLevel(logging.WARNING)
