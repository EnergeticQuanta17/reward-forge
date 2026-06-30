"""
Job Queue Models and Data Structures

This module defines the data models for the experiment queue management system.
Uses dataclasses for clean, immutable-by-default data structures.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Optional, List
from enum import Enum
from datetime import datetime
import json


class JobStatus(Enum):
    """Job execution status."""
    QUEUED = "queued"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"


class JobPriority(Enum):
    """Job priority levels for queue ordering."""
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"

    def to_int(self) -> int:
        """Convert priority to integer for comparison."""
        return {"low": 1, "normal": 2, "high": 3}[self.value]


@dataclass
class Job:
    """
    Represents a training job in the queue.

    Attributes:
        id: Unique job identifier (UUID)
        name: Human-readable job name
        environment: Gymnasium environment ID
        algorithm: RL algorithm name (PPO, DQN, etc.)
        status: Current job status
        priority: Job priority for queue ordering
        episodes: Total episodes to train
        currentEpisode: Current episode number (0-based)
        bestReward: Best reward achieved so far
        averageReward: Running average reward
        timeElapsed: Elapsed training time in seconds
        estimatedTimeRemaining: Estimated time to completion in seconds
        createdAt: ISO timestamp of job creation
        startedAt: ISO timestamp when job started (None if not started)
        completedAt: ISO timestamp when job completed (None if not completed)
        errorMessage: Error message if job failed (None if no error)
        hyperparameters: Algorithm hyperparameters
        logs: Training log messages
        sessionId: RLManager session ID (None until job starts)
        queuePosition: Position in queue (0-based, 0 = next to run)
        rqJobId: RQ (Redis Queue) job ID for tracking
    """
    id: str
    name: str
    environment: str
    algorithm: str
    status: JobStatus
    priority: JobPriority
    episodes: int
    currentEpisode: int = 0
    bestReward: float = 0.0
    averageReward: float = 0.0
    timeElapsed: int = 0
    estimatedTimeRemaining: Optional[int] = None
    createdAt: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    startedAt: Optional[str] = None
    completedAt: Optional[str] = None
    errorMessage: Optional[str] = None
    hyperparameters: Optional[Dict[str, Any]] = None
    logs: List[str] = field(default_factory=list)
    sessionId: Optional[str] = None
    queuePosition: int = 0
    rqJobId: Optional[str] = None
    videoPath: Optional[str] = None  # Path to generated demo video
    modelPath: Optional[str] = None  # Path to saved model weights
    metricsPath: Optional[str] = None  # Path to saved performance metrics

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert job to dictionary for JSON serialization.
        Handles enum conversion automatically.
        """
        data = asdict(self)
        # Convert enums to their string values
        data['status'] = self.status.value
        data['priority'] = self.priority.value
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Job':
        """
        Create Job instance from dictionary.
        Handles enum conversion automatically.
        """
        # Convert string status/priority back to enums
        if isinstance(data.get('status'), str):
            data['status'] = JobStatus(data['status'])
        if isinstance(data.get('priority'), str):
            data['priority'] = JobPriority(data['priority'])

        # Handle missing optional fields
        if 'logs' not in data or data['logs'] is None:
            data['logs'] = []
        if 'hyperparameters' not in data or data['hyperparameters'] is None:
            data['hyperparameters'] = {}

        return cls(**data)

    def to_json(self) -> str:
        """Serialize job to JSON string."""
        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, json_str: str) -> 'Job':
        """Deserialize job from JSON string."""
        return cls.from_dict(json.loads(json_str))

    def update_progress(
        self,
        current_episode: int,
        average_reward: float,
        best_reward: float,
        time_elapsed: int,
        estimated_time_remaining: Optional[int] = None
    ):
        """Update job progress metrics (in-place)."""
        self.currentEpisode = current_episode
        self.averageReward = average_reward
        self.bestReward = best_reward
        self.timeElapsed = time_elapsed
        self.estimatedTimeRemaining = estimated_time_remaining


@dataclass
class CreateJobRequest:
    """
    Request model for creating a new job.
    Matches frontend TypeScript interface.
    """
    name: str
    environment: str
    algorithm: str
    episodes: int
    priority: str = "normal"
    hyperparameters: Optional[Dict[str, Any]] = None
    runWithSeeds: bool = False
    saveCheckpoints: bool = True
    autoArchive: bool = False

    def to_job(self, job_id: str) -> Job:
        """Convert request to Job instance with generated ID."""
        return Job(
            id=job_id,
            name=self.name,
            environment=self.environment,
            algorithm=self.algorithm,
            status=JobStatus.QUEUED,
            priority=JobPriority(self.priority),
            episodes=self.episodes,
            hyperparameters=self.hyperparameters or {},
        )


@dataclass
class QueueStats:
    """
    Queue statistics and resource usage metrics.
    Sent to frontend for monitoring dashboard.
    """
    queuedCount: int
    runningCount: int
    pausedCount: int
    completedCount: int
    failedCount: int
    totalCount: int
    maxConcurrent: int
    gpuUsage: float
    cpuCores: int
    cpuPerCoreUsage: List[float]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)


@dataclass
class JobHistoryData:
    """
    Historical data for a completed job.
    Used for replaying training on dashboard.
    """
    job: Job
    historicalMetrics: Dict[str, Any]  # Episode rewards, losses, etc.
    videoReplay: Optional[Dict[str, Any]] = None  # Cached frames for replay

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'job': self.job.to_dict(),
            'historicalMetrics': self.historicalMetrics,
            'videoReplay': self.videoReplay
        }


# Type aliases for clarity
JobId = str
SessionId = str
RQJobId = str
