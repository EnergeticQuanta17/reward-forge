# RL-Playhouse Project: Comprehensive Architecture Analysis

## Executive Summary

RL-Playhouse is a sophisticated reinforcement learning visualization and experimentation platform consisting of:

1. **Backend (AutoRL)**: Python/FastAPI server with WebSocket support for real-time RL training
2. **Frontend (rl-playhouse)**: React/TypeScript SPA with modern UI components
3. **Integration**: WebSocket-based message protocol connecting both systems

The system currently supports single-agent training with 6 algorithms (DQN, PPO, A2C, SAC, TD3, DDPG) across 20+ environments with explainable AI capabilities for decision analysis.

---

## PART 1: BACKEND ARCHITECTURE (AutoRL)

### 1.1 Core Components Overview

```
/Users/preetham/Projects/Project-RL/AutoRL/rl-playground-backend/
├── main.py                          # FastAPI entry point, WebSocket server
├── rl_manager.py                    # Central orchestrator for training sessions
├── algorithm_manager.py             # Stable-Baselines3 wrapper
├── environment_manager.py           # Gymnasium environment wrapper
├── explainable_ai_handler.py        # XRL: action explanations & decision analysis
├── config_loader.py                 # Dynamic config system (JSON-based)
├── frame_cache.py                   # LRU cache for demo frames
├── training_data_structures.py      # Metrics tracking (episode, step, algorithm-specific)
├── custom_reward_wrapper.py         # Custom reward function application
├── reward_policy_manager.py         # Reward policy management
├── reward_templates.py              # Preset reward patterns
├── configs/                         # Rich environment/algorithm metadata
│   ├── environments/                # 20+ env configs with detailed metadata
│   ├── algorithms/                  # Algorithm configs with hyperparameters
│   └── categories/                  # Category definitions
├── utils/
│   ├── serialization.py             # WebSocket message formatting
│   ├── monitoring.py                # Resource & performance tracking
│   ├── redis_utils.py               # Session persistence
│   ├── action_overlay.py            # Frame annotation with actions
│   └── video_generator.py           # Video creation from frames
├── models/                          # Data models (XRL structures)
├── job_models.py                    # Job queue data models
├── job_queue_manager.py             # Concurrent job scheduling
└── database/                        # Persistent storage
```

### 1.2 Main Entry Point (main.py)

**Purpose**: FastAPI application with WebSocket endpoint for real-time communication

**Key Features**:
- Headless operation: Forces SDL_VIDEODRIVER=dummy to run without GUI
- CORS middleware: Allows frontend to connect from different origin
- Static file mounting: Serves videos and metrics JSON files
- WebSocket endpoint at `/ws` for bidirectional communication

**Architecture Pattern**:
```
ConnectionManager (manages active WebSocket connections)
    ├── active_connections: Dict[connection_id] -> WebSocket
    └── session_connections: Dict[session_id] -> connection_id

MessageHandler (routes incoming messages to handlers)
    └── 40+ handler methods for different message types

Message Flow:
1. Client sends WebSocket message
2. MessageHandler.handle_[type]() processes it
3. RLManager or other component executes action
4. Response sent back via manager.send_message()
```

**Message Routing** (40+ message types):
- Session management: `create_session`, `get_session_status`, `list_sessions`
- Training: `start_training`, `stop_training`, `pause_training`, `resume_training`
- Model: `save_model`, `load_model`, `save_model_package`, `load_model_package`
- Demo: `run_demo`, `pause_demo`, `resume_demo`, `stop_demo`, `change_demo_speed`, `seek_to_step`
- Environment/Algorithm discovery: `get_environments`, `get_algorithms`, `validate_hyperparameters`
- Explainable AI: `get_explainable_episode_data`, `explain_action`, `get_step_frame`
- Reward policies: `save_reward_policy`, `load_reward_policy`, `list_reward_policies`
- Jobs: `create_job`, `start_watching_job`, `stop_watching_job`

### 1.3 RLManager (rl_manager.py)

**Purpose**: Central orchestrator for all RL training sessions

**Key Classes**:
```python
TrainingState (Enum):
    IDLE, INITIALIZING, TRAINING, PAUSED, COMPLETED, FAILED, STOPPED, LOADED

TrainingSession (DataClass):
    - session_id: str
    - environment_id: str
    - algorithm_name: str
    - hyperparameters: Dict
    - total_timesteps: int
    - state: TrainingState
    - max_episodes: Optional[int]
    - current_timestep: int
    - error_message: Optional[str]
    - reward_policy_id: Optional[str]  # For custom rewards
    - performance_tracker: Optional[PerformanceTracker]

RLManager (Main Orchestrator):
    - active_sessions: Dict[session_id] -> TrainingSession
    - training_futures: Dict[session_id] -> Future
    - executor: ThreadPoolExecutor (max_workers = max_concurrent_sessions)
    - environment_manager: EnvironmentManager
    - algorithm_manager: AlgorithmManager
    - websocket_handlers: Dict[session_id] -> async callback
    - training_pause_events: Dict[session_id] -> threading.Event
    - training_stop_events: Dict[session_id] -> threading.Event
    - active_demos: Dict[session_id] -> stop_event
    - demo_pause_events: Dict[session_id] -> pause_event
    - demo_speed_settings: Dict[session_id] -> speed_multiplier
    - resource_monitor: ResourceMonitor
```

**Session Lifecycle**:
```
1. create_session()
   - Initializes TrainingSession with IDLE state
   - Creates environment and algorithm instances
   - Applies custom reward policy if specified
   - Returns session_id

2. start_training(session_id, websocket_handler)
   - Validates session exists
   - Creates callback to track metrics
   - Submits _run_training() to ThreadPoolExecutor
   - Sends "training_start_success" message
   - Callback sends "training_update" messages during training
   - On completion: "training_complete" message

3. pause_training(session_id)
   - Sets threading.Event to pause training loop
   - Model continues learning but paused event blocks step updates

4. resume_training(session_id)
   - Clears pause event, resumes step updates

5. stop_training(session_id)
   - Sets stop event, terminates training
   - Cleans up session resources

6. _cleanup_session(session_id)
   - Removes from active_sessions
   - Cancels futures
   - Cleans up pause/stop events
```

**Key Methods**:
- `async create_session()`: Create new training session
- `async start_training()`: Begin training loop
- `async run_demo()`: Run trained agent demonstration
- `pause_training()` / `resume_training()`: Pause/resume control
- `stop_training()`: Terminate training
- `get_session_status()`: Return current session state
- `save_model()` / `load_model()`: Model persistence
- `handle_chart_config_request()`: Chart data generation
- `export_training_data()`: Data export (JSON/CSV/Pickle)

**Threading Model**:
- Main thread: FastAPI/WebSocket event loop
- Training threads: ThreadPoolExecutor with worker threads
- Thread-safe: Uses `session_lock` for concurrent access
- Event signaling: pause_event and stop_event for inter-thread control

### 1.4 EnvironmentManager (environment_manager.py)

**Purpose**: Wrapper for Gymnasium environments

**Key Components**:
```python
EnvironmentWrapper:
    - env_id: str
    - env: gymnasium.Env
    - render_mode: 'rgb_array' (headless rendering)
    - last_observation
    - last_action
    - episode_step
    - episode_reward

FlattenTupleObservationWrapper:
    - Wraps Tuple observation spaces (e.g., Blackjack)
    - Converts to MultiDiscrete for algorithm compatibility
```

**Features**:
- Creates Gymnasium environments dynamically
- Handles Tuple observation space flattening (for algorithms like DQN)
- Supports 20+ environments:
  - Classic Control: CartPole, MountainCar, Acrobot, Pendulum, LunarLander
  - Box2D: BipedalWalker, CarRacing
  - Toy Text: FrozenLake, Taxi, Blackjack, CliffWalking
  - MuJoCo: Ant, HalfCheetah, Hopper, Walker2d, Swimmer, Humanoid, etc.
- Forces RGB array rendering for headless operation
- Integrates with action overlay system for frame annotations

**Configuration Integration**:
- Loads environment metadata from JSON configs
- Provides action/observation space information to frontend
- Includes reward structure and termination conditions

### 1.5 AlgorithmManager (algorithm_manager.py)

**Purpose**: Wraps Stable-Baselines3 algorithms

**Supported Algorithms**:
1. **DQN** (Deep Q-Network): Discrete actions
2. **PPO** (Proximal Policy Optimization): Discrete & continuous
3. **A2C** (Advantage Actor-Critic): Discrete & continuous
4. **SAC** (Soft Actor-Critic): Continuous actions
5. **TD3** (Twin Delayed DDPG): Continuous actions
6. **DDPG** (Deep Deterministic Policy Gradient): Continuous actions

**Key Features**:
```python
WebSocketCallback (Custom Callback):
    - Tracks episode metrics
    - Stores best/worst/latest trajectories
    - Sends real-time updates via WebSocket
    - Supports pause/stop events
    
SessionTrainingData:
    - episode_data: List[EpisodeData]
    - best_episode, best_reward
    - average_reward
    - Methods for episode selection
```

**Metrics Tracking** (training_data_structures.py):
```python
EpisodeMetrics:
    - episode_number, reward, length, timestamp
    - cumulative_reward, average_reward

TrainingStepMetrics:
    - step_number, loss, gradient_norm
    - action, observation, next_observation

AlgorithmSpecificMetrics:
    - Q-values (DQN)
    - Policy loss, value loss, entropy (PPO/A2C)
    - Policy entropy (SAC)

ComprehensiveTrainingMetrics:
    - Aggregates all above metrics
    - Windowed statistics (moving average)
```

**Training Loop** in `_run_training()`:
1. Initialize environment
2. Apply custom reward wrapper if specified
3. Create algorithm with hyperparameters
4. Execute `model.learn()` with WebSocketCallback
5. Callback captures metrics at each episode
6. Send updates to frontend via WebSocket
7. Handle pause/stop events

### 1.6 ExplainableAIHandler (explainable_ai_handler.py)

**Purpose**: Generate interpretable explanations for RL agent decisions

**Key Methods**:

```python
replay_episode_with_explanations(session_id, episode_selection, max_steps):
    """
    Replay stored episode trajectory with:
    - Observations (model input)
    - Actions (model output)
    - Rewards (environment feedback)
    - Algorithm-specific explanations (Q-values, probabilities)
    - Rendered frames (RGB array)
    
    Returns:
    {
        episode_id: int,
        total_steps: int,
        total_reward: float,
        steps: [
            {
                step: int,
                observation: ObservationData,
                action: int | list,
                reward: float,
                explanation: ExplanationData,  # Algorithm-specific
                frame: str  # Base64 JPEG
            }
        ],
        observation_space: ObservationSpaceConfig,
        action_space: ActionSpaceConfig
    }
    """

explain_action(session_id, observation, action):
    """
    Explain why agent chose specific action given observation
    
    Returns algorithm-specific explanation:
    - DQN: Q-values for all actions, top-3 ranking
    - PPO/A2C: Action probabilities
    - SAC: Generic explanation for continuous actions
    """

get_step_frame(session_id, episode_id, step):
    """Retrieve rendered frame for specific step"""
```

**Algorithm-Specific Explanations**:

**DQN/DDQN**:
```python
explanation = {
    algorithm: "DQN",
    chosen_action: 1,
    chosen_action_name: "Push cart right",
    confidence_score: 0.85,  # softmax(Q-values)
    top_3_actions: [
        {rank: 1, action: 1, q_value: 2.34, confidence: 0.85},
        {rank: 2, action: 0, q_value: 1.12, confidence: 0.14},
        {rank: 3, action: 2, q_value: 0.05, confidence: 0.01}
    ],
    all_values: [Q-value for each action],
    reasoning: "Strong Q-value indicates confident action selection...",
    confidence_heatmap: [[heatmap_data]]
}
```

**PPO/A2C**:
```python
explanation = {
    algorithm: "PPO",
    chosen_action: 1,
    chosen_action_name: "Move forward",
    confidence_score: 0.72,  # From policy distribution
    top_3_actions: [
        {rank: 1, action: 1, probability: 0.72},
        {rank: 2, action: 0, probability: 0.20},
        {rank: 3, action: 2, probability: 0.08}
    ],
    reasoning: "Policy network strongly favors forward action...",
    confidence_heatmap: [[heatmap_data]]
}
```

**Frame Generation**:
- Stores best/worst/latest trajectories with full step data
- Renders frames using environment.render()
- Encodes as base64 JPEG for WebSocket transmission
- LRU cache prevents memory overflow

**Integration Points**:
- FrameCache: Stores rendered frames for fast retrieval
- WebSocket: Sends explainable data to frontend
- ConfigManager: Loads observation/action space metadata

### 1.7 Configuration System (config_loader.py)

**Purpose**: Dynamic, JSON-based environment and algorithm configuration

**Architecture**:
```
ConfigManager (Singleton):
    - environments: Dict[env_id] -> EnvConfig
    - algorithms: Dict[algo_id] -> AlgoConfig
    - categories: Dict[category_id] -> CategoryConfig
    
    Methods:
    - list_environments(category, tags, difficulty)
    - search_environments(query)
    - get_environment(env_id)
    - get_compatible_algorithms(env_id)
    - list_algorithms(category, action_space_type, tags)
    - validate_hyperparameters(algo_id, hyperparams)
    - get_recommended_hyperparameters(algo_id, env_id)
```

**Environment Config Structure** (CartPole-v1.json):
```json
{
  "id": "CartPole-v1",
  "name": "CartPole",
  "category": "classic_control",
  "description": "...",
  "tags": ["discrete", "easy", "control"],
  "difficulty": "Easy",
  
  "action_space": {
    "type": "Discrete",
    "n": 2,
    "actions": [
      {"id": 0, "name": "Push left", "description": "..."},
      {"id": 1, "name": "Push right", "description": "..."}
    ]
  },
  
  "observation_space": {
    "type": "Box",
    "shape": [4],
    "observations": [
      {
        "index": 0,
        "name": "Cart Position",
        "range": "(-4.8, 4.8)",
        "unit": "meters",
        "meaning": "Distance from center of track..."
      },
      // ... 3 more observations
    ]
  },
  
  "reward_structure": {
    "type": "Dense",
    "range": [0, 1],
    "components": [...]
  },
  
  "termination_conditions": [...],
  "physics": {...},
  "rendering": {"modes": ["rgb_array"], "fps": 50},
  "complexity": {...},
  "benchmark_scores": {...},
  "compatible_algorithms": ["DQN", "PPO", ...],
  "recommended_hyperparameters": {
    "DQN": {"learning_rate": 1e-4, ...},
    "PPO": {...}
  }
}
```

**Filtering & Search**:
- Category filter: "classic_control", "box2d", "toy_text", "mujoco"
- Tags filter: "discrete", "continuous", "easy", "hard"
- Difficulty filter: "Easy", "Medium", "Hard"
- Full-text search on name and description

### 1.8 FrameCache (frame_cache.py)

**Purpose**: LRU cache for efficient demo frame storage and retrieval

**Features**:
```python
FrameCache (Singleton):
    - max_frames_per_session: 1000 (default)
    - max_sessions: 10 (default)
    - LRU eviction: Removes oldest sessions when limit exceeded
    
    Methods:
    - add_frame(session_id, step, frame_data, metadata)
    - get_frame(session_id, step) -> CachedFrame
    - get_nearest_frame(session_id, step) -> (actual_step, CachedFrame)
    - get_frame_range(session_id, start_step, end_step)
    - clear_session(session_id)

CachedFrame:
    - frame_data: str  # Base64 JPEG
    - episode: int
    - step: int
    - reward: float
    - total_reward: float
    - done: bool
```

**Use Cases**:
- Timeline scrubbing in demo playback
- Seek to specific steps in episode
- Pre-loading frames for explainable AI

### 1.9 Custom Reward Wrapper (custom_reward_wrapper.py, reward_policy_manager.py)

**Purpose**: Apply custom reward functions during training

**Reward Policy Structure**:
```python
RewardRule:
    - condition: str  # e.g., "cart_position > 0"
    - threshold: float
    - reward: float  # Reward to apply when condition met

RewardPolicy:
    - id: str
    - name: str
    - environment_id: str
    - rules: List[RewardRule]
    - description: str
    - is_template: bool
```

**Example**: CartPole Custom Reward
```python
# Instead of +1 per timestep, reward based on pole stability
rules = [
    {
        "condition": "pole_angle < 0.1",
        "reward": 1.0  # Small angle = good
    },
    {
        "condition": "abs(cart_position) < 1.0",
        "reward": 0.5  # Centered = also good
    }
]
```

**Integration**:
- Applied during training via CustomRewardWrapper
- Persisted to JSON files in `reward_policies/`
- Loadable via WebSocket command `load_reward_policy`

### 1.10 WebSocket Message Protocol

**Format**:
```json
{
  "type": "message_type",
  "timestamp": "2024-10-29T12:00:00Z",
  "data": {
    "session_id": "sessionid-1729785600000-abc123def",
    // ... additional fields
  }
}
```

**Key Message Types** (with data structure):

**Training Messages**:
- `training_update`: Sent at each episode
  ```json
  {
    "episode": 10,
    "total_episodes": 100,
    "current_reward": 195.0,
    "average_reward": 150.5,
    "best_reward": 200.0,
    "loss": 0.45,
    "epsilon": 0.1,
    "progress_percentage": 10,
    "elapsed_time_seconds": 120,
    "estimated_time_remaining_seconds": 1080
  }
  ```

- `training_complete`: Final metrics
  ```json
  {
    "final_metrics": {
      "episodes_completed": 100,
      "average_reward": 180.5,
      "best_reward": 200.0
    }
  }
  ```

**Demo Messages**:
- `demo_frame`: Video frame during playback
  ```json
  {
    "episode": 1,
    "step": 25,
    "reward": 1.0,
    "total_reward": 25.0,
    "frame": "data:image/jpeg;base64,..."
  }
  ```

**Explainable AI Messages**:
- `explainable_episode_data`: Full episode with explanations
  ```json
  {
    "episode_data": {
      "episode_id": 45,
      "total_steps": 200,
      "total_reward": 200.0,
      "steps": [
        {
          "step": 1,
          "observation": {cartPos: 0.0, cartVel: 0.1, ...},
          "action": 1,
          "reward": 1.0,
          "explanation": {...},
          "frame": "data:image/jpeg;base64,..."
        }
      ]
    }
  }
  ```

### 1.11 Job Queue System (job_queue_manager.py, job_models.py)

**Purpose**: Queue management for multiple training jobs

**Key Components**:
```python
Job:
    - id: str
    - name: str
    - sessionId: str
    - environment: str
    - algorithm: str
    - episodes: int
    - status: JobStatus  # queued, running, paused, completed, failed
    - priority: JobPriority  # low, normal, high

JobQueueManager:
    - max_concurrent: int
    - active_jobs: Dict[job_id] -> Job
    - job_queue: Deque[Job]  # Ordered queue
    - redis_conn: Redis  # For persistence
    
    Methods:
    - create_job(request)
    - start_job(job_id)
    - pause_job(job_id)
    - resume_job(job_id)
    - list_jobs(status_filter)
    - reorder_jobs(new_order)
    - clear_completed_jobs()
```

**Job States**:
```
queued -> running -> (paused -> running) -> completed/failed
```

---

## PART 2: FRONTEND ARCHITECTURE (rl-playhouse)

### 2.1 Project Structure

```
/Users/preetham/Projects/Project-RL/rl-playhouse/src/
├── App.tsx                          # Main routing component
├── main.tsx                         # React entry point
├── pages/
│   ├── Dashboard.tsx                # Primary training interface (640x480 canvas)
│   ├── EnvironmentSelection.tsx     # Environment picker with filtering
│   ├── AlgorithmSelection.tsx       # Algorithm picker with compatibility
│   ├── ExplainableRL.tsx            # AI decision analysis page
│   ├── RewardPolicyEditor.tsx       # Custom reward function designer
│   ├── ExperimentQueue.tsx          # Job queue visualization
│   ├── Landing.tsx                  # Home page
│   └── [Others]                     # Customization, HPO, Playground
├── context/
│   ├── WebSocketContext.tsx         # WebSocket connection & session management
│   └── TrainingContext.tsx          # Training state & metrics
├── components/
│   ├── ui/                          # shadcn/ui components
│   ├── PerformanceCharts.tsx        # Real-time metrics visualization
│   ├── VideoPlayer.tsx              # Canvas-based video rendering
│   ├── ExplainableVideoPlayer.tsx   # Video player for XRL page
│   ├── TimelineScrubber.tsx         # Timeline slider for episode scrubbing
│   ├── EpisodeControls.tsx          # Episode selection controls
│   └── [Others]                     # Additional components
├── hooks/
│   ├── use-toast.ts
│   └── [Custom hooks]
├── config/
│   ├── environment-algorithm-compatibility.json
│   └── algorithm-config.json
├── types/
│   ├── websocket.ts                 # WebSocket message types
│   ├── playground.ts
│   ├── job.ts
│   └── [Others]
├── utils/
│   ├── algorithmConfig.ts
│   └── [Utility functions]
└── lib/
    └── utils.ts
```

### 2.2 Global State Management

#### WebSocketContext (src/context/WebSocketContext.tsx)

**Purpose**: Manages WebSocket connection and session lifecycle

**Connection Flow**:
```
1. getOrCreateSessionId()
   - Checks localStorage for existing session
   - Migrates old format (session-*) to new (sessionid-{time}-{uuid})
   - Creates new if missing
   
2. Connect to ws://localhost:8000/ws
   - Sets isConnecting = true
   - Creates WebSocket instance
   
3. On open:
   - Send "initialize_session" message
   - Set isConnected = true
   - Reset reconnection counters
   - Show toast notification
   
4. Message handling:
   - Parse incoming message
   - Dispatch to registered callbacks
   - Handle special session_initialized message
   
5. Reconnection logic:
   - Exponential backoff: 1s -> 1.5s -> 2.25s ... -> 30s max
   - Max 10 attempts
   - Auto-reconnect on connection failure
```

**API**:
```typescript
interface WebSocketContextType {
  connectionState: ConnectionState;  // {isConnected, isConnecting, error}
  sessionId: string;
  sendMessage: (message: OutgoingWebSocketMessage) => boolean;
  onMessage: (callback: (message: WebSocketMessage) => void) => void;
  offMessage: (callback: (message: WebSocketMessage) => void) => void;
  connect: () => void;
  disconnect: () => void;
  forceReconnect: () => void;
  clearSession: () => void;
}
```

**Session ID Format**: `sessionid-{epochTime}-{randomString9}`

**Message Callback System**:
- Multiple subscribers can register callbacks
- All callbacks notified on each message
- Cleanup via offMessage()

#### TrainingContext (src/context/TrainingContext.tsx)

**Purpose**: Manages training state, metrics, and selections

**State Structure**:
```typescript
TrainingState {
  isTraining: boolean;
  isPaused: boolean;
  sessionId: string | null;
  selectedEnvironment: string;      // e.g., "CartPole-v1"
  selectedAlgorithm: string;         // e.g., "DQN"
  
  metrics: TrainingMetrics {
    episode: number;
    reward: number;
    successRate: number;
    loss: number;
    episodeRewards: number[];
    bestEpisode: number;
    bestReward: number;
    losses: number[];
    epsilonValues: number[];
    episodeLengths: number[];
    cumulativeRewards: number[];
    movingAverages: number[];
    episodesPerSecondCurrent: number;
    episodesPerSecondAverage: number;
    estimatedTimeRemaining: number;
  }
  
  demo: DemoState {
    isDemoActive: boolean;
    isPaused: boolean;
    selectedEpisode: 'best' | 'worst' | 'latest' | 'random' | number;
    currentEpisode: number;
    currentStep: number;
    totalSteps: number;
    speed: number;
    progress: number;
    isBuffering: boolean;
  }
}
```

**Persistence**:
- Stores to localStorage with key "rl-playground-training-state"
- Excludes active states (isTraining always false on reload)
- Environment migration: LunarLander-v2 -> LunarLander-v3

**Auto-selection**:
- When environment selected, auto-picks compatible algorithm
- Uses environment-algorithm-compatibility.json config
- Recommends best algorithm for chosen environment

**API Methods**:
```typescript
startTraining: () => void;
pauseTraining: () => void;
resumeTraining: () => void;
stopTraining: () => void;
resetTraining: () => void;
updateMetrics: (partial: Partial<TrainingMetrics>) => void;
selectEnvironment: (env: string) => void;
selectAlgorithm: (algo: string) => void;
setSessionId: (id: string | null) => void;
startDemo: (episodeSelection?: 'best' | 'latest' | 'random' | number) => void;
pauseDemo: () => void;
resumeDemo: () => void;
stopDemo: () => void;
setDemoSpeed: (speed: number) => void;
updateDemoProgress: (step: number, totalSteps: number, episode: number) => void;
```

### 2.3 Routing (App.tsx)

**Route Structure**:
```typescript
/                                   -> Landing
/dashboard                          -> Dashboard (primary interface)
/environments                       -> EnvironmentSelection
/algorithms                         -> AlgorithmSelection
/reward-policy                      -> RewardPolicyEditor
/explainable-rl?session_id=...     -> ExplainableRL
/environment-customization          -> EnvironmentCustomization
/experiment-queue                   -> ExperimentQueue
/hyperparameter-optimization        -> HyperparameterOptimization
/playground                         -> Playground
/playground/sandbox/:agentId        -> PlaygroundSandbox
/playground/challenge/create        -> ChallengeBuilder
/playground/challenge/:challengeId  -> ChallengeLeaderboard
*                                   -> NotFound
```

**Provider Hierarchy**:
```
QueryClientProvider (React Query)
├── TooltipProvider
│   └── WebSocketProvider
│       └── TrainingProvider
│           └── BrowserRouter (routing)
```

### 2.4 Dashboard Page (src/pages/Dashboard.tsx)

**Purpose**: Primary interface for training control and visualization

**Key Features**:

1. **Canvas-based Video Rendering**:
   - 640x480 canvas
   - Displays demo frames as base64 JPEG images
   - Auto-scaling to maintain aspect ratio
   - Clears and updates on each frame

2. **Training Controls**:
   - Play/Pause/Stop buttons
   - Speed slider (0.5x - 2.0x)
   - Episode counter
   - Progress bar

3. **Metrics Display**:
   - Real-time episode/reward tracking
   - Episodes per second (current & average)
   - Estimated time remaining (ETA)
   - Best reward achieved
   - Average reward over window

4. **Model Management**:
   - Save model to ZIP package
   - Load model from ZIP file
   - Continue training from checkpoint

5. **Navigation**:
   - "Analyze Model" button -> navigates to `/explainable-rl?session_id=...`
   - Environment/Algorithm selection links
   - Reward policy editor link

6. **State Management**:
   - Uses TrainingContext hooks:
     - `startTraining()`: Begin new training
     - `pauseTraining()` / `resumeTraining()`: Pause control
     - `stopTraining()`: Terminate
     - `updateMetrics()`: Update on training_update message
   - Uses WebSocketContext:
     - `sendMessage()`: Send training commands
     - `onMessage()` / `offMessage()`: Listen for updates

**Message Flow**:
```
Dashboard → sendMessage("start_training") 
  → Backend: create session, start training
  → Backend: send "training_start_success"
  → WebSocket callback updates TrainingContext
  → Dashboard renders updated metrics
  
  → Backend: training_update every episode
  → WebSocket callback updates TrainingContext.metrics
  → PerformanceCharts re-render with new data
  
  → Backend: training_complete
  → Dashboard shows "Training Complete"
  → Can now run demo or navigate to ExplainableRL
```

**Component Composition**:
```
Dashboard
├── Canvas (video rendering)
├── PerformanceCharts (metrics visualization)
├── VideoPlayer (playback controls)
├── EpisodeControls (demo controls)
├── Model management section
└── Navigation buttons
```

### 2.5 ExplainableRL Page (src/pages/ExplainableRL.tsx)

**Purpose**: AI decision analysis - understand why agent took specific actions

**Key Features**:

1. **Session-based Navigation**:
   - Requires `?session_id=` query parameter
   - Fetches session status on mount
   - Shows error if no session_id provided

2. **Episode Selection**:
   - Best: Highest episode reward
   - Worst: Lowest episode reward
   - Latest: Most recent episode
   - Random: Randomly selected episode
   - Custom: Specific episode number

3. **Step-by-step Analysis**:
   - Timeline slider to navigate steps
   - Current step displays:
     - Observation values with metadata
     - Chosen action with name
     - Reward received
     - Algorithm-specific explanation
     - Rendered frame

4. **Observation Space Display**:
   - Dynamic based on environment config
   - Shows observation names, ranges, units, meanings
   - Auto-scaling progress bars for continuous observations

5. **Action Explanations** (Algorithm-specific):
   
   **DQN**:
   ```
   Chosen Action: 1 (Push cart right)
   Confidence: 85%
   
   Top 3 Actions:
   1. Push cart right: Q=2.34 (85%)
   2. Push cart left: Q=1.12 (14%)
   3. Wait: Q=0.05 (1%)
   
   Reasoning: Strong Q-value indicates confident action...
   ```
   
   **PPO/A2C**:
   ```
   Chosen Action: 1 (Move forward)
   Confidence: 72%
   
   Top 3 Actions:
   1. Move forward: P=72%
   2. Move backward: P=20%
   3. Stay: P=8%
   
   Reasoning: Policy network strongly favors forward action...
   ```

6. **Visualization**:
   - Confidence heatmap
   - Reasoning text box
   - Frame rendering on canvas
   - Optional reasoning display toggle

**WebSocket Integration**:
```
ExplainableRL → sendMessage("get_explainable_episode_data")
  → Backend: get_explainable_episode_data handler
  → Backend: replay_episode_with_explanations()
  → Backend: send "explainable_episode_data" message
  → ExplainableRL: receives full episode data
  → Components render observations, explanations, frames

When user navigates to specific step:
  → sendMessage("get_step_frame")
  → Backend: retrieves or renders frame
  → send "step_frame" message
  → Canvas updates with new frame
```

**Data Flow**:
```
1. Mount: Check session_id in URL
2. Fetch: Request explainable episode data
3. Display: Render current step (usually step 1)
4. Timeline: User scrubs to different step
5. Update: Render frame and explanation for that step
6. Loop: User can change episode selection and repeat
```

### 2.6 Components

#### PerformanceCharts (src/components/PerformanceCharts.tsx)

**Purpose**: Real-time visualization of training metrics

**Chart Types**:
1. **Episode Rewards**: Line chart of reward per episode
2. **Average Reward**: Moving average with confidence band
3. **Episode Lengths**: Bar chart of episode durations
4. **Loss Over Time**: Algorithm loss trajectory
5. **Epsilon Decay**: Exploration parameter over time (DQN)
6. **Custom Metrics**: Algorithm-specific metrics

**Props**:
```typescript
interface PerformanceChartsProps {
  data: TrainingMetrics;
  algorithmName: string;
}
```

**Rendering**:
- Uses Recharts for visualization
- Updates dynamically as metrics arrive
- Multiple tabs for different chart types

#### VideoPlayer (src/components/VideoPlayer.tsx)

**Purpose**: Canvas-based video playback

**Features**:
- Play/Pause/Stop controls
- Frame-by-frame navigation
- Speed adjustment (0.5x - 2.0x)
- Frame counter and duration

#### ExplainableVideoPlayer (src/components/ExplainableVideoPlayer.tsx)

**Purpose**: Video player for XRL page with frame overlay

**Features**:
- Displays explanation text on frame
- Step indicator
- Reward display
- Frame scaling and positioning

#### TimelineScrubber (src/components/TimelineScrubber.tsx)

**Purpose**: Interactive slider for step navigation

**Features**:
- Scrub through episode steps
- Tooltip showing current step
- Keyboard navigation (left/right arrows)
- Smooth interaction

#### EpisodeControls (src/components/EpisodeControls.tsx)

**Purpose**: Episode selection and playback controls

**Controls**:
- Episode selection dropdown (best/worst/latest/custom)
- Play/Pause button
- Show reasoning toggle
- Auto-sync toggle
- Playback speed selector

### 2.7 Configuration System

#### environment-algorithm-compatibility.json

**Structure**:
```json
{
  "environments": {
    "CartPole-v1": {
      "name": "CartPole",
      "category": "classic_control",
      "difficulty": "Easy",
      "actionSpace": {...},
      "observationSpace": {...},
      "algorithms": {
        "DQN": {
          "compatible": true,
          "recommended": true,
          "reason": "Discrete action space, well-suited for DQN..."
        },
        "PPO": {...},
        "SAC": {"compatible": false, "reason": "Requires continuous action space"}
      }
    }
  },
  
  "algorithms": {
    "DQN": {
      "name": "Deep Q-Network",
      "category": "value_based",
      "actionSpaceTypes": ["discrete"],
      "bestFor": ["Discrete action spaces", "Sample efficiency"],
      "hyperparameters": {
        "learning_rate": {type: "float", min: 1e-5, max: 1e-2},
        "batch_size": {type: "int", min: 16, max: 256}
      }
    }
  }
}
```

**Use Cases**:
- Auto-selection of compatible algorithms
- Filtering unavailable algorithm options
- Hyperparameter validation
- UI hints and tooltips

#### algorithm-config.json

**Contains**:
- Default hyperparameters per algorithm
- Algorithm descriptions
- Parameter ranges and constraints

### 2.8 WebSocket Message Types (src/types/websocket.ts)

**Complete Type Hierarchy**:
```typescript
BaseWebSocketMessage {
  type: string;
  timestamp: string;
  data: any;
}

// Incoming messages (from backend)
TrainingStartSuccessMessage
TrainingUpdateMessage
TrainingCompleteMessage
TrainingStoppedMessage
TrainingPausedMessage / TrainingResumedMessage
DemoStartedMessage
DemoFrameMessage
DemoCompletedMessage
DemoPausedMessage / DemoResumedMessage
DemoSpeedChangedMessage
DemoStoppedMessage
JobCreatedMessage
JobsListMessage
JobUpdatedMessage
QueueStatsMessage
... + 20+ other message types

// Sent by WebSocketContext wrapper
OutgoingWebSocketMessage {
  type: string;
  data: {
    session_id: string;  // Auto-added by sendMessage()
    ... additional fields
  }
}
```

---

## PART 3: INTEGRATION POINTS

### 3.1 WebSocket Message Exchange

**Training Flow**:
```
Frontend → Start Training
  sendMessage({
    type: "start_training",
    data: {
      session_id: "sessionid-...",
      environment_id: "CartPole-v1",
      algorithm_name: "DQN",
      hyperparameters: {...},
      total_timesteps: 50000,
      max_episodes: 100
    }
  })

Backend → Create Session & Start Training
  rl_manager.create_session(...)
  rl_manager.start_training(...)
  send "training_start_success"

Backend → Training Progress (every episode)
  WebSocketCallback sends "training_update"
  {
    episode: 5,
    current_reward: 150.0,
    average_reward: 120.5,
    best_reward: 180.0,
    loss: 0.45,
    epsilon: 0.08,
    elapsed_time_seconds: 45,
    estimated_time_remaining_seconds: 135
  }

Frontend → Receive Update
  onMessage handler receives "training_update"
  updateMetrics() updates TrainingContext
  PerformanceCharts re-render
  Dashboard shows live metrics

Backend → Training Complete
  send "training_complete"
  {
    final_metrics: {
      episodes_completed: 100,
      average_reward: 165.0,
      best_reward: 195.0
    }
  }

Frontend → Show Completion
  Dashboard shows "Training Complete"
  Enable "Run Demo" and "Analyze Model" buttons
```

### 3.2 Demo Playback Flow

```
Frontend → Start Demo
  sendMessage({
    type: "run_demo",
    data: {
      session_id: "sessionid-...",
      episodes: 3,
      fps: 10.0,
      episode_selection: "best"
    }
  })

Backend → Prepare Demo
  Get trained model
  Select episode (best/worst/latest)
  Set up rendering

Backend → Playback Loop
  For each step:
    Render environment frame
    Encode as base64 JPEG
    Send "demo_frame" message
    {
      episode: 1,
      step: 25,
      reward: 1.0,
      total_reward: 25.0,
      frame: "data:image/jpeg;base64,..."
    }

Frontend → Render Frames
  onMessage("demo_frame")
  Load image from base64
  Draw on canvas
  Update step counter
  Frame cached in FrameCache for seeking
```

### 3.3 Explainable AI Flow

```
Frontend (Dashboard) → Navigate to ExplainableRL
  Link: `/explainable-rl?session_id=sessionid-...`

Frontend (ExplainableRL) → Mount
  Check URL for session_id
  Send "get_explainable_episode_data" message
  {
    session_id: "sessionid-...",
    episode_selection: "best"
  }

Backend → Generate Episode Data
  replay_episode_with_explanations()
    - Get trained model
    - Get stored best trajectory
    - For each step:
      - Generate algorithm-specific explanation
      - Render frame
      - Encode to base64
  Send "explainable_episode_data" message
  {
    episode_data: {
      episode_id: 45,
      total_steps: 200,
      total_reward: 195.0,
      steps: [
        {
          step: 1,
          observation: {cartPos: 0.0, cartVel: 0.1, ...},
          action: 1,
          reward: 1.0,
          explanation: {
            algorithm: "DQN",
            chosen_action: 1,
            confidence_score: 0.85,
            top_3_actions: [...],
            reasoning: "..."
          },
          frame: "data:image/jpeg;base64,..."
        },
        // ... more steps
      ],
      observation_space: {...},
      action_space: {...}
    }
  }

Frontend → Render Episode
  Extract step 1 data
  Display observation values with metadata
  Show chosen action and explanation
  Render frame on canvas
  Display reasoning text

Frontend → User Scrubs Timeline
  User moves slider to step 100
  
  If frame cached:
    Display cached frame immediately
  Else:
    Send "get_step_frame" message
    {
      session_id: "sessionid-...",
      episode_id: 45,
      step: 100
    }
    
    Backend → Render Frame
      Retrieve frame from cache or render
      Send "step_frame" message
    
    Frontend → Display Frame
      Update canvas with new frame
```

### 3.4 Data Model Alignment

**Observation/Action Space Metadata**:

Backend sends via configs:
```json
observation_space: {
  type: "Box",
  shape: [4],
  observations: [
    {
      index: 0,
      name: "Cart Position",
      range: "(-4.8, 4.8)",
      unit: "meters"
    }
  ]
}
```

Frontend uses to:
- Display observation names
- Show units and ranges
- Create progress bars with appropriate scales
- Provide educational context

**Explanation Data Format**:

Backend generates:
```python
{
  "algorithm": "DQN",
  "chosen_action": 1,
  "chosen_action_name": "Push cart right",
  "confidence_score": 0.85,
  "top_3_actions": [
    {
      "rank": 1,
      "action": 1,
      "action_name": "Push cart right",
      "q_value": 2.34,
      "confidence": 0.85,
      "percentage": 85
    }
  ],
  "reasoning": "...",
  "all_values": [1.12, 2.34],
  "confidence_heatmap": [[...]]
}
```

Frontend renders:
- Explanation text
- Confidence score visualization
- Action ranking table
- Heatmap visualization

---

## PART 4: KEY DATA STRUCTURES

### 4.1 Backend Training Data

**TrainingSession** (rl_manager.py):
```python
session_id: str
environment_id: str
algorithm_name: str
state: TrainingState  # IDLE, TRAINING, PAUSED, etc.
current_timestep: int
total_timesteps: int
max_episodes: int
hyperparameters: Dict[str, Any]
reward_policy_id: Optional[str]
error_message: Optional[str]
performance_tracker: Optional[PerformanceTracker]
```

**EpisodeData** (algorithm_manager.py):
```python
episode: int
reward: float
length: int
timestamp: float
```

**SessionTrainingData** (algorithm_manager.py):
```python
session_id: str
episode_data: List[EpisodeData]
best_episode: int
best_reward: float
total_episodes: int
average_reward: float
```

**ComprehensiveTrainingMetrics** (training_data_structures.py):
```python
episode: int
reward: float
loss: float
epsilon: float
gradient_norm: float
action_taken: int | np.ndarray
observations: Dict
episode_length: int
cumulative_reward: float
average_reward: float
moving_average: float
confidence_scores: Dict  # For policy-based algorithms
q_values: np.ndarray  # For DQN
policy_loss: float
value_loss: float
entropy: float
```

**Trajectory** (WebSocketCallback):
```python
{
  'episode_id': int,
  'total_reward': float,
  'total_steps': int,
  'steps': [
    {
      'observation': np.ndarray,
      'action': int | np.ndarray,
      'reward': float,
      'next_observation': np.ndarray,
      'done': bool,
      'info': Dict
    }
  ]
}
```

### 4.2 Frontend Training State

**TrainingMetrics** (TrainingContext):
```typescript
episode: number
reward: number
successRate: number
loss: number
trainingTime: number
isComplete: boolean
episodeRewards: number[]  // All episode rewards
bestEpisode: number
bestReward: number
losses: number[]
epsilonValues: number[]
episodeLengths: number[]
cumulativeRewards: number[]
movingAverages: number[]
episodesPerSecondCurrent: number
episodesPerSecondAverage: number
estimatedTimeRemaining: number  // In seconds
```

**DemoState** (TrainingContext):
```typescript
isDemoActive: boolean
isPaused: boolean
selectedEpisode: 'best' | 'worst' | 'latest' | 'random' | number
currentEpisode: number
currentStep: number
totalSteps: number
speed: number  // Multiplier: 0.5x to 2.0x
progress: number  // 0-100 percentage
isBuffering: boolean
```

**EpisodeData** (ExplainableRL page):
```typescript
episode_id: number
total_steps: number
total_reward: number
steps: TimelineStep[]
observation_space: ObservationSpaceConfig
action_space: ActionSpaceConfig
```

**TimelineStep** (ExplainableRL page):
```typescript
step: number
observation: { [key: string]: number }
action: number | number[]
reward: number
explanation?: ExplanationData
frame?: string  // Base64 JPEG
```

---

## PART 5: CURRENT LIMITATIONS & DESIGN NOTES

### 5.1 Single-Agent Training

**Current Design**:
- System designed for single RL agent training
- Only one active training session at a time (or multiple parallel via job queue)
- Each session has one environment instance
- Each session has one algorithm instance

**Not Supported**:
- Multi-agent training
- Self-play
- Population-based training

### 5.2 Environment State Management

**Challenge**: MuJoCo environments have limited state-setting
- Can't easily reset to arbitrary state for frame generation
- Trajectories must store observations (not state)
- Frame generation requires full episode replay

**Solution**: Store observations during training
- At each step, save observation to trajectory
- Use stored observations to render frames
- Trade-off: More memory but faster frame generation

### 5.3 Concurrent Training Limits

**Default**: `MAX_CONCURRENT_SESSIONS = 4`
- Prevents resource exhaustion
- Can be adjusted via config
- ThreadPoolExecutor with fixed worker count

### 5.4 Frame Cache Limits

**Default**: 1000 frames per session, 10 sessions max
- LRU eviction when limits exceeded
- Prevents unbounded memory growth
- Older sessions evicted first

### 5.5 WebSocket Reconnection

**Strategy**: Exponential backoff with max retries
- Initial delay: 1 second
- Backoff multiplier: 1.5x
- Max delay: 30 seconds
- Max attempts: 10
- Graceful degradation when offline

### 5.6 Configuration Versioning

**Current**: No version tracking for configs
- JSON files loaded at startup
- Changes require server restart
- No migration system for config updates

---

## PART 6: API ENDPOINTS SUMMARY

### REST Endpoints (main.py)

**Health & Status**:
- GET `/health` - Health check
- GET `/api/health` - Alternative health check

**Environments & Algorithms** (via WebSocket preferred):
- GET `/environments` - List all environments
- GET `/algorithms` - List all algorithms

**Models**:
- GET `/models` - List saved models

**Sessions**:
- GET `/sessions` - List all sessions
- GET `/sessions/{session_id}/status` - Get session status

**Explainable RL** (Mock data, real data via WebSocket):
- GET `/xrl/episodes?count=5&total_steps=500` - List episodes
- GET `/xrl/episodes/{episode_id}` - Get full episode
- GET `/xrl/episodes/{episode_id}/steps/{step}` - Get step

**Job Queue REST API**:
- POST `/api/jobs` - Create job
- GET `/api/jobs` - List jobs
- GET `/api/jobs/{job_id}` - Get job
- PATCH `/api/jobs/{job_id}` - Update job (pause/resume/stop)
- DELETE `/api/jobs/{job_id}` - Delete job
- POST `/api/jobs/reorder` - Reorder queue
- POST `/api/jobs/clear-completed` - Clear completed jobs
- GET `/api/queue/stats` - Queue statistics
- POST `/api/queue/max-concurrent` - Update max concurrent
- GET `/api/jobs/{job_id}/history` - Job history

### WebSocket Commands (40+ message types)

**See main.py message_handlers dict for complete list**

---

## PART 7: RECOMMENDED INTEGRATION IMPROVEMENTS

### For Multi-Agent Training:
1. Create `multi_agent_manager.py` parallel to rl_manager.py
2. Support multiple agents per session
3. Coordinate observations from shared environment
4. Track metrics per agent
5. Generate explanations per agent action

### For Continuous Learning:
1. Implement checkpointing system
2. Resume from exact step, not just episode
3. Version control for models and configs
4. Training continuation with metric history

### For Advanced Explainability:
1. Add attention mechanism visualization
2. Feature importance analysis
3. Policy gradient tracing
4. State value estimates
5. Counterfactual analysis (what if different action?)

---

## PART 8: REWARD FORGE ARCHITECTURE (Goal → Reward → Policy)

### 8.1 Subsystem Overview

Reward Forge is an autonomous reward engineering loop that converts natural-language behavior goals into validated, high-performing reinforcement learning policies while diagnosing reward-hacking failure modes and evaluating against baselines with 95% bootstrap confidence intervals.

```
                         ┌──────────────────────────── frontend ─────────────────────────────┐
                         │ /forge  GoalComposer → ContractReview                               │
                         │ /forge/:id  CandidateGrid · ReflectionFeed · EvolutionTree · Report │
                         └───────▲───────────────────────────────▲─────────────────────────────┘
                                 │ REST /api/forge/*             │ WS  forge_* events
┌────────────────────────────────┴───────────────────────────────┴──────────────── backend ──┐
│ app/api/forge.py ──► forge/orchestrator.py (asyncio task per active forge, resumable)       │
│                         │        │                │                    │                     │
│                         ▼        ▼                ▼                    ▼                     │
│              forge/designer.py  forge/validator.py  jobs/queue_manager  forge/diagnostics.py  │
│              (LLM: contract,    (parse + dry-run    (RQ workers train   (fitness, hacking     │
│               candidates,        every formula)      with reward_policy) signals, VLM judge)  │
│               reflection)                                   │                                │
│                    │                                        ▼                                │
│              forge/llm.py ──► Claude API          policy_loop/evaluator (generic path)       │
│              (provider: anthropic | fake)                                                    │
│ database/forge_store.py (SQLite)   rewards/* (policies, wrapper)   lineage_store, policy_store│
└──────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 8.2 Component Breakdown

1. **`forge/designer.py` & `forge/prompts.py`**:
   - Compiles natural-language goals into explicit `GoalContractDraft` containing fixed objective fitness functions, ambiguity analysis, and initial candidate reward formulations.
   - Generates multi-term reward candidates expressed in a safe domain-specific AST grammar.
   - Synthesizes generation reflections and structured candidate mutations across generations.

2. **`forge/validator.py`**:
   - **Static AST Validation**: Whitelist AST parsing preventing arbitrary Python code execution; ensures term expressions only access observation indices `obs[i]`, action indices `action[i]`, discovered environment scalars `info["key"]`, and step index `t`.
   - **Dynamic Dry-Run Isolation**: Executes 100-step random-policy rollouts in isolated worker subprocesses (`ProcessPoolExecutor`) to catch runtime syntax errors, NaN/Inf divergence, and scale explosions before scheduling compute.
   - Automated repair loop invoking `designer.repair()` when errors occur.

3. **`forge/diagnostics.py` & `forge/judge.py`**:
   - Automated reward-hacking detector evaluating 6 failure modes:
     - `reward_fitness_divergence`: Spearman correlation between shaped reward and objective fitness < -0.3.
     - `single_term_dominance`: One reward component constitutes >= 90% of total episodic return.
     - `early_termination_exploit`: Truncating/falling immediately to avoid negative step penalties.
     - `stalling`: Hovering or idling to avoid termination without progressing toward goal.
     - `jitter`: Excessive continuous action oscillation / sign-flip rate (> 0.45).
     - `vlm_misaligned`: Multimodal visual judge analysis of keyframes disagrees with fitness metric.
   - Flagged candidates are disqualified from winning regardless of numerical score.

4. **`forge/orchestrator.py` & `database/forge_store.py`**:
   - Orchestrates multi-generation lifecycle: drafting, validation, parallel RQ training, post-training evaluation, reflection, and multi-seed baseline comparison.
   - Fully persistent and crash-resilient via SQLite (`backend/database/forge.db`), supporting state reconciliation on startup (`resume_all`).
   - Broadcasts real-time WebSocket notifications (`forge_updated`, `forge_candidate_updated`, `forge_reflection`).

---

## Summary

The RL Studio system provides a complete, production-ready platform for RL experimentation with:

- **Reward Forge**: Autonomous natural-language goal-to-policy engine with sandboxed DSL, reward-hacking diagnostics, and multi-seed statistical validation
- **Backend**: Robust Python/FastAPI server with 6 algorithms, 20+ environments, RQ job queuing, and WebSocket real-time events
- **Frontend**: Modern React SPA with 4-item focused navigation (Forge, Experiments, Policies, Lab), live evolution trees, and statistical reports
- **Showcase Player**: Interactive replay engine enabling zero-backend portfolio demonstration of real recorded runs
- **Explainability**: Step-by-step decision analysis with algorithm-specific insights
- **Scientific Rigor**: 95% bootstrap confidence intervals for all treatment comparisons

