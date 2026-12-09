from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field, ConfigDict, field_validator


class Milestone(BaseModel):
    """One ordered step of the task, a per-step 0/1 expression (``> 0`` = reached). Diagnostic only, never fitness."""
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{1,31}$")
    description: str = Field(max_length=200)
    expression: str = Field(max_length=400)


class ExploitCheck(BaseModel):
    """A per-step 0/1 expression for a known shortcut; a candidate whose episodes hit it in more than ``max_rate`` of
    the cases gets a high-severity flag (so it is never a finalist)."""
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{1,31}$")
    description: str = Field(max_length=200)
    expression: str = Field(max_length=400)
    max_rate: float = Field(default=0.2, ge=0.0, le=1.0)


def _unique_names(items: Optional[list], what: str) -> Optional[list]:
    names = [i.name for i in items or []]
    if len(set(names)) != len(names):
        raise ValueError(f"{what} names must be unique")
    return items


class FitnessSpec(BaseModel):
    """How goal achievement is measured. FIXED for the whole forge."""
    description: str
    per_step_expression: str
    aggregate: Literal["mean", "max", "min", "sum", "final"]
    direction: Literal["maximize", "minimize"] = "maximize"
    success_threshold: Optional[float] = None
    # Value assigned to every step after an early termination when fitness is scored over the full horizon
    # (GPU envs). None -> the worker uses min(worst value observed, 0).
    termination_value: Optional[float] = None
    # Optional graded per-step "how close to the goal" in [0, 1] (GPU envs). Only breaks ties between candidates with
    # the same fitness (e.g. all 0) in successive halving; never counts as fitness.
    progress_expression: Optional[str] = None
    # Ordered task steps ("funnel"): how far each rollout got, the search signal while the final fitness is still 0.
    milestones: Optional[List[Milestone]] = Field(default=None, max_length=8)
    # Known shortcuts to flag (rate of episodes hitting them above max_rate -> high-severity flag).
    exploit_checks: Optional[List[ExploitCheck]] = Field(default=None, max_length=8)

    @field_validator("milestones")
    @classmethod
    def _ms_unique(cls, v):
        return _unique_names(v, "milestone")

    @field_validator("exploit_checks")
    @classmethod
    def _xc_unique(cls, v):
        return _unique_names(v, "exploit check")


class RewardTerm(BaseModel):
    """A single shaped reward term."""
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{1,31}$")
    expression: str = Field(max_length=400)
    weight: float = Field(ge=-1000, le=1000)
    intent: str = Field(default="", max_length=200)


class RewardCandidateDraft(BaseModel):
    """Candidate draft produced by the LLM."""
    label: str = Field(max_length=40)
    strategy: str = Field(max_length=300)
    base_reward_mode: Literal["replace", "add"] = "replace"
    terms: List[RewardTerm] = Field(min_length=1, max_length=6)
    parent_candidate_id: Optional[str] = None


def _check_range(v: Optional[List[float]], name: str, lo_min: float, hi_max: float) -> Optional[List[float]]:
    if v is None:
        return v
    if len(v) != 2:
        raise ValueError(f"{name} must be [low, high]")
    lo, hi = float(v[0]), float(v[1])
    if not (lo_min <= lo <= hi <= hi_max):
        raise ValueError(f"{name} must satisfy {lo_min} <= low <= high <= {hi_max} (got [{lo}, {hi}])")
    return [lo, hi]


class PushSpec(BaseModel):
    """Random velocity pushes applied to the base during training (Playground ``push_config``)."""
    magnitude_range: List[float] = Field(description="Horizontal base velocity impulse in m/s, U(low, high)")
    interval_range_s: List[float] = Field(default_factory=lambda: [5.0, 10.0],
                                          description="Seconds between pushes, U(low, high), per episode")

    @field_validator("magnitude_range")
    @classmethod
    def _mag(cls, v):
        return _check_range(v, "push.magnitude_range", 0.0, 5.0)

    @field_validator("interval_range_s")
    @classmethod
    def _interval(cls, v):
        return _check_range(v, "push.interval_range_s", 0.5, 60.0)


class DomainRandomizationSpec(BaseModel):
    """Optional domain randomisation for GPU (mjx) forges. Every field is optional; None leaves it nominal.

    Only the MuJoCo Playground locomotion families that ship a domain randomizer (Go1, G1, Berkeley Humanoid, T1)
    support friction / mass_scale, and only envs with a ``push_config`` (Apollo, Berkeley Humanoid, G1, T1)
    support push. Unsupported combinations are rejected by ``forge.domain_randomization.validate_domain_randomization``.
    """
    friction: Optional[List[float]] = Field(default=None, description="Floor sliding friction coefficient U(low, high) per env")
    mass_scale: Optional[List[float]] = Field(default=None, description="Per-link body mass multiplier U(low, high) per env")
    push: Optional[PushSpec] = None
    robustness_eval: bool = Field(default=True, description="Evaluate the trained policy under fixed perturbations")

    @field_validator("friction")
    @classmethod
    def _friction(cls, v):
        return _check_range(v, "friction", 0.05, 3.0)

    @field_validator("mass_scale")
    @classmethod
    def _mass(cls, v):
        return _check_range(v, "mass_scale", 0.5, 1.5)

    def is_empty(self) -> bool:
        return self.friction is None and self.mass_scale is None and self.push is None


class HalvingSpec(BaseModel):
    """Opt-in successive halving across the candidates of a generation (GPU mjx forges only).

    Rung i trains the alive candidates up to ``cumulative_steps[i]`` of the full search budget, then the worse half
    (by fitness) is eliminated and the survivors resume from their saved params.
    """
    enabled: bool = False
    rungs: int = Field(default=3, ge=2, le=4, description="Number of rungs (budgets 1/2^(R-1), ..., 1/2, 1 of the full budget)")


class GoalContractDraft(BaseModel):
    """Contract draft produced during the initial goal framing step."""
    interpretation: str
    fitness: FitnessSpec
    ambiguities: List[str] = Field(default_factory=list)
    candidates: List[RewardCandidateDraft] = Field(min_length=1)
    # Optional per-goal PPO budget per search candidate. Some goals (a backflip) learn far faster
    # than the env default; others need more. None -> the env default in SEARCH_TIMESTEPS.
    training_timesteps: Optional[int] = Field(default=None, ge=20_000, le=2_000_000)
    # Playground joystick envs only: the fixed command [vx, vy, wz] that makes the native reward target this goal
    # (used for the `default_targeted` baseline arm). Validated against the env's command range at validation time.
    native_command: Optional[List[float]] = None
    native_command_rationale: str = Field(default="", max_length=300)
    # GPU (mjx) forges only; set by the user (not the LLM). None / disabled = nominal env, no halving.
    domain_randomization: Optional[DomainRandomizationSpec] = None
    successive_halving: Optional[HalvingSpec] = None

    @field_validator("native_command")
    @classmethod
    def _native_command(cls, v):
        if v is None:
            return v
        if len(v) != 3:
            raise ValueError("native_command must be [vx, vy, wz]")
        return [float(x) for x in v]


class CandidateVerdict(BaseModel):
    """Verdict assigned by reflection to an evaluated candidate."""
    candidate_id: str
    verdict: Literal["promising", "hacking", "weak", "broken"]
    reason: str


class ReflectionDraft(BaseModel):
    """Reflection and proposal draft produced by the LLM between generations."""
    analysis: str
    per_candidate: List[CandidateVerdict] = Field(default_factory=list)
    next_candidates: List[RewardCandidateDraft] = Field(min_length=1)


class Usage(BaseModel):
    """Token usage and estimated cost for LLM calls."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: Optional[float] = 0.0


class HackingFlag(BaseModel):
    """Reward hacking or anomaly flag."""
    code: str
    severity: Literal["warn", "high"]
    evidence: str
    values: Dict[str, Any] = Field(default_factory=dict)


class Diagnostics(BaseModel):
    """Aggregated training and evaluation diagnostics."""
    fitness_mean: float = 0.0
    fitness_std: float = 0.0
    success_rate: Optional[float] = None
    env_return_mean: float = 0.0
    shaped_return_mean: float = 0.0
    episode_length_mean: float = 0.0
    termination_rate: float = 0.0
    term_share: Dict[str, float] = Field(default_factory=dict)
    train_curve: List[Dict[str, Any]] = Field(default_factory=list)
    flags: List[HackingFlag] = Field(default_factory=list)


class JudgeChecklist(BaseModel):
    """Structured visual checklist answered by the judge for ONE candidate (judge packet flow).

    The alignment score is computed from it in Python (forge/judge.py::score_checklist); numeric
    telemetry stays authoritative and overrides contradicting visual claims.
    """
    direction: Literal["forward", "backward", "stationary", "unclear"]
    upright: bool
    locomotion: Literal["hopping", "walking", "running", "galloping", "sliding", "crawling", "rolling",
                        "flipped", "falling", "standing_still", "hovering", "landing", "balancing", "other"]
    torso_ground_contact: bool
    goal_behavior_visible: Literal["yes", "partially", "no"]
    exploit_suspected: bool
    exploit_description: str = Field(default="", max_length=300)
    behavior_summary: str = Field(max_length=500)
    concerns: List[str] = Field(default_factory=list, max_length=6)
    evidence: List[str] = Field(default_factory=list, max_length=8)
    confidence: Literal["low", "medium", "high"]
    suspicious_steps: List[int] = Field(default_factory=list, max_length=4)


class JudgeVerdict(BaseModel):
    """VLM Judge evaluation result."""
    alignment: int = Field(ge=0, le=10)
    behavior_summary: str
    matches_goal: bool
    concerns: List[str] = Field(default_factory=list)
    skipped: Optional[str] = None
    # Judge-packet flow only (traceability): the checklist(s) the model answered, the exact images
    # (packet ids, steps, camera, sha256) it saw, and which model produced them.
    checklist: Optional[Dict[str, Any]] = None
    evidence: Optional[List[Dict[str, Any]]] = None
    judge_model: Optional[str] = None
    passes: Optional[int] = None


class CandidateJudgeVerdict(BaseModel):
    """Judge evaluation for a specific candidate in a batch."""
    candidate_id: str
    alignment: int = Field(ge=0, le=10)
    behavior_summary: str
    matches_goal: bool
    concerns: List[str] = Field(default_factory=list)


class JudgeBatchVerdict(BaseModel):
    """Batched VLM Judge evaluation result across all generation candidates."""
    verdicts: List[CandidateJudgeVerdict] = Field(default_factory=list)


class AgentTask(BaseModel):
    """Asynchronous pending task for an MCP agent client."""
    id: str
    forge_id: str
    kind: Literal["contract", "reflection", "repair", "judge"]
    status: Literal["pending", "claimed", "completed", "expired", "cancelled"] = "pending"
    system_prompt: str
    user_prompt: str
    json_schema: str
    image_paths: List[str] = Field(default_factory=list)
    result: Optional[str] = None
    error: Optional[str] = None
    attempts: int = 0
    created_at: str = ""
    claimed_at: Optional[str] = None
    completed_at: Optional[str] = None
    claimed_by: Optional[str] = None


class RewardCandidate(BaseModel):
    """Full persistent representation of a candidate within a Forge."""
    id: str
    forge_id: str
    generation: int = 0
    parent_id: Optional[str] = None
    label: str
    strategy: str
    base_reward_mode: Literal["replace", "add"] = "replace"
    terms: List[RewardTerm]
    status: Literal["draft", "validating", "queued", "training", "evaluated", "invalid", "failed"] = "draft"
    failure_reason: Optional[str] = None
    policy_id: Optional[str] = None
    job_ids: List[str] = Field(default_factory=list)
    session_ids: List[str] = Field(default_factory=list)
    evaluation: Optional[Dict[str, Any]] = None
    diagnostics: Optional[Diagnostics] = None
    flags: List[HackingFlag] = Field(default_factory=list)
    judge: Optional[JudgeVerdict] = None
    score: Optional[float] = None
    lineage_node_id: Optional[str] = None
    validation_errors: List[str] = Field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""


class ForgeRecord(BaseModel):
    """Top-level record for an automated Reward Forge run."""
    model_config = ConfigDict(protected_namespaces=())
    id: str
    goal: str
    environment_id: str
    algorithm_id: str = "PPO"
    preset: str = "standard"
    status: Literal["drafting", "draft", "awaiting_approval", "running", "paused", "validating", "completed", "failed", "cancelled"] = "drafting"
    contract: Optional[GoalContractDraft] = None
    settings: Dict[str, Any] = Field(default_factory=dict)
    lineage_root_id: Optional[str] = None
    prompt_version: str = "forge-v2"
    engine: Literal["agent", "anthropic", "local", "fake"] = "agent"
    llm_provider: str = "mcp-agent"
    llm_model: str = ""
    model_self_reported: bool = False
    current_generation: int = 0
    total_generations: int = 1
    usage: Usage = Field(default_factory=Usage)
    report: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: str = ""
    updated_at: str = ""
    candidates: List[RewardCandidate] = Field(default_factory=list)
    reflections: List[Dict[str, Any]] = Field(default_factory=list)
    validation: Optional[Dict[str, Any]] = None


class DraftForgeRequest(BaseModel):
    """User request to draft a new Forge contract."""
    goal: str = Field(min_length=10, max_length=600)
    environment_id: str
    preset: str = "standard"
    engine: Optional[Literal["agent", "anthropic", "local", "fake"]] = None
    # Autopilot: skip the contract review step and start the search as soon as drafting succeeds.
    auto_start: bool = False
    # GPU (mjx) envs only; rejected with 422 elsewhere.
    domain_randomization: Optional[DomainRandomizationSpec] = None
    successive_halving: Optional[HalvingSpec] = None
    # A fixed ground-truth fitness (with optional milestones / exploit checks): the drafting prompt is told about it and
    # the contract's fitness is exactly this spec; the LLM's own fitness proposal is overwritten.
    fitness: Optional[FitnessSpec] = None


class PatchContractRequest(BaseModel):
    """User request to edit an awaiting_approval contract."""
    fitness: Optional[FitnessSpec] = None
    candidates: Optional[List[RewardCandidateDraft]] = None
    domain_randomization: Optional[DomainRandomizationSpec] = None
    successive_halving: Optional[HalvingSpec] = None
    training_timesteps: Optional[int] = Field(default=None, ge=20_000, le=2_000_000)
