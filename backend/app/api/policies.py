"""REST contracts for evidence-gated policy promotion and export."""

import hashlib
import io
import json
import os
import zipfile
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Literal, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from app import state
from core.config import MODEL_SAVE_PATH, VIDEO_SAVE_PATH, EVALUATION_SAVE_PATH
from database.policy_store import DuplicatePolicyError
from policy_loop.compiler import UnsupportedTaskError, compile_task_description
from policy_loop.evaluator import evaluate_checkpoint

router = APIRouter()


class ContractModel(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)


class RevisionRef(ContractModel):
    id: str = Field(min_length=1)
    revision: str = Field(min_length=1)


class PolicySource(ContractModel):
    experiment_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    checkpoint_path: str = Field(min_length=1)
    config_hash: str = Field(min_length=1)
    git_revision: str = Field(min_length=1)
    reward_revision: str = Field(min_length=1)


class ModelContract(ContractModel):
    format: Literal["stable-baselines3-zip", "rl-studio-sb3-package"]
    framework: str
    framework_version: str


class SpacesContract(ContractModel):
    observation: str
    action: str
    action_meanings: List[str]


class NormalizationContract(ContractModel):
    observations: str
    rewards: str
    actions: str


class ConfidenceInterval(ContractModel):
    lower: float
    upper: float
    level: float = Field(gt=0, lt=1)


class EvaluationSummary(ContractModel):
    gate_decision: Literal["passed", "failed", "inconclusive"]
    primary_metric: str
    estimate: float
    confidence_interval: ConfidenceInterval
    threshold: float
    planned_seeds: int = Field(gt=0)
    completed_seeds: int = Field(ge=0)
    protocol_revision: str
    evaluated_at: str


class CompatibilityContract(ContractModel):
    runtimes: List[str]
    onnx_status: Literal["not_exported", "exported"]


class PolicyPromotionRequest(ContractModel):
    slug: str = Field(min_length=3, pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
    name: str = Field(min_length=3)
    task_summary: str = Field(min_length=10)
    environment: RevisionRef
    algorithm: RevisionRef
    source: PolicySource
    model: ModelContract
    spaces: SpacesContract
    normalization: NormalizationContract
    seed_set: List[int]
    evaluation: EvaluationSummary
    compatibility: CompatibilityContract
    known_limitations: List[str]


class CandidatePromotionRequest(ContractModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    candidate_id: str = Field(min_length=1)
    slug: str = Field(min_length=3, pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
    name: str = Field(min_length=3)
    task_summary: str = Field(min_length=10)


class RunPlanCompileRequest(ContractModel):
    description: str = Field(min_length=10, max_length=1000)
    seeds: List[int] = Field(default_factory=lambda: [11, 23, 37, 41, 59], min_length=1, max_length=20)


class PolicyEvaluationRequest(ContractModel):
    seeds: List[int] = Field(default_factory=lambda: [11, 23, 37, 41, 59], min_length=1, max_length=20)
    threshold: float = Field(default=195.0, gt=0, le=1_000_000)
    max_steps: int = Field(default=500, ge=1, le=1000)


class PolicyCandidateRequest(ContractModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    checkpoint_id: str = Field(min_length=1)
    seeds: List[int] = Field(default_factory=lambda: [11, 23, 37, 41, 59], min_length=2, max_length=20)
    threshold: float = Field(default=195.0, gt=0, le=500)
    max_steps: int = Field(default=500, ge=1, le=1000)


def _validate_evidence(request: PolicyPromotionRequest) -> None:
    evaluation = request.evaluation
    if evaluation.gate_decision != "passed":
        raise HTTPException(status_code=422, detail="Policy promotion requires a passed evaluation gate.")
    if evaluation.estimate < evaluation.threshold:
        raise HTTPException(status_code=422, detail="A passed evaluation estimate must meet its declared threshold.")
    if evaluation.completed_seeds != evaluation.planned_seeds:
        raise HTTPException(status_code=422, detail="Policy promotion requires all planned seeds to be complete.")
    if len(set(request.seed_set)) != len(request.seed_set):
        raise HTTPException(status_code=422, detail="Policy promotion requires a set of unique seeds.")
    if len(request.seed_set) != evaluation.planned_seeds:
        raise HTTPException(status_code=422, detail="Seed set size must equal the planned seed count.")
    interval = evaluation.confidence_interval
    if not interval.lower <= evaluation.estimate <= interval.upper:
        raise HTTPException(status_code=422, detail="The estimate must fall inside the confidence interval.")
    if not request.source.checkpoint_path.strip():
        raise HTTPException(status_code=422, detail="Policy promotion requires a checkpoint path.")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _identifier(prefix: str, value: str) -> str:
    return f"{prefix}_{hashlib.sha256(value.encode('utf-8')).hexdigest()[:12]}"


def _build_artifact(request: PolicyPromotionRequest) -> Dict:
    now = _utc_now()
    artifact_id = _identifier("pol", request.slug)
    revision = {
        "id": _identifier("rev", f"{request.slug}:1"),
        "version": 1,
        "promoted_at": now,
        "source": request.source.model_dump(),
        "model": request.model.model_dump(),
        "spaces": request.spaces.model_dump(),
        "normalization": request.normalization.model_dump(),
        "seed_set": request.seed_set,
        "evaluation": request.evaluation.model_dump(),
        "compatibility": request.compatibility.model_dump(),
        "known_limitations": request.known_limitations,
        "bundle": {
            "format": "rl-studio-reproducibility-zip-v1",
            "contents": [
                "manifest.json",
                "run-plan.json",
                "evaluation-suite.json",
                "evaluation.json",
                "latest reproduced result when available",
                "README.md",
                "native checkpoint when available",
            ],
        },
    }
    return {
        "id": artifact_id,
        "slug": request.slug,
        "name": request.name,
        "task_summary": request.task_summary,
        "environment": request.environment.model_dump(),
        "algorithm": request.algorithm.model_dump(),
        "visibility": "private",
        "verification_status": "verified",
        "created_at": now,
        "updated_at": now,
        "latest_revision": revision,
    }


def _checkpoint_manifest(checkpoint_id: str) -> Dict:
    manager = getattr(state, "rl_manager", None)
    lookup = getattr(manager, "get_checkpoint_manifest", None)
    manifest = lookup(checkpoint_id) if callable(lookup) else None
    if not manifest:
        raise HTTPException(status_code=404, detail="Saved checkpoint was not found.")
    checkpoint_name = str(manifest.get("checkpoint_path", ""))
    if not checkpoint_name or Path(checkpoint_name).name != checkpoint_name:
        raise HTTPException(status_code=409, detail="Saved checkpoint identity is invalid.")
    checkpoint = _checkpoint_file(checkpoint_name)
    if not checkpoint.is_file():
        raise HTTPException(status_code=409, detail="Saved checkpoint file is missing.")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != manifest.get("checkpoint_sha256"):
        raise HTTPException(status_code=409, detail="Saved checkpoint changed after it was recorded.")
    if not manifest.get("run_id") or not manifest.get("environment_id") or not manifest.get("algorithm_name"):
        raise HTTPException(status_code=422, detail="Saved checkpoint is missing its run identity.")
    return {**manifest, "_resolved_path": checkpoint, "_verified_digest": digest}


def _candidate_evaluation(evaluation: Dict, seeds: List[int], threshold: float) -> Dict:
    episodes = evaluation.get("episodes") or []
    returned_seeds = [episode.get("seed") for episode in episodes]
    complete = returned_seeds == seeds and len(set(returned_seeds)) == len(seeds)
    returns = [float(episode["return"]) for episode in episodes if "return" in episode]
    estimate = statistics.mean(returns) if returns else None
    confidence_interval = None
    if len(returns) >= 2:
        degrees_freedom = len(returns) - 1
        critical_values = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093}
        margin = critical_values.get(degrees_freedom, 1.96) * statistics.stdev(returns) / (len(returns) ** 0.5)
        confidence_interval = {"lower": round(estimate - margin, 4), "upper": round(estimate + margin, 4), "level": 0.95}
    return {
        **evaluation,
        "gate_decision": "inconclusive" if not complete else "passed" if estimate is not None and estimate >= threshold else "failed",
        "primary_metric": "mean_episode_return",
        "estimate": round(estimate, 4) if estimate is not None else None,
        "confidence_interval": confidence_interval,
        "threshold": threshold,
        "planned_seeds": len(seeds),
        "completed_seeds": len(episodes),
    }


def _candidate_gate(evaluation: Dict) -> Dict:
    decision = "eligible" if evaluation["gate_decision"] == "passed" else evaluation["gate_decision"]
    if decision == "inconclusive":
        reason = "Evaluation did not return exactly one result for every planned seed."
    elif decision == "failed":
        reason = "Mean return did not meet the declared threshold."
    else:
        reason = None
    return {
        "decision": decision,
        "reason": reason,
        **{key: evaluation[key] for key in ("primary_metric", "estimate", "threshold", "planned_seeds", "completed_seeds")},
    }


def _build_candidate_artifact(request: CandidatePromotionRequest, candidate: Dict) -> Dict:
    now = _utc_now()
    manifest = candidate["source"]
    evaluation = candidate["evaluation"]
    artifact_id = _identifier("pol", request.slug)
    revision = {
        "id": _identifier("rev", f"{request.slug}:1"),
        "version": 1,
        "promoted_at": now,
        "source": {
            "experiment_id": manifest.get("session_id") or manifest["run_id"],
            "run_id": manifest["run_id"],
            "checkpoint_path": manifest["checkpoint_path"],
            "checkpoint_id": manifest["checkpoint_id"],
            "checkpoint_digest": candidate["checkpoint_digest"],
            "config_hash": candidate["config_hash"],
            "git_revision": manifest.get("git_revision", "unknown"),
            "reward_revision": manifest.get("reward_revision", "unknown"),
        },
        "model": {"format": "stable-baselines3-zip", "framework": "Stable-Baselines3", "framework_version": "server-evaluated"},
        "spaces": {
            "observation": "CartPole-v1 observation space",
            "action": "Discrete(2)",
            "action_meanings": ["push left", "push right"],
        },
        "normalization": {"observations": "none", "rewards": "none", "actions": "native discrete"},
        "seed_set": candidate["suite"]["seeds"],
        "evaluation": {**evaluation, "gate_decision": "passed" if candidate["status"] == "eligible" else candidate["status"]},
        "compatibility": {"runtimes": ["Stable-Baselines3", "Gymnasium"], "onnx_status": "not_exported"},
        "known_limitations": ["Policy provenance is limited to the recorded CartPole-v1/DQN evaluation suite."],
        "execution_start": manifest.get("execution_start"),
        "execution_identity": manifest.get("execution_identity"),
        "candidate_id": candidate["id"],
    }
    return {
        "id": artifact_id,
        "slug": request.slug,
        "name": request.name,
        "task_summary": request.task_summary,
        "environment": {"id": "CartPole-v1", "revision": "server-evaluated"},
        "algorithm": {"id": "DQN", "revision": "server-evaluated"},
        "visibility": "private",
        "verification_status": "verified",
        "created_at": now,
        "updated_at": now,
        "latest_revision": revision,
    }
@router.get("/api/policies")
async def list_policies(
    query: str = Query(default="", max_length=120),
    environment: str = Query(default="", max_length=100),
    family: Literal["", "humanoid", "microduck", "baseline"] = "",
    latest_per_skill: bool = False,
    verification: Literal["", "verified", "reference"] = "",
    sort: Literal["recent", "name", "performance"] = "recent",
    limit: int = Query(default=24, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    items, total = state.policy_store.search_policies(
        query=query, environment=environment, verification=verification,
        sort=sort, limit=limit, offset=offset,
        family=family,
        latest_per_skill=latest_per_skill,
    )
    for item in items:
        item["latest_revision"]["preview"] = _latest_policy_preview(item)
    environments = state.policy_store.list_environments()
    return {"policies": items, "total": total, "limit": limit, "offset": offset,
            "facets": {"environments": environments}}


def _latest_policy_preview(artifact: Dict) -> Dict[str, object]:
    """Return links only for a persisted evaluation's real, locally present media."""
    root = Path(VIDEO_SAVE_PATH).resolve()
    evaluations = state.policy_store.list_evaluations(artifact["id"])
    revision_evaluation = artifact.get("latest_revision", {}).get("evaluation")
    if isinstance(revision_evaluation, dict):
        evaluations.append(revision_evaluation)
    evaluations.sort(key=lambda item: item.get("evaluated_at", ""), reverse=True)
    for evaluation in evaluations:
        for episode in evaluation.get("episodes", []):
            replay_url = episode.get("replay_url")
            thumbnail_url = episode.get("thumbnail_url")
            if not _is_policy_media_file(replay_url, root, ".mp4"):
                continue
            if not _is_policy_media_file(thumbnail_url, root, ".jpg"):
                continue
            episodes = evaluation.get("episodes", [])
            completed_seeds = evaluation.get("completed_seeds", len(episodes))
            planned_seeds = evaluation.get("planned_seeds", len(evaluation.get("seeds", episodes)))
            mean_return = evaluation.get("mean_return", evaluation.get("estimate"))
            threshold = evaluation.get("threshold")
            gate_decision = evaluation.get("gate_decision")
            if gate_decision not in {"passed", "failed", "inconclusive"}:
                complete = completed_seeds == planned_seeds and planned_seeds > 0
                gate_decision = (
                    "inconclusive" if not complete or mean_return is None or threshold is None
                    else "passed" if mean_return >= threshold else "failed"
                )
            return {
                "replay_url": replay_url,
                "thumbnail_url": thumbnail_url,
                "evaluation": {
                    "mean_return": mean_return,
                    "threshold": threshold,
                    "completed_seeds": completed_seeds,
                    "planned_seeds": planned_seeds,
                    "gate_decision": gate_decision,
                },
            }
    forge_preview = _forge_rollout_preview(artifact, root)
    if forge_preview:
        return forge_preview
    return {"replay_url": None, "thumbnail_url": None, "evaluation": None}


def _forge_rollout_preview(artifact: Dict, root: Path) -> Optional[Dict[str, object]]:
    """Forge-promoted policies: fall back to the source candidate's recorded evaluation rollout."""
    provenance = artifact.get("latest_revision", {}).get("provenance") or {}
    forge_id, candidate_id = provenance.get("forge_id"), provenance.get("candidate_id")
    if not forge_id or not candidate_id:
        return None
    try:
        from database.forge_store import get_forge_store
        store = getattr(state, "forge_store", None) or get_forge_store()
        candidate = next((c for c in store.list_candidates(forge_id) if c.id == candidate_id), None)
    except Exception:
        return None
    evaluation = (candidate.evaluation or {}) if candidate else {}
    replay_url = evaluation.get("video_url") or evaluation.get("replay_url")
    keyframes = evaluation.get("keyframe_urls") or []
    thumbnail_url = keyframes[len(keyframes) // 2] if keyframes else None
    if not _is_policy_media_file(replay_url, root, ".mp4") or not _is_policy_media_file(thumbnail_url, root, ".jpg"):
        return None
    episodes = evaluation.get("episodes", [])
    return {
        "replay_url": replay_url,
        "thumbnail_url": thumbnail_url,
        "evaluation": {
            "mean_return": evaluation.get("env_return_mean", evaluation.get("mean_return")),
            "threshold": None,
            "completed_seeds": len(episodes),
            "planned_seeds": len(evaluation.get("seeds", episodes)),
            "gate_decision": "inconclusive",
        },
    }


def _is_policy_media_file(url: object, root: Path, suffix: str) -> bool:
    if not isinstance(url, str) or not url.startswith("/videos/"):
        return False
    filename = url.removeprefix("/videos/")
    if not filename or Path(filename).name != filename or not filename.endswith(suffix):
        return False
    candidate = root / filename
    try:
        return candidate.resolve().is_relative_to(root) and candidate.is_file() and not candidate.is_symlink()
    except OSError:
        return False


@router.get("/api/policy-candidates")
async def list_policy_candidates(
    query: str = Query(default="", max_length=120),
    status: Literal["", "eligible", "failed", "inconclusive", "running", "not_evaluated"] = "",
    limit: int = Query(default=24, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    items, total = state.policy_store.search_candidates(
        query=query, status=status, limit=limit, offset=offset,
    )
    return {"candidates": items, "total": total, "limit": limit, "offset": offset}


@router.get("/api/policy-checkpoints")
async def list_policy_checkpoints(
    query: str = Query(default="", max_length=120),
    limit: int = Query(default=24, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    """Inventory local model files without asserting that legacy files were evaluated."""
    root = Path(MODEL_SAVE_PATH)
    registered = {
        item.get("latest_revision", {}).get("source", {}).get("checkpoint_path"): item["id"]
        for item in state.policy_store.list()
    }
    checkpoints = []
    if root.is_dir():
        for path in root.glob("*.zip"):
            if not path.is_file() or path.is_symlink():
                continue
            try:
                stat = path.stat()
                manifest_path = path.with_name(path.name + ".manifest.json")
                manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
                valid_manifest = (
                    manifest.get("checkpoint_path") == path.name
                    and bool(manifest.get("checkpoint_id"))
                    and bool(manifest.get("run_id"))
                    and hashlib.sha256(path.read_bytes()).hexdigest() == manifest.get("checkpoint_sha256")
                )
                checkpoints.append({
                    "filename": path.name,
                    "size_bytes": stat.st_size,
                    "modified_at": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat().replace("+00:00", "Z"),
                    "evidence_status": "saved_with_run_identity" if valid_manifest else "legacy_without_run_evidence",
                    "checkpoint_id": manifest.get("checkpoint_id") if valid_manifest else None,
                    "run_id": manifest.get("run_id") if valid_manifest else None,
                    "environment_id": manifest.get("environment_id") if valid_manifest else None,
                    "algorithm_id": manifest.get("algorithm_name") if valid_manifest else None,
                    "registered_policy_id": registered.get(path.name),
                })
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                continue
    if query.strip():
        needle = query.strip().casefold()
        checkpoints = [item for item in checkpoints if needle in " ".join((
            item["filename"], item["run_id"] or "", item["environment_id"] or "", item["algorithm_id"] or "",
        )).casefold()]
    checkpoints.sort(key=lambda item: (item["modified_at"], item["filename"]), reverse=True)
    total = len(checkpoints)
    return {"checkpoints": checkpoints[offset:offset + limit], "total": total, "limit": limit, "offset": offset}


@router.get("/api/policy-checkpoints/{filename}/download")
async def download_policy_checkpoint(filename: str):
    root = Path(MODEL_SAVE_PATH).resolve()
    if Path(filename).name != filename or not filename.endswith(".zip"):
        raise HTTPException(status_code=404, detail="Checkpoint not found")
    path = (root / filename).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.is_symlink():
        raise HTTPException(status_code=404, detail="Checkpoint not found")
    return FileResponse(path, media_type="application/zip", filename=filename)


@router.post("/api/run-plans/compile")
async def compile_run_plan(request: RunPlanCompileRequest):
    try:
        return compile_task_description(request.description, request.seeds)
    except (UnsupportedTaskError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.get("/api/policies/{artifact_id}")
async def get_policy(artifact_id: str):
    artifact = state.policy_store.get(artifact_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail=f"Policy {artifact_id} not found")
    # Same rollout preview the library cards show (persisted evaluation media, else the
    # source Forge candidate's recorded rollout). A preview stored on the revision wins.
    revision = artifact.get("latest_revision")
    if isinstance(revision, dict) and not (revision.get("preview") or {}).get("replay_url"):
        preview = _latest_policy_preview(artifact)
        if preview.get("replay_url"):
            revision["preview"] = preview
    return artifact


@router.post("/api/policy-candidates", status_code=201)
async def create_policy_candidate(request: PolicyCandidateRequest):
    if len(set(request.seeds)) != len(request.seeds) or any(seed < 0 for seed in request.seeds):
        raise HTTPException(status_code=422, detail="Evaluation seeds must be unique non-negative integers.")
    manifest = _checkpoint_manifest(request.checkpoint_id)
    if manifest["environment_id"] != "CartPole-v1" or manifest["algorithm_name"] != "DQN":
        raise HTTPException(status_code=422, detail="The server candidate evaluator currently supports CartPole-v1 with DQN only.")
    suite = {"protocol_revision": "cartpole-deterministic-v1", "seeds": request.seeds, "threshold": request.threshold, "max_steps": request.max_steps}
    suite_digest = hashlib.sha256(json.dumps(suite, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    request_key = f"{manifest['checkpoint_id']}:{manifest['_verified_digest']}:{suite_digest}"
    now = _utc_now()
    run_configuration = {
        key: manifest.get(key)
        for key in ("environment_id", "algorithm_name", "hyperparameters", "total_timesteps", "max_episodes", "reward_policy_id", "success_threshold", "execution_identity", "environment_parameters", "reward_definition")
    }
    config_hash = hashlib.sha256(json.dumps(run_configuration, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    candidate, inserted = state.policy_store.create_candidate({
        "id": _identifier("cand", request_key),
        "request_key": request_key,
        "status": "running",
        "checkpoint_id": manifest["checkpoint_id"],
        "checkpoint_digest": manifest["_verified_digest"],
        "run_id": manifest["run_id"],
        "config_hash": config_hash,
        "source": {key: value for key, value in manifest.items() if not key.startswith("_")},
        "suite": suite,
        "evaluation": None,
        "gate": {"decision": "running"},
        "created_at": now,
        "updated_at": now,
    })
    if not inserted:
        if candidate.get("status") != "running":
            return candidate
        try:
            last_update = datetime.fromisoformat(candidate["updated_at"].replace("Z", "+00:00"))
            stale = datetime.now(timezone.utc) - last_update > timedelta(minutes=5)
        except (KeyError, TypeError, ValueError):
            stale = True
        if not stale:
            return candidate
        candidate["updated_at"] = now
        state.policy_store.update_candidate(candidate)
    try:
        result = evaluate_checkpoint(
            checkpoint_path=manifest["_resolved_path"],
            environment_id=manifest["environment_id"],
            algorithm_id=manifest["algorithm_name"],
            seeds=request.seeds,
            threshold=request.threshold,
            max_steps=request.max_steps,
            video_dir=Path(VIDEO_SAVE_PATH),
            video_stem=f"candidate-{candidate['id']}",
            trajectory_dir=Path(EVALUATION_SAVE_PATH),
        )
        evaluation = _candidate_evaluation(result, request.seeds, request.threshold)
        gate = _candidate_gate(evaluation)
        candidate["evaluation"] = evaluation
        candidate["gate"] = gate
        candidate["status"] = gate["decision"]
        try:
            after_evaluation = _checkpoint_manifest(request.checkpoint_id)
            if after_evaluation["_verified_digest"] != manifest["_verified_digest"]:
                candidate["status"] = "inconclusive"
                candidate["gate"] = {"decision": "inconclusive", "reason": "Checkpoint bytes changed during evaluation."}
        except HTTPException:
            candidate["status"] = "inconclusive"
            candidate["gate"] = {"decision": "inconclusive", "reason": "Checkpoint identity could not be revalidated after evaluation."}
    except (FileNotFoundError, ValueError) as error:
        candidate["status"] = "failed"
        candidate["gate"] = {"decision": "failed", "reason": str(error)}
        candidate["evaluation"] = {"protocol_revision": suite["protocol_revision"], "episodes": []}
    candidate["updated_at"] = _utc_now()
    state.policy_store.update_candidate(candidate)
    return candidate


@router.get("/api/policy-candidates/{candidate_id}")
async def get_policy_candidate(candidate_id: str):
    candidate = state.policy_store.get_candidate(candidate_id)
    if candidate is None:
        raise HTTPException(status_code=404, detail=f"Policy candidate {candidate_id} not found")
    return candidate


@router.post("/api/policies/promote", status_code=201)
async def promote_policy(payload: Dict):
    if payload.get("candidate_id"):
        try:
            request = CandidatePromotionRequest.model_validate(payload)
        except Exception as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        candidate = state.policy_store.get_candidate(request.candidate_id)
        if candidate is None:
            raise HTTPException(status_code=404, detail="Server-evaluated policy candidate was not found.")
        if candidate.get("status") != "eligible" or candidate.get("gate", {}).get("decision") != "eligible":
            raise HTTPException(status_code=422, detail="Only a server-evaluated eligible candidate can be promoted.")
        manifest = _checkpoint_manifest(candidate["checkpoint_id"])
        if manifest["_verified_digest"] != candidate["checkpoint_digest"] or manifest["run_id"] != candidate["run_id"]:
            raise HTTPException(status_code=409, detail="Candidate checkpoint or run identity changed after evaluation.")
        artifact = _build_candidate_artifact(request, candidate)
    else:
        try:
            request = PolicyPromotionRequest.model_validate(payload)
        except Exception as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        _validate_evidence(request)
        artifact = _build_artifact(request)
        artifact["verification_status"] = "reference"
        artifact["latest_revision"]["evidence_provenance"] = "client_asserted_reference"
    try:
        state.policy_store.create(artifact)
    except DuplicatePolicyError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return JSONResponse(status_code=201, content=artifact)


@router.get("/api/policies/{artifact_id}/evaluations")
async def list_policy_evaluations(artifact_id: str):
    if state.policy_store.get(artifact_id) is None:
        raise HTTPException(status_code=404, detail=f"Policy {artifact_id} not found")
    return {"evaluations": state.policy_store.list_evaluations(artifact_id)}


@router.post("/api/policies/{artifact_id}/evaluations", status_code=201)
async def run_policy_evaluation(artifact_id: str, request: PolicyEvaluationRequest):
    artifact = state.policy_store.get(artifact_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail=f"Policy {artifact_id} not found")
    if len(set(request.seeds)) != len(request.seeds) or any(seed < 0 for seed in request.seeds):
        raise HTTPException(status_code=422, detail="Evaluation seeds must be unique non-negative integers.")

    revision = artifact["latest_revision"]
    checkpoint = _revision_checkpoint(revision)
    if checkpoint is None:
        raise HTTPException(status_code=409, detail="This policy revision has no recorded checkpoint to evaluate.")
    _validate_local_checkpoint(revision, checkpoint)
    try:
        is_microduck = artifact["environment"]["id"].startswith("Microduck-")
        if is_microduck and request.threshold != .9:
            raise HTTPException(status_code=422, detail="Microduck uses a fixed 0.9 posture diagnostic; it is not a task-success gate.")
        evaluation_arguments = dict(
            checkpoint_path=checkpoint,
            environment_id=artifact["environment"]["id"],
            algorithm_id=artifact["algorithm"]["id"],
            seeds=request.seeds,
            threshold=request.threshold,
            max_steps=request.max_steps,
            video_dir=Path(VIDEO_SAVE_PATH),
            video_stem=f"{artifact['slug']}-{revision['id']}-{_identifier('preview', _utc_now())}",
            environment_kwargs=revision.get("run_plan", {}).get("environment_kwargs", {}),
            trajectory_dir=Path(EVALUATION_SAVE_PATH),
        )
        result = await run_in_threadpool(evaluate_checkpoint, **evaluation_arguments)
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    _validate_local_checkpoint(revision, checkpoint)
    evaluation = {
        "id": _identifier("eval", f"{artifact_id}:{result['evaluated_at']}:{json.dumps(request.seeds)}"),
        "artifact_id": artifact_id,
        "revision_id": revision["id"],
        **result,
    }
    state.policy_store.create_evaluation(evaluation)
    return JSONResponse(status_code=201, content=evaluation)


def _checkpoint_file(checkpoint_path: str) -> Path:
    return Path(MODEL_SAVE_PATH).resolve() / Path(checkpoint_path).name


def _revision_checkpoint(revision: Dict) -> Optional[Path]:
    """Resolve a revision's checkpoint file, or None when the revision records no checkpoint.

    Reward Forge promotions reference the run artifact the candidate was trained and scored in;
    every other revision references a file by name under MODEL_SAVE_PATH.
    """
    source = revision.get("source") or {}
    run_artifact = source.get("run_artifact")
    if isinstance(run_artifact, dict):
        from training.run_artifacts import RunArtifacts
        artifacts = RunArtifacts()
        session_id, run_id = str(run_artifact.get("session_id", "")), str(run_artifact.get("run_id", ""))
        try:
            return artifacts.file(session_id, run_id, "model.zip")
        except FileNotFoundError:
            # Recorded but gone: return the expected location so callers report it as missing.
            return artifacts._directory(session_id, run_id) / "model.zip"
    if not source.get("checkpoint_path"):
        return None
    return _checkpoint_file(source["checkpoint_path"])


def _validate_local_checkpoint(revision: Dict, checkpoint: Path) -> None:
    digest = revision.get("source", {}).get("checkpoint_digest")
    required = revision.get("evidence_provenance") in {"local_training_evaluation", "microduck_local_rehearsal", "server_checkpoint_candidate"}
    if not required and not digest:
        return
    if not checkpoint.is_file() or not digest or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != digest:
        raise HTTPException(status_code=409, detail="Local policy checkpoint is missing or changed after evaluation.")


def _readme(artifact: Dict) -> str:
    revision = artifact["latest_revision"]
    return (
        f"# {artifact['name']}\n\n"
        f"{artifact['task_summary']}\n\n"
        "This bundle preserves the policy's evaluation decision, lineage, spaces, normalization, and runtime compatibility.\n\n"
        f"Native format: {(revision.get('model') or {}).get('format', 'not recorded')}\n"
        f"Environment: {artifact['environment']['id']} ({artifact['environment']['revision']})\n"
        f"Revision: {revision['version']}\n\n"
        "## Re-evaluate the checkpoint\n\n"
        "This replays a saved checkpoint under the evaluation protocol. It does not reproduce training.\n\n"
        "From the backend directory, run:\n\n"
        f"`python -m scripts.rl_studio reproduce --bundle {artifact['slug']}-v{revision['version']}.zip --output reproduced.json`\n"
    )


@router.get("/api/policies/{artifact_id}/bundle")
async def download_policy_bundle(artifact_id: str):
    artifact = state.policy_store.get(artifact_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail=f"Policy {artifact_id} not found")

    revision = artifact["latest_revision"]
    if artifact.get("verification_status") == "verified":
        candidate = state.policy_store.get_candidate(revision.get("candidate_id", ""))
        if candidate is None:
            raise HTTPException(status_code=409, detail="The recorded policy candidate is unavailable.")
        try:
            source = _checkpoint_manifest(candidate["checkpoint_id"])
        except HTTPException as error:
            raise HTTPException(status_code=409, detail="Policy checkpoint is unavailable or no longer matches its evaluation evidence.") from error
        if (
            source["_verified_digest"] != candidate["checkpoint_digest"]
            or source["run_id"] != candidate["run_id"]
            or source["checkpoint_path"] != revision["source"]["checkpoint_path"]
        ):
            raise HTTPException(status_code=409, detail="Policy checkpoint no longer matches its evaluation evidence.")
        checkpoint = source["_resolved_path"]
        evaluation_suite = candidate["suite"]
        run_plan = {
            "schema": "rl-studio-run-plan/v1",
            "description": artifact["task_summary"],
            "environment": artifact["environment"],
            "algorithm": artifact["algorithm"],
            "execution_start": source.get("execution_start"),
            "execution_identity": source.get("execution_identity"),
            "training": {
                "total_timesteps": source.get("total_timesteps"),
                "max_episodes": source.get("max_episodes"),
                "hyperparameters": source.get("hyperparameters") or {},
            },
            "evaluation": evaluation_suite,
            "source": {"run_id": source["run_id"], "checkpoint_id": candidate["checkpoint_id"], "checkpoint_digest": candidate["checkpoint_digest"]},
            "config_hash": candidate["config_hash"],
            "compiler_notices": [],
        }
    else:
        checkpoint = _revision_checkpoint(revision)
        if revision.get("evidence_provenance") == "forge_search_evaluation" or (revision.get("provenance") or {}).get("forge_id"):
            if checkpoint is not None and (revision.get("source") or {}).get("checkpoint_digest"):
                _validate_local_checkpoint(revision, checkpoint)
            evaluation_suite = {
                "protocol_revision": (revision.get("evaluation") or {}).get("protocol_revision"),
                "seeds": revision.get("seed_set") or [],
                "fitness": revision.get("fitness"),
            }
            run_plan = {
                "schema": "rl-studio-run-plan/v1",
                "description": artifact["task_summary"],
                "environment": artifact["environment"],
                "algorithm": artifact["algorithm"],
                "reward_terms": revision.get("reward_terms") or [],
                "base_reward_mode": revision.get("base_reward_mode"),
                "evaluation": evaluation_suite,
                "provenance": revision.get("provenance"),
                "compiler_notices": [],
            }
        elif revision.get("evidence_provenance") in {"local_training_evaluation", "microduck_local_rehearsal"}:
            _validate_local_checkpoint(revision, checkpoint)
            run_plan = revision["run_plan"]
            evaluation_suite = {**run_plan["evaluation"], "environment_kwargs": run_plan.get("environment_kwargs", {})}
        else:
            run_plan = compile_task_description(artifact["task_summary"], revision["seed_set"])
            evaluation_suite = run_plan["evaluation"]
    model_included = checkpoint is not None and checkpoint.is_file()
    model_path = f"model/{checkpoint.name}" if model_included else None
    reproduced_evaluations = state.policy_store.list_evaluations(artifact_id)
    manifest = {
        "schema": "rl-studio-policy-bundle/v1",
        "artifact_id": artifact["id"],
        "artifact_slug": artifact["slug"],
        "revision_id": revision["id"],
        "revision_version": revision["version"],
        "visibility": artifact["visibility"],
        "environment": artifact["environment"],
        "algorithm": artifact["algorithm"],
        "source": revision.get("source") or {},
        "model": revision.get("model"),
        "spaces": revision.get("spaces"),
        "normalization": revision.get("normalization"),
        "seed_set": revision.get("seed_set") or [],
        "compatibility": revision.get("compatibility"),
        "known_limitations": revision.get("known_limitations") or [],
        "model_included": model_included,
        "model_path": model_path,
        "run_plan_path": "run-plan.json",
        "evaluation_suite_path": "evaluation-suite.json",
    }
    if not model_included:
        manifest["model_omission_reason"] = (
            "Referenced checkpoint file is not available on this machine." if checkpoint is not None
            else "This policy revision records no checkpoint file."
        )

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("manifest.json", json.dumps(manifest, indent=2, sort_keys=True))
        bundle.writestr("run-plan.json", json.dumps(run_plan, indent=2, sort_keys=True))
        bundle.writestr("evaluation-suite.json", json.dumps(evaluation_suite, indent=2, sort_keys=True))
        bundle.writestr("evaluation.json", json.dumps(revision.get("evaluation"), indent=2, sort_keys=True))
        if reproduced_evaluations:
            bundle.writestr("evaluation-results.json", json.dumps(reproduced_evaluations[0], indent=2, sort_keys=True))
            for episode in reproduced_evaluations[0].get('episodes', []):
                name = episode.get('trajectory_file')
                if not name:
                    continue
                trajectory = Path(EVALUATION_SAVE_PATH).resolve() / Path(name).name
                if Path(name).name != name or not trajectory.is_file() or hashlib.sha256(trajectory.read_bytes()).hexdigest() != episode.get('trajectory_sha256'):
                    raise HTTPException(409, 'Evaluation trajectory is missing or changed')
                bundle.write(trajectory, 'evaluation-trajectories/' + name)
        identity = {
            'execution_start': revision.get('execution_start') or run_plan.get('execution_start'),
            'execution_identity': revision.get('execution_identity') or run_plan.get('execution_identity'),
            'training_reproduction': 'not_verified',
        }
        bundle.writestr('provenance.json', json.dumps(identity, indent=2, sort_keys=True))
        if revision.get('robustness'):
            bundle.writestr('robustness.json', json.dumps(revision['robustness'], indent=2, sort_keys=True))
            study = revision['source'].get('study_id')
            run_key = revision['source'].get('run_key')
            if study and run_key:
                from app.api.studies import _study
                study_root = _study(study)
                run_directory = (study_root / run_key).resolve()
                if not run_directory.is_relative_to(study_root):
                    raise HTTPException(409, 'Invalid study evidence path')
                for episode in revision['robustness']['episodes']:
                    trajectory = (run_directory / 'validation-trajectories' / episode['trajectory_file']).resolve()
                    if not trajectory.is_relative_to(run_directory) or not trajectory.is_file() or hashlib.sha256(trajectory.read_bytes()).hexdigest() != episode['trajectory_sha256']:
                        raise HTTPException(409, 'Policy trajectory is missing or changed')
                    bundle.write(trajectory, 'trajectories/' + trajectory.name)
        bundle.writestr("README.md", _readme(artifact))
        if model_included:
            bundle.write(checkpoint, model_path)

    filename = f"{artifact['slug']}-v{revision['version']}.zip"
    return Response(
        content=buffer.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
