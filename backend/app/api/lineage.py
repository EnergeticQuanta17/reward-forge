"""Experiment lineage, branching, and controlled-ablation contracts."""

import hashlib
import json
from typing import Any, Dict, List, Literal, Optional, Union

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from app import state
from database.lineage_store import canonical_hash

router = APIRouter()
Scalar = Union[str, int, float, bool, None]


class ContractModel(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)


class RootRequest(ContractModel):
    name: str = Field(min_length=3, max_length=120)
    hypothesis: str = Field(min_length=1, max_length=1000)
    environment_id: str = Field(min_length=1)
    algorithm_id: str = Field(min_length=1)
    config_snapshot: Dict[str, Any]
    status: Literal["draft", "queued", "running", "completed", "failed", "stopped"] = "draft"
    session_id: Optional[str] = None
    source_policy_id: Optional[str] = None
    evaluation: Optional[Dict[str, Any]] = None


class BranchRequest(ContractModel):
    name: str = Field(min_length=3, max_length=120)
    hypothesis: str = Field(min_length=10, max_length=1000)
    config_snapshot: Dict[str, Any]


class AblationRequest(ContractModel):
    name: str = Field(min_length=3, max_length=120)
    hypothesis: str = Field(min_length=10, max_length=1000)
    baseline_node_id: str = Field(min_length=1)
    parameter_path: str = Field(min_length=3, pattern=r"^[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+$")
    values: List[Scalar] = Field(min_length=2, max_length=6)


class AttachSessionRequest(ContractModel):
    session_id: str = Field(min_length=1)
    status: Literal["queued", "running", "completed", "failed", "stopped"]


class ProjectRequest(ContractModel):
    name: str = Field(min_length=3, max_length=120)
    description: str = Field(default="", max_length=1000)


def _legacy_node(session: Dict[str, Any]) -> Dict[str, Any]:
    session_id = session["session_id"]
    node_id = f"legacy_{hashlib.sha256(session_id.encode('utf-8')).hexdigest()[:12]}"
    config = {
        "environment": {"id": session.get("environment_id") or "unknown"},
        "algorithm": {"id": session.get("algorithm_name") or "unknown"},
        "training": {
            "total_timesteps": session.get("total_timesteps"),
            "hyperparameters": session.get("hyperparameters") or {},
        },
    }
    estimate = session.get("final_reward")
    return {
        "id": node_id,
        "parent_id": None,
        "root_id": node_id,
        "relation": "root",
        "legacy": True,
        "session_id": session_id,
        "source_policy_id": None,
        "ablation_study_id": None,
        "name": session.get("name") or f"{config['environment']['id']} · {config['algorithm']['id']}",
        "hypothesis": "Legacy session imported without a recorded hypothesis.",
        "environment_id": config["environment"]["id"],
        "algorithm_id": config["algorithm"]["id"],
        "config_snapshot": config,
        "config_hash": canonical_hash(config),
        "change_set": [],
        "status": session.get("status") or "completed",
        "evaluation": {"primary_metric": "final_reward", "estimate": estimate, "gate_decision": "unverified", "seed_count": None} if estimate is not None else None,
        "created_at": session.get("created_at") or "1970-01-01T00:00:00Z",
        "updated_at": session.get("updated_at") or session.get("created_at") or "1970-01-01T00:00:00Z",
    }


def _is_experiment_session(session: Dict[str, Any]) -> bool:
    return session.get("status") in {"queued", "running", "training", "paused", "completed", "failed", "stopped"} or bool(session.get("current_timestep") or session.get("episodes_completed"))


def _resolve_or_materialize_node(node_id: str) -> Optional[Dict[str, Any]]:
    node = state.lineage_store.get(node_id)
    if node is not None:
        return node
    sessions = state.session_store.list() if state.session_store is not None else []
    projected = next((candidate for candidate in map(_legacy_node, filter(_is_experiment_session, sessions)) if candidate["id"] == node_id), None)
    return state.lineage_store.materialize_legacy(projected) if projected is not None else None


_FORGE_TO_LINEAGE_STATUS = {
    "drafting": "draft", "draft": "draft", "awaiting_approval": "draft",
    "running": "running", "validating": "running", "paused": "running",
    "completed": "completed", "failed": "failed", "cancelled": "stopped",
}
_CANDIDATE_TO_LINEAGE_STATUS = {
    "draft": "draft", "validating": "queued", "queued": "queued", "training": "running",
    "evaluated": "completed", "invalid": "failed", "failed": "failed",
}


def _forge_index() -> Dict[str, Any]:
    """Map lineage root ids to the Reward Forge runs that created them (empty when unavailable)."""
    store = getattr(state, "forge_store", None)
    if store is None:
        return {}
    try:
        connection = store._connect()
        try:
            rows = connection.execute("SELECT id, lineage_root_id FROM forges WHERE lineage_root_id IS NOT NULL").fetchall()
        finally:
            connection.close()
        index: Dict[str, Any] = {}
        for row in rows:
            forge = store.get_forge(row["id"])
            if forge is not None:
                index[row["lineage_root_id"]] = forge
        return index
    except Exception:
        return {}


def _forge_link(node: Dict[str, Any], index: Dict[str, Any]):
    forge = index.get(node.get("root_id") or "")
    if forge is None:
        return None, None
    candidate = next((cand for cand in forge.candidates if cand.lineage_node_id == node["id"]), None)
    return forge, candidate


def _normalize_node(node: Dict[str, Any], index: Dict[str, Any]) -> Dict[str, Any]:
    """Fill fields that forge-created nodes were persisted without, so every node matches the API contract."""
    forge, candidate = _forge_link(node, index)
    result = dict(node)
    if not result.get("name"):
        if candidate is not None:
            result["name"] = candidate.label
        elif forge is not None and node.get("parent_id") is None:
            result["name"] = f"Reward Forge · {forge.goal}"[:120]
        else:
            result["name"] = (node.get("hypothesis") or f"{node.get('environment_id')} · {node.get('algorithm_id')}")[:120]
    status = result.get("status")
    if candidate is not None and status in (None, "draft"):
        status = _CANDIDATE_TO_LINEAGE_STATUS.get(candidate.status, status)
    elif forge is not None and node.get("parent_id") is None and not status:
        status = _FORGE_TO_LINEAGE_STATUS.get(forge.status, "draft")
    result["status"] = status or "draft"
    result.setdefault("evaluation", None)
    result.setdefault("change_set", [])
    result.setdefault("session_id", None)
    result.setdefault("source_policy_id", None)
    result.setdefault("ablation_study_id", None)
    return result


def _promoted_policy_id(candidate_id: str) -> Optional[str]:
    store = getattr(state, "policy_store", None)
    if store is None:
        return None
    try:
        for artifact in store.list():
            provenance = (artifact.get("latest_revision") or {}).get("provenance") or {}
            if provenance.get("candidate_id") == candidate_id:
                return artifact.get("id")
    except Exception:
        return None
    return None


def _forge_provenance(node: Dict[str, Any], index: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Real, persisted Reward Forge evidence for a forge-created node (never synthesized)."""
    forge, candidate = _forge_link(node, index)
    if forge is None:
        return None
    fitness = forge.contract.fitness.model_dump() if forge.contract and forge.contract.fitness else None
    result: Dict[str, Any] = {
        "forge_id": forge.id,
        "goal": forge.goal,
        "status": forge.status,
        "preset": forge.preset,
        "role": "candidate" if candidate is not None else ("root" if node.get("parent_id") is None else "other"),
        "fitness": fitness,
        "candidate_count": len(forge.candidates),
        "candidate": None,
    }
    if candidate is None:
        return result
    evaluation = candidate.evaluation or {}
    diagnostics = candidate.diagnostics.model_dump() if candidate.diagnostics else {}
    result["candidate"] = {
        "id": candidate.id,
        "label": candidate.label,
        "generation": candidate.generation,
        "status": candidate.status,
        "failure_reason": candidate.failure_reason,
        "score": candidate.score,
        "base_reward_mode": candidate.base_reward_mode,
        "terms": [term.model_dump() for term in candidate.terms],
        "promoted_policy_id": _promoted_policy_id(candidate.id),
        "evaluation": {
            "fitness_mean": evaluation.get("fitness_mean"),
            "fitness_std": evaluation.get("fitness_std"),
            "env_return_mean": evaluation.get("env_return_mean"),
            "shaped_return_mean": evaluation.get("shaped_return_mean"),
            "episode_length_mean": evaluation.get("episode_length_mean"),
            "termination_rate": evaluation.get("termination_rate"),
            "seed_count": len(evaluation.get("seeds") or []) or None,
            "video_url": evaluation.get("video_url"),
            "keyframe_urls": evaluation.get("keyframe_urls") or [],
            "evaluated_at": evaluation.get("evaluated_at"),
        } if evaluation else None,
        "success_rate": diagnostics.get("success_rate"),
        "term_share": diagnostics.get("term_share") or {},
        "train_curve": diagnostics.get("train_curve") or [],
        "flags": [flag.model_dump() for flag in candidate.flags],
    }
    return result


def _node_summary(node: Dict[str, Any], index: Dict[str, Any]) -> Dict[str, Any]:
    normalized = _normalize_node(node, index)
    _, candidate = _forge_link(node, index)
    return {
        "id": normalized["id"],
        "name": normalized["name"],
        "relation": normalized.get("relation"),
        "status": normalized["status"],
        "evaluation": normalized.get("evaluation"),
        "forge_score": candidate.score if candidate is not None else None,
    }


@router.get("/api/experiment-lineage")
async def get_lineage_tree():
    persisted = state.lineage_store.list_nodes()
    index = _forge_index()
    linked_sessions = {node.get("session_id") for node in persisted if node.get("session_id")}
    sessions = state.session_store.list() if state.session_store is not None else []
    legacy = [_legacy_node(session) for session in sessions if _is_experiment_session(session) and session.get("session_id") not in linked_sessions]
    return {"nodes": [*legacy, *(_normalize_node(node, index) for node in persisted)], "studies": state.lineage_store.list_studies()}


@router.get("/api/projects")
async def list_projects():
    return {"projects": state.lineage_store.list_projects()}


@router.post("/api/projects", status_code=201)
async def create_project(request: ProjectRequest):
    return JSONResponse(status_code=201, content=state.lineage_store.create_project(request.name, request.description))


@router.put("/api/projects/{project_id}/roots/{root_id}")
async def assign_project_root(project_id: str, root_id: str):
    if _resolve_or_materialize_node(root_id) is None:
        raise HTTPException(status_code=404, detail=f"Experiment root {root_id} not found")
    try:
        return state.lineage_store.assign_root(project_id, root_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=f"Project or experiment root {error.args[0]} not found") from error


@router.post("/api/experiment-lineage/roots", status_code=201)
async def create_lineage_root(request: RootRequest):
    try:
        node = state.lineage_store.create_root(request.model_dump())
    except Exception as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return JSONResponse(status_code=201, content=node)


@router.post("/api/ablation-studies", status_code=201)
async def create_ablation_study(request: AblationRequest):
    encoded = [json.dumps(value, sort_keys=True) for value in request.values]
    if len(set(encoded)) != len(encoded):
        raise HTTPException(status_code=422, detail="Ablation values must be unique.")
    if _resolve_or_materialize_node(request.baseline_node_id) is None:
        raise HTTPException(status_code=404, detail=f"Lineage node {request.baseline_node_id} not found")
    try:
        study = state.lineage_store.create_ablation(request.model_dump())
    except KeyError as error:
        raise HTTPException(status_code=404, detail=f"Lineage node {error.args[0]} not found") from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return JSONResponse(status_code=201, content=study)


@router.post("/api/experiment-lineage/{node_id}/branches", status_code=201)
async def create_lineage_branch(node_id: str, request: BranchRequest):
    if _resolve_or_materialize_node(node_id) is None:
        raise HTTPException(status_code=404, detail=f"Lineage node {node_id} not found")
    try:
        node = state.lineage_store.create_branch(node_id, request.model_dump())
    except KeyError as error:
        raise HTTPException(status_code=404, detail=f"Lineage node {error.args[0]} not found") from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return JSONResponse(status_code=201, content=node)


@router.post("/api/experiment-lineage/{node_id}/attach-session")
async def attach_lineage_session(node_id: str, request: AttachSessionRequest):
    try:
        return state.lineage_store.attach_session(node_id, request.session_id, request.status)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=f"Lineage node {error.args[0]} not found") from error


@router.get("/api/experiment-lineage/{node_id}")
async def get_lineage_node(node_id: str):
    node = state.lineage_store.get(node_id)
    if node is None:
        tree = await get_lineage_tree()
        node = next((item for item in tree["nodes"] if item["id"] == node_id), None)
    if node is None:
        raise HTTPException(status_code=404, detail=f"Lineage node {node_id} not found")
    nodes = state.lineage_store.list_nodes()
    by_id = {item["id"]: item for item in nodes}
    index = _forge_index()
    children = [item for item in nodes if item.get("parent_id") == node_id]
    parent = by_id.get(node.get("parent_id") or "")
    return {
        **_normalize_node(node, index),
        "child_ids": [item["id"] for item in children],
        "ancestor_ids": _ancestor_ids(node, by_id),
        "parent": _node_summary(parent, index) if parent else None,
        "children": [_node_summary(item, index) for item in children],
        "forge": _forge_provenance(node, index),
    }


def _ancestor_ids(node: Dict[str, Any], by_id: Dict[str, Dict[str, Any]]) -> List[str]:
    result: List[str] = []
    parent_id = node.get("parent_id")
    while parent_id and parent_id in by_id:
        result.insert(0, parent_id)
        parent_id = by_id[parent_id].get("parent_id")
    return result
