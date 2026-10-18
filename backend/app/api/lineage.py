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


@router.get("/api/experiment-lineage")
async def get_lineage_tree():
    persisted = state.lineage_store.list_nodes()
    linked_sessions = {node.get("session_id") for node in persisted if node.get("session_id")}
    sessions = state.session_store.list() if state.session_store is not None else []
    legacy = [_legacy_node(session) for session in sessions if _is_experiment_session(session) and session.get("session_id") not in linked_sessions]
    return {"nodes": [*legacy, *persisted], "studies": state.lineage_store.list_studies()}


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
    return {
        **node,
        "child_ids": [item["id"] for item in nodes if item.get("parent_id") == node_id],
        "ancestor_ids": _ancestor_ids(node, {item["id"]: item for item in nodes}),
    }


def _ancestor_ids(node: Dict[str, Any], by_id: Dict[str, Dict[str, Any]]) -> List[str]:
    result: List[str] = []
    parent_id = node.get("parent_id")
    while parent_id and parent_id in by_id:
        result.insert(0, parent_id)
        parent_id = by_id[parent_id].get("parent_id")
    return result
