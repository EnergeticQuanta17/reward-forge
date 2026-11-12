import asyncio
import json
import logging
import time
from typing import Optional, List, Dict, Any, Literal
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app import state
from database.forge_store import get_forge_store
from forge.config import RL_STUDIO_AGENT_TOKEN
from forge.models import (
    GoalContractDraft,
    ReflectionDraft,
    JudgeVerdict,
    JudgeBatchVerdict,
    RewardCandidateDraft,
)
from forge.validator import validate_candidate_static

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/agent", tags=["agent-bridge"])


def _get_store():
    return getattr(state, "forge_store", None) or get_forge_store()


def _check_agent_auth(request: Request):
    """Enforce optional X-Agent-Token security header."""
    if RL_STUDIO_AGENT_TOKEN:
        token = request.headers.get("X-Agent-Token", "")
        if token != RL_STUDIO_AGENT_TOKEN:
            raise HTTPException(status_code=401, detail="Invalid agent authentication token")


class HeartbeatRequest(BaseModel):
    client_name: str
    client_version: str = "1.0.0"


class ClaimTaskRequest(BaseModel):
    claimed_by: Optional[str] = None


class SubmitTaskRequest(BaseModel):
    result: Any
    model: Optional[str] = None
    claimed_by: Optional[str] = None


MAX_SUBMIT_ATTEMPTS = 5


@router.post("/heartbeat")
async def agent_heartbeat(req: HeartbeatRequest, request: Request):
    """Register agent client heartbeat to keep capability status green."""
    _check_agent_auth(request)
    store = _get_store()
    store.record_agent_heartbeat(req.client_name, req.client_version)
    return {"ok": True, "connected": True}


@router.get("/tasks")
async def list_agent_tasks(
    request: Request,
    forge_id: Optional[str] = None,
    status: Optional[str] = None,
):
    """List pending or active tasks for MCP clients."""
    _check_agent_auth(request)
    store = _get_store()
    tasks = store.list_agent_tasks(forge_id=forge_id, status=status)
    return [t.model_dump() for t in tasks]


@router.post("/tasks/{task_id}/claim")
async def claim_agent_task(
    task_id: str,
    request: Request,
    req: Optional[ClaimTaskRequest] = None,
):
    """Claim a pending task. Returns prompts, json_schema, image paths, and instructions."""
    _check_agent_auth(request)
    store = _get_store()
    claimed_by = req.claimed_by if req and req.claimed_by else "mcp-agent"
    task = store.claim_agent_task(task_id, claimed_by=claimed_by)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found or not in pending/claimed state")

    instructions = (
        f"{task.system_prompt}\n\n"
        f"---\n\n"
        f"{task.user_prompt}\n\n"
        f"---\n"
        f"Return only an object matching `json_schema`; call `forge_submit` with it."
    )

    task_dict = task.model_dump()
    task_dict["instructions"] = instructions
    return task_dict


@router.post("/tasks/{task_id}/submit")
async def submit_agent_task(
    task_id: str,
    req: SubmitTaskRequest,
    request: Request,
):
    """
    Submit structured output for an agent task.
    Validates against:
      1. Pydantic schema
      2. Static DSL rules (for candidate-bearing outputs)
    Returns 422 with itemized error list if invalid; keeps task claimed for re-try.
    """
    _check_agent_auth(request)
    store = _get_store()
    task = store.get_agent_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    if task.status != "claimed":
        raise HTTPException(
            status_code=409 if task.status == "pending" else 400,
            detail=f"Task is in '{task.status}' state; claim it before submitting",
        )
    if req.claimed_by and task.claimed_by and req.claimed_by != task.claimed_by:
        raise HTTPException(status_code=409, detail=f"Task is claimed by '{task.claimed_by}', not '{req.claimed_by}'")

    attempts = store.increment_agent_task_attempts(task_id)

    result_raw = req.result
    result_str = json.dumps(result_raw) if isinstance(result_raw, (dict, list)) else str(result_raw)

    errors: List[str] = []
    parsed_obj = None

    # 1. Pydantic schema validation
    try:
        if task.kind == "contract":
            parsed_obj = GoalContractDraft.model_validate_json(result_str)
        elif task.kind == "reflection":
            parsed_obj = ReflectionDraft.model_validate_json(result_str)
        elif task.kind == "judge":
            # Validate against the exact schema the task was created with (no silent fallback).
            try:
                schema_title = json.loads(task.json_schema or "{}").get("title")
            except Exception:
                schema_title = None
            judge_schema = JudgeVerdict if schema_title == "JudgeVerdict" else JudgeBatchVerdict
            parsed_obj = judge_schema.model_validate_json(result_str)
        elif task.kind == "repair":
            parsed_obj = RewardCandidateDraft.model_validate_json(result_str)
        else:
            parsed_obj = json.loads(result_str)
    except Exception as val_err:
        errors.append(f"JSON schema validation error: {val_err}")

    # 2. Static DSL checks
    if parsed_obj and not errors:
        forge = store.get_forge(task.forge_id)
        env_id = forge.environment_id if forge else "CartPole-v1"
        if isinstance(parsed_obj, GoalContractDraft):
            for idx, c in enumerate(parsed_obj.candidates):
                errs = validate_candidate_static(c, env_id)
                for e in errs:
                    errors.append(f"candidates[{idx}] ('{c.label}'): {e}")
        elif isinstance(parsed_obj, ReflectionDraft):
            for idx, c in enumerate(parsed_obj.next_candidates):
                errs = validate_candidate_static(c, env_id)
                for e in errs:
                    errors.append(f"next_candidates[{idx}] ('{c.label}'): {e}")
        elif isinstance(parsed_obj, RewardCandidateDraft):
            errs = validate_candidate_static(parsed_obj, env_id)
            errors.extend(errs)

    if errors and attempts >= MAX_SUBMIT_ATTEMPTS:
        msg = f"Gave up after {attempts} invalid submissions: " + "; ".join(errors[:5])
        store.fail_agent_task(task_id, msg)
        from forge.agent_bridge import notify_task_completed, broadcast_agent_event
        notify_task_completed(task_id)
        broadcast_agent_event("forge_task_expired", {"forge_id": task.forge_id, "task_id": task_id})
        return JSONResponse(
            status_code=422,
            content={"detail": msg, "errors": errors, "attempts": attempts, "final": True},
        )

    if errors:
        return JSONResponse(
            status_code=422,
            content={
                "detail": "Task validation failed",
                "errors": errors,
                "attempts": attempts,
            },
        )

    # Success: mark completed
    store.complete_agent_task(task_id, result_str)

    # Update forge provenance if model provided
    forge = store.get_forge(task.forge_id)
    if forge:
        # Provenance comes from the client that actually claimed this task, not the latest heartbeat.
        client_str = task.claimed_by or req.claimed_by
        if not client_str:
            heartbeat = store.get_agent_heartbeat()
            client_str = (
                f"{heartbeat['client_name']} {heartbeat.get('client_version', '')}".strip() if heartbeat else "unknown-mcp-client"
            )

        forge.llm_provider = "mcp-agent"
        if req.model:
            forge.llm_model = f"{client_str} (model: {req.model})"
            forge.model_self_reported = True
        elif not forge.llm_model or forge.llm_model == "mcp-agent":
            forge.llm_model = client_str
        store.update_forge(forge)

    # Wake up waiting thread
    from forge.agent_bridge import notify_task_completed, broadcast_agent_event
    notify_task_completed(task_id)
    broadcast_agent_event("forge_task_completed", {"forge_id": task.forge_id, "task_id": task_id})

    return {"ok": True, "task_id": task_id, "status": "completed"}


@router.get("/forges/{forge_id}/wait")
async def wait_forge_agent(
    forge_id: str,
    request: Request,
    until: Literal["task", "status", "completed"] = "task",
    timeout_s: int = 240,
):
    """
    Long-poll endpoint for MCP clients: returns when a new task is pending,
    forge status changes, or forge reaches completed/failed/cancelled.
    """
    _check_agent_auth(request)
    store = _get_store()
    forge = store.get_forge(forge_id)
    if not forge:
        raise HTTPException(status_code=404, detail="Forge not found")

    initial_status = forge.status
    effective_timeout = min(300, max(1, timeout_s))
    start = time.time()

    while time.time() - start < effective_timeout:
        tasks = store.list_agent_tasks(forge_id=forge_id, status="pending")
        current_forge = store.get_forge(forge_id)
        cur_status = current_forge.status if current_forge else initial_status

        if until == "task" and tasks:
            return {
                "forge_id": forge_id,
                "status": cur_status,
                "has_pending_task": True,
                "tasks": [t.model_dump() for t in tasks],
                "timeout": False,
            }
        elif until == "status" and cur_status != initial_status:
            return {
                "forge_id": forge_id,
                "status": cur_status,
                "has_pending_task": bool(tasks),
                "tasks": [t.model_dump() for t in tasks],
                "timeout": False,
            }
        elif until == "completed" and cur_status in ("completed", "failed", "cancelled"):
            return {
                "forge_id": forge_id,
                "status": cur_status,
                "has_pending_task": bool(tasks),
                "tasks": [t.model_dump() for t in tasks],
                "timeout": False,
            }

        await asyncio.sleep(1.0)

    current_forge = store.get_forge(forge_id)
    tasks = store.list_agent_tasks(forge_id=forge_id, status="pending")
    return {
        "forge_id": forge_id,
        "status": current_forge.status if current_forge else initial_status,
        "has_pending_task": bool(tasks),
        "tasks": [t.model_dump() for t in tasks],
        "timeout": True,
    }
