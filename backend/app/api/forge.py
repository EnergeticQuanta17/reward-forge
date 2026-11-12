import asyncio
import io
import json
import logging
import os
import sqlite3
import threading
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional

from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import JSONResponse

from app import state
from core.config import VIDEO_SAVE_PATH
from database.forge_store import get_forge_store
from forge.config import (
    FORGE_LLM_PROVIDER,
    FORGE_LLM_MODEL,
    FORGE_JUDGE_ENABLED,
    FORGE_SUPPORTED_ENVS,
    PRESETS,
    PROMPT_VERSION,
    SEARCH_TIMESTEPS,
)
from forge.designer import draft_contract
from forge.models import (
    DraftForgeRequest,
    GoalContractDraft,
    RewardCandidateDraft,
    PatchContractRequest,
    ForgeRecord,
    RewardCandidate,
    Usage,
)
from forge.llm import get_llm_provider
from forge.orchestrator import get_forge_orchestrator
from forge.report import build_report_data, generate_markdown_report

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/forge", tags=["forge"])


def _check_provider_ready(engine: Optional[str] = None) -> bool:
    eng = (engine or os.getenv("FORGE_LLM_PROVIDER", FORGE_LLM_PROVIDER)).lower()
    if eng in ("fake", "agent", "mcp-agent"):
        return True
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def _broadcast_forge(event_type: str, data: Dict[str, Any]) -> None:
    from app.websocket.broadcast import broadcast_event
    broadcast_event(event_type, data)


def _random_baseline(environment_id: str, contract: Optional[GoalContractDraft]) -> Optional[float]:
    if not contract:
        return None
    try:
        from forge.validator import estimate_random_fitness
        return estimate_random_fitness(environment_id, contract.fitness)
    except Exception as e:
        logger.debug(f"Random baseline estimate failed: {e}")
        return None


def _validate_contract_candidates(candidates: List[RewardCandidateDraft], environment_id: str, fitness) -> List[Dict[str, Any]]:
    """Static DSL checks + random-action dry run. Returns FastAPI-style error items."""
    from forge.validator import validate_candidate_static, validate_candidate_dry_run

    items: List[Dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        static_errs = validate_candidate_static(cand, environment_id)
        for e in static_errs:
            items.append({"loc": ["candidates", idx], "msg": f"'{cand.label}': {e}"})
        if static_errs:
            continue
        try:
            dry_errs, _warns, _rf = validate_candidate_dry_run(cand, environment_id, fitness)
        except Exception as e:
            dry_errs = [f"dry run failed: {e}"]
        for e in dry_errs:
            items.append({"loc": ["candidates", idx], "msg": f"'{cand.label}': {e}"})
    return items


def _run_draft_in_thread(forge_id: str, goal: str, environment_id: str, candidate_count: int, engine: str):
    from app import state
    store = getattr(state, "forge_store", None) or get_forge_store()
    try:
        provider = get_llm_provider(engine, forge_id=forge_id)
        contract, usage = draft_contract(
            goal=goal,
            environment_id=environment_id,
            candidate_count=candidate_count,
            provider=provider,
        )

        forge = store.get_forge(forge_id, include_children=False)
        if not forge:
            return
        if forge.status == "cancelled":
            return

        forge.contract = contract
        forge.settings = {**(forge.settings or {}), "random_baseline_fitness": _random_baseline(environment_id, contract)}
        forge.status = "awaiting_approval"
        forge.usage.prompt_tokens += usage.prompt_tokens
        forge.usage.completion_tokens += usage.completion_tokens
        forge.usage.total_tokens += usage.total_tokens
        if usage.cost_usd is not None:
            forge.usage.cost_usd = (forge.usage.cost_usd or 0.0) + usage.cost_usd
        else:
            forge.usage.cost_usd = None

        store.update_forge(forge)
        _broadcast_forge("forge_updated", forge.model_dump())
    except sqlite3.OperationalError:
        # DB connection may have closed if running inside a temporary test harness
        pass
    except Exception as e:
        logger.error(f"Async drafting failed for {forge_id}: {e}", exc_info=True)
        try:
            forge = store.get_forge(forge_id, include_children=False)
            if forge and forge.status != "cancelled":
                forge.status = "failed"
                forge.error = f"Drafting failed: {e}"
                store.update_forge(forge)
                _broadcast_forge("forge_updated", forge.model_dump())
        except Exception:
            pass


def resume_interrupted_drafts() -> int:
    """Re-launch drafting for forges orphaned by a server restart (B25). Returns count relaunched."""
    store = get_forge_store()
    relaunched = 0
    for summary in store.list_forges():
        if summary.get("status") != "drafting":
            continue
        forge = store.get_forge(summary["id"], include_children=False)
        if not forge:
            continue
        try:
            # Old waiter threads died with the process; their tasks can never be delivered.
            store.cancel_agent_tasks_for_forge(forge.id)
            count = (forge.settings or {}).get("candidate_count") or PRESETS.get(forge.preset, PRESETS["standard"])["candidates"]
            threading.Thread(
                target=_run_draft_in_thread,
                args=(forge.id, forge.goal, forge.environment_id, count, forge.engine),
                daemon=True,
            ).start()
            relaunched += 1
            logger.info(f"Re-launched interrupted draft for {forge.id}")
        except Exception as e:
            logger.warning(f"Could not resume draft {forge.id}: {e}")
            forge.status = "failed"
            forge.error = "Drafting was interrupted by a server restart"
            store.update_forge(forge)
    return relaunched


@router.get("/capabilities")
async def get_capabilities():
    """Return configured LLM provider, judge status, supported environments, presets, and engines."""
    store = get_forge_store()
    heartbeat = store.get_agent_heartbeat()
    now_ts = datetime.now(timezone.utc).timestamp()
    agent_connected = False
    client_info = None
    if heartbeat and heartbeat.get("last_seen"):
        try:
            seen_dt = datetime.fromisoformat(heartbeat["last_seen"].replace("Z", "+00:00"))
            if now_ts - seen_dt.timestamp() <= 60.0:
                agent_connected = True
                client_info = f"{heartbeat['client_name']} {heartbeat.get('client_version', '')}".strip()
        except Exception:
            pass

    anthropic_ready = bool(os.getenv("ANTHROPIC_API_KEY"))
    provider = os.getenv("FORGE_LLM_PROVIDER", FORGE_LLM_PROVIDER).lower()
    model = (
        client_info if provider == "agent"
        else ("fake-fixture" if provider == "fake" else os.getenv("FORGE_LLM_MODEL", FORGE_LLM_MODEL))
    )

    engines = {
        "agent": {"connected": agent_connected, "client": client_info},
        "anthropic": {"ready": anthropic_ready},
        "fake": {"ready": True},
    }

    ready = (
        agent_connected if provider == "agent"
        else (True if provider == "fake" else anthropic_ready)
    )

    return {
        "provider": provider,
        "model": model,
        "judge_enabled": FORGE_JUDGE_ENABLED,
        "supported_envs": FORGE_SUPPORTED_ENVS,
        "presets": PRESETS,
        "provider_ready": ready,
        "engines": engines,
        "anthropic_model": os.getenv("FORGE_LLM_MODEL", FORGE_LLM_MODEL),
        "search_timesteps": SEARCH_TIMESTEPS,
        # Absolute path so the UI can show a copy-pasteable `claude mcp add` command.
        "mcp_server_dir": str(Path(__file__).resolve().parents[3] / "integrations" / "mcp"),
    }


@router.post("/draft")
async def create_draft(req: DraftForgeRequest):
    """Propose an approved contract draft from the user's natural language goal (asynchronously)."""
    if req.environment_id not in FORGE_SUPPORTED_ENVS:
        raise HTTPException(
            status_code=422,
            detail=f"Environment '{req.environment_id}' is not supported. Supported environments: {list(FORGE_SUPPORTED_ENVS.keys())}",
        )

    engine = req.engine or os.getenv("FORGE_LLM_PROVIDER", FORGE_LLM_PROVIDER).lower()
    if engine not in ("agent", "anthropic", "fake"):
        engine = "agent"

    if engine == "anthropic" and not os.getenv("ANTHROPIC_API_KEY"):
        raise HTTPException(
            status_code=503,
            detail="Anthropic engine requires ANTHROPIC_API_KEY set in backend/.env",
        )

    preset_name = req.preset if req.preset in PRESETS else "standard"
    preset_cfg = PRESETS[preset_name]
    candidate_count = preset_cfg["candidates"]
    total_generations = preset_cfg["generations"]

    forge_id = f"forge_{uuid.uuid4().hex[:12]}"
    store = get_forge_store()

    heartbeat = store.get_agent_heartbeat()
    client_name = heartbeat["client_name"] if heartbeat else "MCP client"
    client_ver = heartbeat.get("client_version", "") if heartbeat else ""
    client_str = f"{client_name} {client_ver}".strip()

    llm_provider = "mcp-agent" if engine == "agent" else engine
    llm_model = (
        client_str if engine == "agent"
        else ("fake-fixture" if engine == "fake" else os.getenv("FORGE_LLM_MODEL", FORGE_LLM_MODEL))
    )

    record = ForgeRecord(
        id=forge_id,
        goal=req.goal,
        environment_id=req.environment_id,
        algorithm_id=FORGE_SUPPORTED_ENVS.get(req.environment_id, "PPO"),
        preset=preset_name,
        status="drafting",
        contract=None,
        settings={"candidate_count": candidate_count},
        prompt_version=PROMPT_VERSION,
        engine=engine,
        llm_provider=llm_provider,
        llm_model=llm_model,
        current_generation=0,
        total_generations=total_generations,
        usage=Usage(cost_usd=None if engine == "agent" else 0.0),
    )

    store.create_forge(record)
    t = threading.Thread(
        target=_run_draft_in_thread,
        args=(forge_id, req.goal, req.environment_id, candidate_count, engine),
        daemon=True,
    )
    t.start()
    return record.model_dump()


@router.patch("/{forge_id}/contract")
async def patch_contract(forge_id: str, req: PatchContractRequest):
    """Edit the goal contract or candidate terms prior to starting training."""
    store = get_forge_store()
    forge = store.get_forge(forge_id)
    if not forge:
        raise HTTPException(status_code=404, detail="Forge not found")
    if forge.status != "awaiting_approval":
        raise HTTPException(status_code=400, detail="Contract cannot be edited once search has started")

    if not forge.contract:
        raise HTTPException(status_code=400, detail="Contract is empty")

    fitness = req.fitness if req.fitness is not None else forge.contract.fitness
    candidates = req.candidates if req.candidates is not None else forge.contract.candidates

    errors = await asyncio.to_thread(_validate_contract_candidates, candidates, forge.environment_id, fitness)
    if errors:
        raise HTTPException(status_code=422, detail=errors)

    fitness_changed = req.fitness is not None and req.fitness.model_dump() != forge.contract.fitness.model_dump()
    forge.contract.fitness = fitness
    forge.contract.candidates = candidates
    if fitness_changed or "random_baseline_fitness" not in (forge.settings or {}):
        baseline = await asyncio.to_thread(_random_baseline, forge.environment_id, forge.contract)
        forge.settings = {**(forge.settings or {}), "random_baseline_fitness": baseline}

    store.update_forge(forge)
    return forge.model_dump()


@router.post("/{forge_id}/start")
async def start_forge(forge_id: str):
    """Begin automated training and evaluation search."""
    store = get_forge_store()
    forge = store.get_forge(forge_id)
    if not forge:
        raise HTTPException(status_code=404, detail="Forge not found")
    if forge.status != "awaiting_approval":
        raise HTTPException(
            status_code=409,
            detail=f"Forge is '{forge.status}'; only a forge awaiting approval can be started (use resume for paused forges).",
        )

    orchestrator = get_forge_orchestrator()
    if orchestrator.is_active(forge_id):
        raise HTTPException(status_code=409, detail="Forge search loop is already running")
    await orchestrator.start(forge_id)
    updated = store.get_forge(forge_id)
    return updated.model_dump() if updated else forge.model_dump()


@router.post("/{forge_id}/pause")
async def pause_forge(forge_id: str):
    """Pause an active Forge search."""
    store = get_forge_store()
    forge = store.get_forge(forge_id)
    if not forge:
        raise HTTPException(status_code=404, detail="Forge not found")

    if forge.status not in ("running", "validating"):
        raise HTTPException(status_code=409, detail=f"Forge is '{forge.status}'; only running forges can be paused")

    orchestrator = get_forge_orchestrator()
    orchestrator.pause(forge_id)
    updated = store.get_forge(forge_id)
    return updated.model_dump() if updated else forge.model_dump()


@router.post("/{forge_id}/resume")
async def resume_forge(forge_id: str):
    """Resume a paused Forge search."""
    store = get_forge_store()
    forge = store.get_forge(forge_id)
    if not forge:
        raise HTTPException(status_code=404, detail="Forge not found")

    if forge.status != "paused":
        raise HTTPException(status_code=409, detail=f"Forge is '{forge.status}'; only paused forges can be resumed")

    orchestrator = get_forge_orchestrator()
    orchestrator.resume(forge_id)
    updated = store.get_forge(forge_id)
    return updated.model_dump() if updated else forge.model_dump()


@router.post("/{forge_id}/cancel")
async def cancel_forge(forge_id: str):
    """Cancel search and terminate background training jobs."""
    store = get_forge_store()
    forge = store.get_forge(forge_id)
    if not forge:
        raise HTTPException(status_code=404, detail="Forge not found")

    orchestrator = get_forge_orchestrator()
    await orchestrator.cancel(forge_id)
    store.cancel_agent_tasks_for_forge(forge_id)
    updated = store.get_forge(forge_id)
    return updated.model_dump() if updated else forge.model_dump()


@router.get("")
async def list_forges():
    """List summary cards of all Forge instances."""
    store = get_forge_store()
    return store.list_forges()


@router.get("/{forge_id}")
async def get_forge_detail(forge_id: str):
    """Get complete Forge details including candidates, reflections, and validation."""
    store = get_forge_store()
    forge = store.get_forge(forge_id)
    if not forge:
        raise HTTPException(status_code=404, detail="Forge not found")
    return forge.model_dump()


@router.get("/{forge_id}/candidates/{candidate_id}")
async def get_candidate_detail(forge_id: str, candidate_id: str):
    """Get single candidate telemetry, curves, and evaluation results."""
    store = get_forge_store()
    cand = store.get_candidate(forge_id, candidate_id)
    if not cand:
        raise HTTPException(status_code=404, detail="Candidate not found")
    return cand.model_dump()


def _verification_status(forge: ForgeRecord) -> str:
    """'verified' only for a real (non-fixture) design engine whose multi-seed validation is
    claim-ready and whose improvement CI excludes zero; everything else is 'exploratory'."""
    if forge.engine == "fake" or forge.llm_model == "fake-fixture":
        return "exploratory"
    if forge.status != "completed":
        return "exploratory"
    comparison = (forge.validation or {}).get("comparison") or {}
    claim_ready = bool(comparison.get("claim_ready"))
    ci = comparison.get("confidence_interval") or {}
    lower = ci.get("lower") if isinstance(ci, dict) else None
    significant = lower is not None and lower > 0
    return "verified" if claim_ready and significant else "exploratory"


@router.post("/{forge_id}/candidates/{candidate_id}/promote")
async def promote_candidate(forge_id: str, candidate_id: str):
    """Promote an evaluated candidate to the RL Studio Policy Library."""
    store = get_forge_store()
    forge = store.get_forge(forge_id)
    if not forge:
        raise HTTPException(status_code=404, detail="Forge not found")

    cand = store.get_candidate(forge_id, candidate_id)
    if not cand:
        raise HTTPException(status_code=404, detail="Candidate not found")

    if cand.status != "evaluated":
        raise HTTPException(status_code=400, detail="Only evaluated candidates can be promoted")
    if forge.status == "validating":
        raise HTTPException(status_code=409, detail="Wait for multi-seed validation to finish before promoting")

    verification_status = _verification_status(forge)

    now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    slug = f"forge-{cand.label.lower().replace(' ', '-')[:24]}-{cand.id[:6]}"
    policy_id = f"pol_{uuid.uuid4().hex[:12]}"

    # Only report numbers that were actually measured. Multi-seed validation was run for the
    # report winner only; any other candidate carries just its single-seed search evaluation.
    val = forge.validation or {}
    treat = val.get("treatment") or {}
    report_best = (build_report_data(forge).get("best_candidate") or {}).get("id")
    fitness_spec = forge.contract.fitness if forge.contract else None
    threshold = fitness_spec.success_threshold if fitness_spec else None
    if report_best == cand.id and treat.get("estimate") is not None:
        evaluation_dict = {
            "estimate": float(treat["estimate"]),
            "primary_metric": fitness_spec.description if fitness_spec else "fitness",
            "threshold": threshold,
            "gate_decision": None,
            "completed_seeds": treat.get("independent_training_runs"),
            "planned_seeds": treat.get("planned_training_runs"),
            "protocol_revision": "forge-validation-v1",
            "confidence_interval": treat.get("confidence_interval"),
        }
    else:
        search_seeds = (cand.evaluation or {}).get("seeds") or []
        evaluation_dict = {
            "estimate": float(cand.score) if cand.score is not None else None,
            "primary_metric": fitness_spec.description if fitness_spec else "fitness",
            "threshold": threshold,
            "gate_decision": None,
            "completed_seeds": 1,
            "planned_seeds": 1,
            "evaluation_episodes": len(search_seeds) or None,
            "protocol_revision": "forge-search-v1",
            "confidence_interval": None,
        }

    artifact = {
        "id": policy_id,
        "slug": slug,
        "name": f"{cand.label} ({forge.environment_id})",
        "task_summary": forge.goal,
        "environment": {
            "id": forge.environment_id,
            "revision": "gymnasium-1.2.0",
        },
        "algorithm": {
            "id": forge.algorithm_id,
            "revision": "sb3-2.7.0",
        },
        "visibility": "private",
        "verification_status": verification_status,
        "created_at": now,
        "updated_at": now,
        "latest_revision": {
            "id": f"rev_{uuid.uuid4().hex[:8]}",
            "version": 1,
            "promoted_at": now,
            "seed_set": [0],
            "source": {
                "checkpoint_digest": None,
                "study_id": None,
                "notes": f"Promoted from Reward Forge run {forge.id}",
            },
            "reward_terms": [t.model_dump() if hasattr(t, "model_dump") else t for t in cand.terms],
            "base_reward_mode": cand.base_reward_mode,
            "fitness": forge.contract.fitness.model_dump() if forge.contract else None,
            "score": cand.score,
            "evaluation": evaluation_dict,
            "validation_summary": forge.validation,
            "provenance": {
                "forge_id": forge.id,
                "candidate_id": cand.id,
                "prompt_version": forge.prompt_version,
                "llm_model": forge.llm_model,
            },
        },
    }

    try:
        policy_store = getattr(state, "policy_store", None)
        if policy_store and hasattr(policy_store, "create"):
            policy_store.create(artifact)
    except Exception as e:
        logger.warning(f"Could not persist directly to policy_store: {e}")

    return {
        "status": "promoted",
        "policy_id": policy_id,
        "artifact": artifact,
    }


@router.get("/{forge_id}/report.json")
async def get_report_json(forge_id: str):
    """Export complete Forge run as structured JSON."""
    store = get_forge_store()
    forge = store.get_forge(forge_id)
    if not forge:
        raise HTTPException(status_code=404, detail="Forge not found")
    return build_report_data(forge)


@router.get("/{forge_id}/report.md")
async def get_report_markdown(forge_id: str):
    """Export complete Forge run as clean Markdown."""
    store = get_forge_store()
    forge = store.get_forge(forge_id)
    if not forge:
        raise HTTPException(status_code=404, detail="Forge not found")
    report_data = build_report_data(forge)
    md = generate_markdown_report(report_data)
    return Response(content=md, media_type="text/markdown")


@router.get("/{forge_id}/showcase")
async def export_showcase_bundle(forge_id: str):
    """Export a self-contained showcase bundle containing report, telemetry, keyframes, and videos."""
    store = get_forge_store()
    forge = store.get_forge(forge_id)
    if not forge:
        raise HTTPException(status_code=404, detail="Forge not found")

    report_data = build_report_data(forge)
    md_content = generate_markdown_report(report_data)

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
        zip_file.writestr("report.json", json.dumps(report_data, indent=2))
        zip_file.writestr("report.md", md_content)

        # Include keyframe images and videos if present on disk
        candidates = forge.candidates or []
        for cand in candidates:
            if cand.evaluation:
                for kpath_str in cand.evaluation.get("keyframe_paths", []):
                    kpath = Path(kpath_str)
                    if kpath.is_file():
                        zip_file.write(kpath, arcname=f"media/{kpath.name}")
                vurl = cand.evaluation.get("video_url")
                if vurl:
                    vname = Path(vurl).name
                    vpath = Path(VIDEO_SAVE_PATH) / vname
                    if vpath.is_file():
                        zip_file.write(vpath, arcname=f"media/{vname}")

    buffer.seek(0)
    return Response(
        content=buffer.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename=showcase-{forge_id}.zip"},
    )


@router.delete("/{forge_id}")
async def delete_forge(forge_id: str):
    """Delete a forge run and its candidates from the database."""
    store = get_forge_store()
    deleted = store.delete_forge(forge_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Forge not found")
    return {"status": "deleted", "id": forge_id}
