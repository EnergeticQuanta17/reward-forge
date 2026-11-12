import asyncio
import io
import json
import logging
import os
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
)
from forge.designer import draft_contract
from forge.models import (
    DraftForgeRequest,
    PatchContractRequest,
    ForgeRecord,
    RewardCandidate,
)
from forge.orchestrator import get_forge_orchestrator
from forge.report import build_report_data, generate_markdown_report

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/forge", tags=["forge"])


def _check_provider_ready() -> bool:
    provider = os.getenv("FORGE_LLM_PROVIDER", FORGE_LLM_PROVIDER).lower()
    if provider == "fake":
        return True
    return bool(os.getenv("ANTHROPIC_API_KEY"))


@router.get("/capabilities")
async def get_capabilities():
    """Return configured LLM provider, judge status, supported environments, and presets."""
    ready = _check_provider_ready()
    provider = os.getenv("FORGE_LLM_PROVIDER", FORGE_LLM_PROVIDER).lower()
    model = "fake-fixture" if provider == "fake" else os.getenv("FORGE_LLM_MODEL", FORGE_LLM_MODEL)
    return {
        "provider": provider,
        "model": model,
        "judge_enabled": FORGE_JUDGE_ENABLED,
        "supported_envs": FORGE_SUPPORTED_ENVS,
        "presets": PRESETS,
        "provider_ready": ready,
    }


@router.post("/draft")
async def create_draft(req: DraftForgeRequest):
    """Propose an approved contract draft from the user's natural language goal."""
    if req.environment_id not in FORGE_SUPPORTED_ENVS:
        raise HTTPException(
            status_code=422,
            detail=f"Environment '{req.environment_id}' is not supported. Supported environments: {list(FORGE_SUPPORTED_ENVS.keys())}",
        )

    if not _check_provider_ready():
        raise HTTPException(
            status_code=503,
            detail="LLM provider is not ready. Set ANTHROPIC_API_KEY or configure FORGE_LLM_PROVIDER=fake in backend.",
        )

    preset_name = req.preset if req.preset in PRESETS else "standard"
    preset_cfg = PRESETS[preset_name]
    candidate_count = preset_cfg["candidates"]
    total_generations = preset_cfg["generations"]

    provider = os.getenv("FORGE_LLM_PROVIDER", FORGE_LLM_PROVIDER).lower()
    llm_model = "fake-fixture" if provider == "fake" else os.getenv("FORGE_LLM_MODEL", FORGE_LLM_MODEL)

    try:
        contract, usage = await asyncio.to_thread(
            draft_contract,
            goal=req.goal,
            environment_id=req.environment_id,
            candidate_count=candidate_count,
        )
    except Exception as e:
        logger.error(f"Failed to draft contract: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to generate contract draft: {e}")

    forge_id = f"forge_{uuid.uuid4().hex[:12]}"
    record = ForgeRecord(
        id=forge_id,
        goal=req.goal,
        environment_id=req.environment_id,
        algorithm_id=FORGE_SUPPORTED_ENVS.get(req.environment_id, "PPO"),
        preset=preset_name,
        status="awaiting_approval",
        contract=contract,
        settings={"candidate_count": candidate_count},
        prompt_version=PROMPT_VERSION,
        llm_provider=provider,
        llm_model=llm_model,
        current_generation=0,
        total_generations=total_generations,
        usage=usage,
    )

    store = get_forge_store()
    store.create_forge(record)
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

    if req.fitness is not None:
        forge.contract.fitness = req.fitness
    if req.candidates is not None:
        forge.contract.candidates = req.candidates

    store.update_forge(forge)
    return forge.model_dump()


@router.post("/{forge_id}/start")
async def start_forge(forge_id: str):
    """Begin automated training and evaluation search."""
    store = get_forge_store()
    forge = store.get_forge(forge_id)
    if not forge:
        raise HTTPException(status_code=404, detail="Forge not found")

    orchestrator = get_forge_orchestrator()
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

    now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    slug = f"forge-{cand.label.lower().replace(' ', '-')[:24]}-{cand.id[:6]}"
    policy_id = f"pol_{uuid.uuid4().hex[:12]}"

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
        "verification_status": "verified",
        "created_at": now,
        "updated_at": now,
        "latest_revision": {
            "id": f"rev_{uuid.uuid4().hex[:8]}",
            "version": 1,
            "promoted_at": now,
            "reward_terms": [t.model_dump() if hasattr(t, "model_dump") else t for t in cand.terms],
            "base_reward_mode": cand.base_reward_mode,
            "fitness": forge.contract.fitness.model_dump() if forge.contract else None,
            "score": cand.score,
            "evaluation": cand.evaluation,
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
