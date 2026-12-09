import asyncio
import io
import json
import logging
import os
import sqlite3

from forge.agent_bridge import AgentWaitAborted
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
    VALIDATION_TIMESTEPS,
)
from forge.designer import draft_contract
from forge.domain_randomization import dr_support, validate_domain_randomization, validate_halving
from forge.models import (
    DomainRandomizationSpec,
    HalvingSpec,
    DraftForgeRequest,
    GoalContractDraft,
    RewardCandidateDraft,
    PatchContractRequest,
    FitnessSpec,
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
    if eng == "local":
        return bool(_local_engine_status().get("ready"))
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def _local_engine_status() -> Dict[str, Any]:
    """Readiness of the local model provider without starting anything.

    Managed profiles are 'ready' when the server binary is on PATH (it is started on demand);
    external/Ollama profiles when their endpoint answers /v1/models.
    """
    import shutil
    try:
        from forge.local_models import judge_profile, designer_profile
        from forge.local_server import base_url_for, check_health
        judge, designer = judge_profile(), designer_profile()
    except Exception as e:
        return {"ready": False, "error": str(e)}
    out: Dict[str, Any] = {"judge": judge.label(), "designer": designer.label(), "profiles": {}}
    ready = True
    for prof in {judge.id: judge, designer.id: designer}.values():
        if prof.is_managed:
            binary = os.getenv("FORGE_LOCAL_LLAMA_SERVER", "llama-server") if prof.server == "llama.cpp" else "vllm"
            ok = bool(shutil.which(binary) or os.path.isfile(binary)) or bool(prof.command)
            out["profiles"][prof.id] = {"server": prof.server, "binary_found": ok}
        else:
            ok = check_health(base_url_for(prof), timeout=2.0, check_health_endpoint=False)
            out["profiles"][prof.id] = {"server": prof.server, "reachable": ok}
        ready = ready and ok
    out["ready"] = ready
    return out


def _local_model_label() -> str:
    try:
        from forge.local_models import judge_profile, designer_profile
        j, d = judge_profile(), designer_profile()
        return j.label() if j.id == d.id else f"designer={d.label()}, judge={j.label()}"
    except Exception as e:
        return f"local (unresolved: {e})"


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


def _run_draft_in_thread(forge_id: str, goal: str, environment_id: str, candidate_count: int, engine: str,
                         auto_start: bool = False, loop: Optional[asyncio.AbstractEventLoop] = None):
    from app import state
    store = getattr(state, "forge_store", None) or get_forge_store()
    try:
        provider = get_llm_provider(engine, forge_id=forge_id)
        try:
            rec = store.get_forge(forge_id, include_children=False)
            fixed = ((rec.settings if rec else None) or {}).get("fixed_fitness")
            contract, usage = draft_contract(
                goal=goal,
                environment_id=environment_id,
                candidate_count=candidate_count,
                provider=provider,
                fitness=FitnessSpec(**fixed) if fixed else None,
            )
        finally:
            # Local provider: free the GPU before anything else (e.g. autopilot training) starts.
            end = getattr(provider, "end_generation", None)
            if callable(end):
                try:
                    end()
                except Exception as e:
                    logger.warning(f"Releasing the local model after drafting failed: {e}")

        forge = store.get_forge(forge_id, include_children=False)
        if not forge:
            return
        if forge.status == "cancelled":
            return

        # User-chosen GPU options (validated at request time) ride in settings so a restart keeps them.
        opts = forge.settings or {}
        if opts.get("domain_randomization"):
            contract.domain_randomization = DomainRandomizationSpec(**opts["domain_randomization"])
        if opts.get("successive_halving"):
            contract.successive_halving = HalvingSpec(**opts["successive_halving"])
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

        if auto_start and loop is not None:
            errors = _validate_contract_candidates(contract.candidates, environment_id, contract.fitness)
            if errors:
                # Leave it awaiting approval so the user can fix the contract by hand.
                logger.warning(f"Autopilot for {forge_id} paused: contract needs review: {errors}")
            else:
                asyncio.run_coroutine_threadsafe(get_forge_orchestrator().start(forge_id), loop)
    except sqlite3.OperationalError:
        # DB connection may have closed if running inside a temporary test harness
        pass
    except AgentWaitAborted:
        # Server is reloading: leave the forge in "drafting"; the next process re-adopts the task.
        logger.info(f"Draft for {forge_id} paused by server shutdown; it resumes on restart")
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
            # Open agent tasks from the previous process are re-adopted by the agent bridge.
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


def _count_rq_workers() -> Optional[int]:
    """Live RQ worker count (None if Redis is unreachable), used for run-time estimates."""
    try:
        from rq import Worker
        from app import state
        qm = getattr(state, "job_queue_manager", None)
        if qm is None or getattr(qm, "redis", None) is None:
            return None
        # Count live worker hashes rather than Worker.count(): the rq:workers registry set can
        # lose members (seen in dev: 3 heartbeating workers, 1 set entry) while the workers keep
        # consuming jobs, which made the UI report 1 worker.
        live = 0
        for key in qm.redis.scan_iter(match=Worker.redis_worker_namespace_prefix + "*", count=100):
            if qm.redis.type(key) in (b"hash", "hash") and qm.redis.ttl(key) != -2:
                live += 1
        return live
    except Exception:
        return None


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
    local_status = _local_engine_status()
    model = (
        client_info if provider == "agent"
        else ("fake-fixture" if provider == "fake"
              else (_local_model_label() if provider == "local" else os.getenv("FORGE_LLM_MODEL", FORGE_LLM_MODEL)))
    )

    engines = {
        "agent": {"connected": agent_connected, "client": client_info},
        "anthropic": {"ready": anthropic_ready},
        "local": local_status,
        "fake": {"ready": True},
    }

    ready = (
        agent_connected if provider == "agent"
        else (True if provider == "fake" else (bool(local_status.get("ready")) if provider == "local" else anthropic_ready))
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
        "validation_timesteps": VALIDATION_TIMESTEPS,
        # Per GPU env: which domain-randomisation fields the env supports (only envs that support any).
        "domain_randomization_support": {e: dr_support(e) for e in FORGE_SUPPORTED_ENVS if e.startswith("Playground-")
                                         and any(dr_support(e).values())},
        "successive_halving_envs": [e for e in FORGE_SUPPORTED_ENVS if e.startswith(("Playground-", "Brax-"))],
        "workers": _count_rq_workers(),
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
    if engine not in ("agent", "anthropic", "local", "fake"):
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

    if req.fitness is not None:
        from forge.validator import validate_fitness_static
        fit_errors = await asyncio.to_thread(validate_fitness_static, req.fitness, req.environment_id)
        if fit_errors:
            raise HTTPException(status_code=422, detail=fit_errors)

    gpu_errors = validate_domain_randomization(req.domain_randomization, req.environment_id)
    gpu_errors += validate_halving(req.successive_halving, req.environment_id, candidate_count)
    if gpu_errors:
        raise HTTPException(status_code=422, detail=gpu_errors)

    forge_id = f"forge_{uuid.uuid4().hex[:12]}"
    store = get_forge_store()

    heartbeat = store.get_agent_heartbeat()
    client_name = heartbeat["client_name"] if heartbeat else "MCP client"
    client_ver = heartbeat.get("client_version", "") if heartbeat else ""
    client_str = f"{client_name} {client_ver}".strip()

    llm_provider = "mcp-agent" if engine == "agent" else engine
    llm_model = (
        client_str if engine == "agent"
        else ("fake-fixture" if engine == "fake"
              else (_local_model_label() if engine == "local" else os.getenv("FORGE_LLM_MODEL", FORGE_LLM_MODEL)))
    )

    record = ForgeRecord(
        id=forge_id,
        goal=req.goal,
        environment_id=req.environment_id,
        algorithm_id=FORGE_SUPPORTED_ENVS.get(req.environment_id, "PPO"),
        preset=preset_name,
        status="drafting",
        contract=None,
        settings={"candidate_count": candidate_count, "auto_iterate": bool(req.auto_start),
                  **({"fixed_fitness": req.fitness.model_dump()} if req.fitness is not None else {}),
                  **({"domain_randomization": req.domain_randomization.model_dump()}
                     if req.domain_randomization and not req.domain_randomization.is_empty() else {}),
                  **({"successive_halving": req.successive_halving.model_dump()}
                     if req.successive_halving and req.successive_halving.enabled else {})},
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
        args=(forge_id, req.goal, req.environment_id, candidate_count, engine,
              req.auto_start, asyncio.get_running_loop()),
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

    if req.candidates is None:
        # Fitness-only edit: draft candidates are validated and repaired by the orchestrator when the search
        # starts (a local model often guesses obs indices that do not exist on GPU envs), so only the fitness
        # itself is checked here.
        from forge.validator import validate_fitness_static
        errors = [{"loc": ["fitness"], "msg": m}
                  for m in await asyncio.to_thread(validate_fitness_static, fitness, forge.environment_id)]
    else:
        errors = await asyncio.to_thread(_validate_contract_candidates, candidates, forge.environment_id, fitness)
    if errors:
        raise HTTPException(status_code=422, detail=errors)

    n_cands = (forge.settings or {}).get("candidate_count") or PRESETS.get(forge.preset, PRESETS["standard"])["candidates"]
    gpu_errors = validate_domain_randomization(req.domain_randomization, forge.environment_id)
    gpu_errors += validate_halving(req.successive_halving, forge.environment_id, n_cands)
    if gpu_errors:
        raise HTTPException(status_code=422, detail=gpu_errors)
    if req.domain_randomization is not None:
        forge.contract.domain_randomization = None if req.domain_randomization.is_empty() else req.domain_randomization
    if req.successive_halving is not None:
        forge.contract.successive_halving = req.successive_halving if req.successive_halving.enabled else None
    if req.training_timesteps is not None:
        forge.contract.training_timesteps = req.training_timesteps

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

    # Bind the record to the candidate's real checkpoint only when the run artifact on disk
    # still hashes to the checkpoint that produced the evaluation above; otherwise leave the
    # checkpoint fields absent rather than pointing at a file we cannot vouch for.
    checkpoint_digest = (cand.evaluation or {}).get("checkpoint_sha256")
    checkpoint_source: Dict[str, Any] = {}
    if checkpoint_digest:
        from training.run_artifacts import RunArtifacts
        for session_id in cand.session_ids:
            run = RunArtifacts().latest(session_id)
            if run and run.get("model_available") and run.get("model_sha256") == checkpoint_digest:
                checkpoint_source = {
                    "checkpoint_digest": checkpoint_digest,
                    "checkpoint_path": "model.zip",
                    "run_id": run["run_id"],
                    "run_artifact": {"session_id": session_id, "run_id": run["run_id"]},
                }
                break
    search_episodes = len((cand.evaluation or {}).get("episodes") or [])
    known_limitations = [
        "Reward discovered by Reward Forge; the checkpoint was trained once (single training seed) during search."
        if evaluation_dict["protocol_revision"] == "forge-search-v1"
        else "Multi-seed validation covers this candidate's reward; the stored checkpoint is the single search-phase run.",
        f"Search score is the contract fitness over {search_episodes} deterministic evaluation episodes, not the environment's native return."
        if search_episodes else "Search score is the contract fitness, not the environment's native return.",
    ]
    if not checkpoint_source:
        known_limitations.append("No checkpoint file matching the evaluated weights was found at promotion time.")
    try:
        import stable_baselines3
        sb3_version = stable_baselines3.__version__
    except Exception:  # pragma: no cover - SB3 is a hard dependency of training
        sb3_version = None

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
            # Evaluation seeds the stored checkpoint was actually scored on during search.
            "seed_set": list((cand.evaluation or {}).get("seeds") or [0]),
            "evidence_provenance": "forge_search_evaluation",
            "source": {
                "checkpoint_digest": None,
                "study_id": None,
                "notes": f"Promoted from Reward Forge run {forge.id}",
                **checkpoint_source,
            },
            **({"model": {
                "format": "stable-baselines3-zip",
                "framework": "Stable-Baselines3",
                "framework_version": sb3_version,
            }} if checkpoint_source else {}),
            "known_limitations": known_limitations,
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
    # Static players need every candidate's score/media, not just the winner.
    report_data["candidates"] = [
        {
            "id": c.id,
            "generation": c.generation,
            "label": c.label,
            "strategy": c.strategy,
            "status": c.status,
            "score": c.score,
            "flags": [f.model_dump() for f in (c.flags or [])],
            "evaluation": {
                k: (c.evaluation or {}).get(k)
                for k in ("video_url", "keyframe_urls", "env_return_mean", "episode_length_mean", "termination_rate")
            } if c.evaluation else None,
        }
        for c in (forge.candidates or [])
    ]

    def _video_file(url):
        if not url:
            return None
        vpath = Path(VIDEO_SAVE_PATH) / Path(url).name
        return vpath if vpath.is_file() else None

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
                vpath = _video_file(cand.evaluation.get("video_url"))
                if vpath:
                    zip_file.write(vpath, arcname=f"media/{vpath.name}")

        # Baseline vs winner validation rollouts for the side-by-side comparison
        for arm in ("baseline", "treatment"):
            vpath = _video_file(((forge.validation or {}).get(arm) or {}).get("video_url"))
            if vpath:
                zip_file.write(vpath, arcname=f"media/{vpath.name}")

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
