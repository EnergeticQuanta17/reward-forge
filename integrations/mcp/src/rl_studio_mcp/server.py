import asyncio
import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import httpx
from mcp.server.fastmcp import FastMCP, Image, Context

logger = logging.getLogger("rl-studio-mcp")

RL_STUDIO_URL = os.getenv("RL_STUDIO_URL", "http://localhost:8000").rstrip("/")
RL_STUDIO_STUDIO_URL = os.getenv("RL_STUDIO_STUDIO_URL", "http://localhost:8080").rstrip("/")
RL_STUDIO_AGENT_TOKEN = os.getenv("RL_STUDIO_AGENT_TOKEN", "")

# Real values come from the MCP `initialize` clientInfo, captured on the first tool call.
_client_info = {"name": "unknown-mcp-client", "version": ""}
_client_factory = None


def _get_headers() -> Dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if RL_STUDIO_AGENT_TOKEN:
        headers["X-Agent-Token"] = RL_STUDIO_AGENT_TOKEN
    return headers


def _get_http_client() -> httpx.AsyncClient:
    if _client_factory is not None:
        return _client_factory()
    return httpx.AsyncClient(base_url=RL_STUDIO_URL, headers=_get_headers(), timeout=60.0)


def _client_label() -> str:
    return f"{_client_info['name']} {_client_info['version']}".strip()


async def _send_heartbeat() -> None:
    try:
        async with httpx.AsyncClient(base_url=RL_STUDIO_URL, headers=_get_headers(), timeout=10.0) as client:
            await client.post(
                "/api/agent/heartbeat",
                json={"client_name": _client_info["name"], "client_version": _client_info["version"]},
            )
    except Exception as e:
        logger.debug("Heartbeat ping failed: %s", e)


async def _heartbeat_loop():
    """Periodic heartbeat to keep backend agent capability indicator green."""
    while True:
        await _send_heartbeat()
        await asyncio.sleep(20.0)


@asynccontextmanager
async def app_lifespan(server: FastMCP):
    heartbeat_task = asyncio.create_task(_heartbeat_loop())
    try:
        yield
    finally:
        heartbeat_task.cancel()
        try:
            await heartbeat_task
        except asyncio.CancelledError:
            pass


mcp = FastMCP(
    name="rl-studio",
    instructions="Drive RL Studio Reward Forge runs: create forges, draft contracts, review reflections, evaluate judge tasks, and summarize final reports.",
    lifespan=app_lifespan,
)


def _record_client_info(ctx: Optional[Context]) -> None:
    if ctx and hasattr(ctx, "_request_context") and ctx._request_context:
        session = getattr(ctx._request_context, "session", None)
        if session:
            params = getattr(session, "client_params", None)
            if params and getattr(params, "clientInfo", None):
                info = params.clientInfo
                name = getattr(info, "name", None) or "unknown-mcp-client"
                version = getattr(info, "version", None) or ""
                if (name, version) != (_client_info["name"], _client_info["version"]):
                    _client_info["name"] = name
                    _client_info["version"] = version
                    # Push the real identity right away instead of waiting for the next periodic ping.
                    try:
                        asyncio.get_running_loop().create_task(_send_heartbeat())
                    except RuntimeError:
                        pass


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@mcp.tool()
async def rl_studio_status(ctx: Context = None) -> str:
    """
    Check RL Studio system status: LLM engines, supported gym environments, presets, active forges, and web studio URL.
    """
    _record_client_info(ctx)
    async with _get_http_client() as client:
        cap_res = await client.get("/api/forge/capabilities")
        if cap_res.status_code != 200:
            return f"Error connecting to RL Studio at {RL_STUDIO_URL}: {cap_res.status_code} {cap_res.text}"
        caps = cap_res.json()

        forges_res = await client.get("/api/forge")
        forges = forges_res.json() if forges_res.status_code == 200 else []

    active_forges = [f for f in forges if f.get("status") in ("drafting", "awaiting_approval", "running", "paused")]
    envs = caps.get("supported_envs", {})
    engines = caps.get("engines", {})

    lines = [
        "## RL Studio Status",
        f"- **Studio URL:** {RL_STUDIO_STUDIO_URL}/forge",
        f"- **Backend API:** {RL_STUDIO_URL}",
        f"- **Active Forges:** {len(active_forges)}",
    ]
    for f in active_forges:
        lines.append(f"  - `{f.get('id')}`: {f.get('goal')} ({f.get('environment_id')}, status: {f.get('status')})")

    lines.append("\n### Configured Engines")
    for eng_name, eng_cfg in engines.items():
        ready = eng_cfg.get("ready") or eng_cfg.get("connected")
        detail = eng_cfg.get("client") or ("Ready" if ready else "Not configured")
        lines.append(f"- **{eng_name}:** {'[Available]' if ready else '[Unavailable]'} ({detail})")

    lines.append("\n### Supported Environments")
    for env_id, algo in envs.items():
        lines.append(f"- `{env_id}` ({algo})")

    return "\n".join(lines)


@mcp.tool()
async def forge_create(
    goal: str,
    environment_id: str,
    preset: str = "quick",
    auto_start: bool = True,
    ctx: Context = None,
) -> str:
    """
    Create a new Reward Forge run for an environment with a natural language goal.
    Creates the forge, registers an initial drafting task, and immediately claims the task so you can design the reward contract.
    With auto_start=True (default) training starts as soon as you submit a valid contract (no forge_approve needed)
    and extra generations run until the success threshold is met. Pass auto_start=False to require forge_approve.
    """
    _record_client_info(ctx)
    async with _get_http_client() as client:
        payload = {
            "goal": goal,
            "environment_id": environment_id,
            "preset": preset,
            "engine": "agent",
            "auto_start": auto_start,
        }
        res = await client.post("/api/forge/draft", json=payload)
        if res.status_code != 200:
            return f"Failed to create forge: HTTP {res.status_code} - {res.text}"
        forge = res.json()
        forge_id = forge["id"]

        # Wait briefly for contract task to be registered and claim it
        claimed_task = None
        for _ in range(15):
            tasks_res = await client.get(f"/api/agent/tasks?forge_id={forge_id}&status=pending")
            if tasks_res.status_code == 200:
                tasks = tasks_res.json()
                if tasks:
                    claim_res = await client.post(
                        f"/api/agent/tasks/{tasks[0]['id']}/claim",
                        json={"claimed_by": _client_label()},
                    )
                    if claim_res.status_code == 200:
                        claimed_task = claim_res.json()
                        break
            await asyncio.sleep(0.5)

    studio_url = f"{RL_STUDIO_STUDIO_URL}/forge/{forge_id}"
    header = (
        f"Reward Forge `{forge_id}` created!\n"
        f"Studio URL: {studio_url}\n"
        f"Environment: {environment_id}\n"
        f"Goal: {goal}\n\n"
    )

    if not claimed_task:
        return (
            header +
            "Forge created with status='drafting'. Use `forge_next_task(forge_id)` to claim the contract drafting task once ready."
        )

    task_id = claimed_task["id"]
    instructions = claimed_task.get("instructions", "")
    schema = claimed_task.get("json_schema", "{}")

    return (
        header +
        f"### Initial Task Claimed: Contract Drafting (`{task_id}`)\n\n"
        f"{instructions}\n\n"
        f"### JSON Schema:\n```json\n{schema}\n```\n\n"
        f"Return only an object matching this schema and call `forge_submit(task_id='{task_id}', result=...)` with it."
    )


@mcp.tool()
async def forge_next_task(forge_id: str, ctx: Context = None) -> list:
    """
    Claim the oldest pending task for a forge run (contract drafting, generation reflection, repair, or visual judge).
    Returns instructions, JSON schema, and attaches keyframe images when evaluating visual judge tasks.
    """
    _record_client_info(ctx)
    async with _get_http_client() as client:
        tasks_res = await client.get(f"/api/agent/tasks?forge_id={forge_id}&status=pending")
        if tasks_res.status_code != 200:
            return [f"Error querying tasks: HTTP {tasks_res.status_code} - {tasks_res.text}"]

        tasks = tasks_res.json()
        if not tasks:
            return [f"No pending tasks for forge `{forge_id}`. Use `forge_wait` to wait for the next task."]

        oldest_task = tasks[0]
        task_id = oldest_task["id"]

        claim_res = await client.post(
            f"/api/agent/tasks/{task_id}/claim",
            json={"claimed_by": _client_label()},
        )
        if claim_res.status_code != 200:
            return [f"Failed to claim task `{task_id}`: HTTP {claim_res.status_code} - {claim_res.text}"]

        task = claim_res.json()

    task_id = task["id"]
    kind = task["kind"]
    instructions = task.get("instructions", "")
    schema = task.get("json_schema", "{}")
    image_paths = task.get("image_paths", [])

    text_content = (
        f"### Claimed Task: `{kind}` (`{task_id}`)\n"
        f"Forge: `{forge_id}`\n\n"
        f"{instructions}\n\n"
        f"### JSON Schema:\n```json\n{schema}\n```\n\n"
        f"When ready, call `forge_submit(task_id='{task_id}', result=...)`."
    )

    contents: List[Union[str, Image]] = [text_content]
    for img_path in image_paths:
        p = Path(img_path)
        if p.is_file():
            try:
                contents.append(Image(path=str(p)))
            except Exception as e:
                logger.debug("Could not attach image %s: %s", img_path, e)

    return contents


@mcp.tool()
async def forge_submit(
    task_id: str,
    result: Dict[str, Any],
    model: Optional[str] = None,
    ctx: Context = None,
) -> str:
    """
    Submit structured JSON for a claimed task.
    Validates output against schema and static domain constraints (obs/action bounds, term limits).
    On 422 errors, relays itemized error messages so you can fix and resubmit without losing the claim.

    For contract tasks, write `interpretation` as 3-5 terse bullet lines, one per line, each
    `- Label: phrase` (at most ~12 words), using labels Goal / Success / Exploit / Constraint / Note,
    e.g. "- Goal: run in -x direction, torso upright\\n- Exploit: flipping onto back doesn't count".
    """
    _record_client_info(ctx)
    payload: Dict[str, Any] = {"result": result, "claimed_by": _client_label()}
    if model:
        payload["model"] = model

    async with _get_http_client() as client:
        res = await client.post(f"/api/agent/tasks/{task_id}/submit", json=payload)
        if res.status_code == 200:
            return f"Task `{task_id}` successfully submitted and verified! The forge run will now proceed."

        if res.status_code == 422:
            data = res.json()
            errors = data.get("errors", [])
            err_text = "\n".join(f"- {e}" for e in errors)
            attempts = data.get("attempts", 1)
            return (
                f"Validation failed (Attempt {attempts}):\n"
                f"{err_text}\n\n"
                f"The task remains claimed by you. Please correct the errors in your payload and call `forge_submit` again."
            )

        return f"Failed to submit task `{task_id}`: HTTP {res.status_code} - {res.text}"


@mcp.tool()
async def forge_approve(forge_id: str, ctx: Context = None) -> str:
    """
    Approve the drafted contract and start candidate training for the forge run.
    WARNING: You must show the contract to the user and ask for their approval before calling this tool,
    unless the user explicitly instructed you to run unattended.
    """
    _record_client_info(ctx)
    async with _get_http_client() as client:
        res = await client.post(f"/api/forge/{forge_id}/start")
        if res.status_code != 200:
            return f"Failed to start training for forge `{forge_id}`: HTTP {res.status_code} - {res.text}"

    studio_url = f"{RL_STUDIO_STUDIO_URL}/forge/{forge_id}"
    return (
        f"Forge `{forge_id}` approved and training has started!\n"
        f"Live dashboard: {studio_url}\n\n"
        f"Call `forge_wait(forge_id='{forge_id}', until='task')` to wait for reflection and visual judge tasks as training progresses."
    )


@mcp.tool()
async def forge_wait(
    forge_id: str,
    until: str = "task",
    timeout_s: int = 240,
    ctx: Context = None,
) -> str:
    """
    Long-poll the backend until a new task arrives, the forge status changes, or training completes.
    Arguments:
      - until: 'task' (wait for next reasoning task, default), 'status' (status change), or 'completed' (wait until final completion).
      - timeout_s: timeout in seconds (default 240, max 300).
    """
    _record_client_info(ctx)
    async with _get_http_client() as client:
        # The dev backend hot-reloads on code edits; ride out short 5xx/connection blips.
        res = None
        for attempt in range(4):
            try:
                res = await client.get(
                    f"/api/agent/forges/{forge_id}/wait",
                    params={"until": until, "timeout_s": min(300, max(1, timeout_s))},
                    timeout=float(timeout_s + 10),
                )
            except httpx.TransportError:
                res = None
            if res is not None and res.status_code < 500:
                break
            await asyncio.sleep(3 * (attempt + 1))
        if res is None:
            return f"Error while waiting for forge `{forge_id}`: backend unreachable"
        if res.status_code != 200:
            return f"Error while waiting for forge `{forge_id}`: HTTP {res.status_code} - {res.text}"

        data = res.json()

    if data.get("has_pending_task"):
        tasks = data.get("tasks", [])
        kind = tasks[0]["kind"] if tasks else "reasoning"
        return f"New task pending for forge `{forge_id}` ({kind}). Call `forge_next_task(forge_id='{forge_id}')` to claim and inspect."

    status = data.get("status", "unknown")
    if status in ("completed", "failed", "cancelled"):
        return f"Forge `{forge_id}` reached terminal status: **{status}**. Call `forge_status` or `forge_report` for details."

    if data.get("timeout"):
        return f"Wait timed out after {timeout_s}s. Forge status is '{status}'. Call `forge_wait` again to continue waiting."

    return f"Forge `{forge_id}` updated. Current status: '{status}'."


@mcp.tool()
async def forge_status(forge_id: str, ctx: Context = None) -> str:
    """
    Retrieve current status, generation progress, candidate fitness table, flags, and reflections for a forge run.
    """
    _record_client_info(ctx)
    async with _get_http_client() as client:
        res = await client.get(f"/api/forge/{forge_id}")
        if res.status_code != 200:
            return f"Error fetching forge `{forge_id}`: HTTP {res.status_code} - {res.text}"
        forge = res.json()

    lines = [
        f"## Forge `{forge_id}`",
        f"- **Goal:** {forge.get('goal')}",
        f"- **Environment:** {forge.get('environment_id')} ({forge.get('algorithm_id')})",
        f"- **Status:** {forge.get('status')}",
        f"- **Generation:** {forge.get('current_generation')}/{forge.get('total_generations')}",
        f"- **Engine:** {forge.get('engine')} ({forge.get('llm_provider')}, model: {forge.get('llm_model') or 'standard'})",
    ]

    candidates = forge.get("candidates", [])
    if candidates:
        lines.append("\n### Evaluated Candidates")
        lines.append("| Candidate | Status | Fitness | Flags | Strategy |")
        lines.append("|---|---|---|---|---|")
        for c in candidates:
            score = f"{c.get('score'):.2f}" if c.get("score") is not None else "—"
            flags = ", ".join(f["code"] for f in c.get("flags", [])) if c.get("flags") else "clean"
            lines.append(f"| {c.get('label')} | {c.get('status')} | {score} | {flags} | {c.get('strategy')} |")

    reflections = forge.get("reflections", [])
    if reflections:
        latest = reflections[-1]
        lines.append(f"\n### Latest Reflection (Gen {int(latest.get('generation') or 0) + 1})")
        lines.append(latest.get("analysis", ""))

    return "\n".join(lines)


@mcp.tool()
async def forge_candidate(forge_id: str, candidate_id: str, ctx: Context = None) -> list:
    """
    Inspect a specific candidate's terms, evaluation diagnostics, reward hacking flags, and keyframes.
    """
    _record_client_info(ctx)
    async with _get_http_client() as client:
        res = await client.get(f"/api/forge/{forge_id}/candidates/{candidate_id}")
        if res.status_code != 200:
            return [f"Error fetching candidate `{candidate_id}`: HTTP {res.status_code} - {res.text}"]
        cand = res.json()

    terms = cand.get("terms", [])
    terms_fmt = "\n".join(f"- `{t.get('name')}`: `{t.get('expression')}` (weight: {t.get('weight')}, intent: {t.get('intent')})" for t in terms)

    diag = cand.get("diagnostics") or {}
    flags = cand.get("flags") or []
    flags_fmt = "\n".join(f"- **{f.get('code')}** ({f.get('severity')}): {f.get('evidence')}" for f in flags) if flags else "None detected."

    text = (
        f"## Candidate: {cand.get('label')} (`{cand.get('id')}`)\n"
        f"**Strategy:** {cand.get('strategy')}\n"
        f"**Status:** {cand.get('status')} | **Score:** {cand.get('score')}\n\n"
        f"### Reward Terms\n{terms_fmt}\n\n"
        f"### Diagnostics\n"
        f"- Mean Fitness: {(diag.get('fitness_mean') or 0.0):.2f}\n"
        f"- Mean Environment Return: {(diag.get('env_return_mean') or 0.0):.2f}\n"
        f"- Episode Length: {(diag.get('episode_length_mean') or 0.0):.1f}\n\n"
        f"### Reward Hacking Flags\n{flags_fmt}"
    )

    contents: List[Union[str, Image]] = [text]
    eval_data = cand.get("evaluation") or {}
    for kp in eval_data.get("keyframe_paths", []):
        p = Path(kp)
        if p.is_file():
            try:
                contents.append(Image(path=str(p)))
            except Exception:
                pass

    return contents


@mcp.tool()
async def forge_report(forge_id: str, ctx: Context = None) -> str:
    """
    Fetch the full Markdown report and scientific findings for a completed forge run.
    """
    _record_client_info(ctx)
    async with _get_http_client() as client:
        res = await client.get(f"/api/forge/{forge_id}/report.md")
        if res.status_code == 200:
            return res.text
        # Fallback to report.json
        res_json = await client.get(f"/api/forge/{forge_id}/report.json")
        if res_json.status_code == 200:
            return json.dumps(res_json.json(), indent=2)
        return f"Failed to retrieve report for forge `{forge_id}`: HTTP {res.status_code}"


@mcp.tool()
async def forge_cancel(forge_id: str, ctx: Context = None) -> str:
    """
    Cancel an active or queued forge run.
    """
    _record_client_info(ctx)
    async with _get_http_client() as client:
        res = await client.post(f"/api/forge/{forge_id}/cancel")
        if res.status_code == 200:
            return f"Forge `{forge_id}` has been cancelled."
        return f"Failed to cancel forge `{forge_id}`: HTTP {res.status_code} - {res.text}"


def main():
    """Main CLI entrypoint for stdio transport."""
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
