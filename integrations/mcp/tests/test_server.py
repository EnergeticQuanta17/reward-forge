import json
import json
import tempfile
import pytest
import httpx
from mcp.types import TextContent, ImageContent

from rl_studio_mcp.server import mcp
import rl_studio_mcp.server as server_module


def get_contents(res):
    """Normalize return value from mcp.call_tool."""
    if isinstance(res, tuple):
        return res[0]
    return res


@pytest.mark.asyncio
async def test_tool_listing():
    tools = await mcp.list_tools()
    tool_names = {t.name for t in tools}
    expected = {
        "rl_studio_status",
        "forge_create",
        "forge_next_task",
        "forge_submit",
        "forge_approve",
        "forge_wait",
        "forge_status",
        "forge_candidate",
        "forge_report",
        "forge_cancel",
    }
    assert expected.issubset(tool_names)


@pytest.mark.asyncio
async def test_rl_studio_status(monkeypatch):
    def handler(request: httpx.Request):
        if request.url.path == "/api/forge/capabilities":
            return httpx.Response(
                200,
                json={
                    "supported_envs": {"CartPole-v1": "PPO"},
                    "engines": {"agent": {"connected": True, "client": "claude-code 2.0.0"}},
                },
            )
        elif request.url.path == "/api/forge":
            return httpx.Response(
                200,
                json=[{"id": "forge_cp", "goal": "Balance pole", "environment_id": "CartPole-v1", "status": "running"}],
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(server_module, "_client_factory", lambda: httpx.AsyncClient(transport=transport, base_url="http://localhost:8000"))

    res = get_contents(await mcp.call_tool("rl_studio_status", {}))
    assert len(res) == 1
    assert isinstance(res[0], TextContent)
    assert "CartPole-v1" in res[0].text
    assert "forge_cp" in res[0].text
    assert "Active Forges" in res[0].text


@pytest.mark.asyncio
async def test_forge_create_flow(monkeypatch):
    drafts = []

    def handler(request: httpx.Request):
        if request.url.path == "/api/forge/draft" and request.method == "POST":
            drafts.append(json.loads(request.content))
            return httpx.Response(
                200,
                json={"id": "forge_abc", "status": "drafting", "goal": "Balance pole"},
            )
        elif request.url.path == "/api/agent/tasks" and request.method == "GET":
            return httpx.Response(
                200,
                json=[{"id": "task_contract_1", "kind": "contract", "status": "pending"}],
            )
        elif request.url.path == "/api/agent/tasks/task_contract_1/claim" and request.method == "POST":
            return httpx.Response(
                200,
                json={
                    "id": "task_contract_1",
                    "kind": "contract",
                    "status": "claimed",
                    "instructions": "Draft a contract for CartPole.",
                    "json_schema": '{"type": "object"}',
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(server_module, "_client_factory", lambda: httpx.AsyncClient(transport=transport, base_url="http://localhost:8000"))

    res = get_contents(
        await mcp.call_tool(
            "forge_create",
            {"goal": "Balance pole", "environment_id": "CartPole-v1", "preset": "quick"},
        )
    )
    assert len(res) == 1
    text = res[0].text
    assert "forge_abc" in text
    assert "task_contract_1" in text
    assert "Draft a contract for CartPole" in text
    assert drafts[0]["auto_start"] is True


@pytest.mark.asyncio
async def test_forge_next_task_and_images(monkeypatch):
    with tempfile.NamedTemporaryFile(suffix=".jpg") as tmp_img:
        tmp_img.write(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00`\x00`\x00\x00\xff\xdb\x00C\x00")
        tmp_img.flush()

        def handler(request: httpx.Request):
            if request.url.path == "/api/agent/tasks":
                return httpx.Response(
                    200,
                    json=[{"id": "task_judge_1", "kind": "judge", "status": "pending"}],
                )
            elif request.url.path == "/api/agent/tasks/task_judge_1/claim":
                return httpx.Response(
                    200,
                    json={
                        "id": "task_judge_1",
                        "kind": "judge",
                        "status": "claimed",
                        "instructions": "Evaluate keyframes.",
                        "json_schema": '{"type": "object"}',
                        "image_paths": [tmp_img.name],
                    },
                )
            return httpx.Response(404)

        transport = httpx.MockTransport(handler)
        monkeypatch.setattr(server_module, "_client_factory", lambda: httpx.AsyncClient(transport=transport, base_url="http://localhost:8000"))

        res = get_contents(await mcp.call_tool("forge_next_task", {"forge_id": "forge_abc"}))
        # Should return text instructions and the ImageContent
        assert len(res) == 2
        assert isinstance(res[0], TextContent)
        assert isinstance(res[1], ImageContent)
        assert "task_judge_1" in res[0].text


@pytest.mark.asyncio
async def test_forge_submit_success_and_422_relay(monkeypatch):
    def handler(request: httpx.Request):
        if request.url.path == "/api/agent/tasks/t_good/submit":
            return httpx.Response(200, json={"ok": True, "task_id": "t_good"})
        elif request.url.path == "/api/agent/tasks/t_bad/submit":
            return httpx.Response(
                422,
                json={
                    "detail": "Task validation failed",
                    "errors": ["obs[7] out of range: CartPole has 4 observations (0-3)"],
                    "attempts": 1,
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(server_module, "_client_factory", lambda: httpx.AsyncClient(transport=transport, base_url="http://localhost:8000"))

    # 1. Success case
    res_good = get_contents(await mcp.call_tool("forge_submit", {"task_id": "t_good", "result": {"foo": "bar"}}))
    assert "successfully submitted and verified" in res_good[0].text

    # 2. 422 error relay case
    res_bad = get_contents(await mcp.call_tool("forge_submit", {"task_id": "t_bad", "result": {"bad": "dsl"}}))
    bad_text = res_bad[0].text
    assert "Validation failed" in bad_text
    assert "obs[7] out of range" in bad_text
    assert "The task remains claimed by you" in bad_text


@pytest.mark.asyncio
async def test_forge_approve_and_status(monkeypatch):
    def handler(request: httpx.Request):
        if request.url.path == "/api/forge/forge_cp/start":
            return httpx.Response(200, json={"status": "running"})
        elif request.url.path == "/api/forge/forge_cp":
            return httpx.Response(
                200,
                json={
                    "id": "forge_cp",
                    "goal": "Stay upright",
                    "environment_id": "CartPole-v1",
                    "algorithm_id": "PPO",
                    "status": "running",
                    "current_generation": 0,
                    "total_generations": 2,
                    "engine": "agent",
                    "llm_provider": "mcp-agent",
                    "llm_model": "claude-code",
                    "candidates": [
                        {
                            "id": "c1",
                            "label": "Candidate 1",
                            "status": "evaluated",
                            "score": 195.4,
                            "strategy": "Balance center",
                            "flags": [],
                        }
                    ],
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(server_module, "_client_factory", lambda: httpx.AsyncClient(transport=transport, base_url="http://localhost:8000"))

    res_app = get_contents(await mcp.call_tool("forge_approve", {"forge_id": "forge_cp"}))
    assert "training has started" in res_app[0].text

    res_stat = get_contents(await mcp.call_tool("forge_status", {"forge_id": "forge_cp"}))
    stat_text = res_stat[0].text
    assert "Candidate 1" in stat_text
    assert "195.40" in stat_text
    assert "running" in stat_text
