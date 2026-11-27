"""Local model provider: profiles, structured output + repair, lifecycle, GPU lock (no real model)."""
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from fake_openai_server import FakeOpenAIServer  # noqa: E402

from forge import gpu_lock as gpu_lock_mod  # noqa: E402
from forge import local_server  # noqa: E402
from forge.gpu_lock import GPULock, GPULockTimeout  # noqa: E402
from forge.local_models import ModelProfile, get_profile, judge_profile, designer_profile  # noqa: E402
from forge.local_provider import LocalOpenAIProvider, LocalOutputError, extract_json  # noqa: E402
from forge.local_server import LocalModelManager, build_command  # noqa: E402
from forge.models import ReflectionDraft, JudgeChecklist  # noqa: E402

REFLECTION = {
    "analysis": "Candidate A balanced longer.",
    "per_candidate": [{"candidate_id": "c1", "verdict": "promising", "reason": "stable"}],
    "next_candidates": [{"label": "Upright", "strategy": "reward small angle", "base_reward_mode": "replace",
                         "terms": [{"name": "upright", "expression": "1.0 - abs(obs[2])", "weight": 1.0}]}],
}
CHECKLIST = {"direction": "forward", "upright": True, "locomotion": "hopping", "torso_ground_contact": False,
             "goal_behavior_visible": "yes", "exploit_suspected": False, "exploit_description": "",
             "behavior_summary": "Hops forward steadily.", "concerns": [], "evidence": ["img0", "img1"],
             "confidence": "high", "suspicious_steps": []}


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("FORGE_GPU_LOCK_PATH", str(tmp_path / "gpu.lock"))
    monkeypatch.setenv("FORGE_DEVICE", "cpu")
    for v in ("FORGE_LOCAL_MODELS_FILE", "FORGE_LOCAL_JUDGE_MODEL", "FORGE_LOCAL_DESIGNER_MODEL",
              "FORGE_LOCAL_KEEP_ALIVE", "FORGE_LOCAL_BASE_URL"):
        monkeypatch.delenv(v, raising=False)


def _external(base_url, **kw) -> ModelProfile:
    return ModelProfile(id="ext-test", server="external", model_name="fake-model", base_url=base_url, **kw)


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


# --- profiles ---------------------------------------------------------------------------------

def test_default_profile_is_qwen38_q3kxl_on_port_8081():
    p = judge_profile()
    assert p.id == "qwen3.8-27b-q3kxl" and p.quant == "UD-Q3_K_XL" and p.mmproj == "mmproj-F16.gguf"
    assert designer_profile().id == p.id          # same profile -> loaded once
    cmd = build_command(p, 8081)
    assert cmd[:3] == ["llama-server", "-hf", "unsloth/Qwen3.8-27B-GGUF:UD-Q3_K_XL"]
    assert "--port" in cmd and cmd[cmd.index("--port") + 1] == "8081"
    assert cmd[cmd.index("-c") + 1] == "32768" and "q8_0" in cmd


def test_profile_override_file_and_external(monkeypatch, tmp_path):
    f = tmp_path / "models.yaml"
    f.write_text("my-gemma:\n  server: llama.cpp\n  model_name: gemma\n  hf_repo: someone/gemma-GGUF\n"
                 "  quant: Q6_K\n  max_images: 4\nqwen3.8-27b-q3kxl:\n  ctx: 16384\n")
    monkeypatch.setenv("FORGE_LOCAL_MODELS_FILE", str(f))
    monkeypatch.setenv("FORGE_LOCAL_JUDGE_MODEL", "my-gemma")
    assert judge_profile().quant == "Q6_K" and judge_profile().max_images == 4
    assert designer_profile().id == "my-gemma"     # designer follows judge when unset
    assert get_profile("qwen3.8-27b-q3kxl").ctx == 16384   # override merges into built-in
    with pytest.raises(ValueError):
        get_profile("external")                   # needs FORGE_LOCAL_BASE_URL
    monkeypatch.setenv("FORGE_LOCAL_BASE_URL", "http://127.0.0.1:9999/v1")
    assert get_profile("external").base_url.endswith(":9999/v1")
    with pytest.raises(ValueError):
        get_profile("nope")


def test_extract_json_ignores_reasoning_and_fences():
    assert extract_json('<think>maybe {"a": 0}</think>\n```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('noise {"b": [1, 2]} trailing') == {"b": [1, 2]}
    with pytest.raises(ValueError):
        extract_json("no json here")


# --- structured output -------------------------------------------------------------------------

def test_designer_thinking_on_and_judge_grammar_with_images():
    srv = FakeOpenAIServer(responses=["<think>plan</think>" + json.dumps(REFLECTION), json.dumps(CHECKLIST)]).start()
    try:
        prof = _external(srv.base_url)
        prov = LocalOpenAIProvider(judge=prof, designer=prof, manager=LocalModelManager())
        draft, usage = prov.structured(system="sys", messages=[{"role": "user", "content": "reflect"}],
                                       schema=ReflectionDraft)
        assert draft.next_candidates[0].label == "Upright"
        assert usage.total_tokens == 18 and usage.cost_usd == 0.0
        body = srv.requests[0]
        assert body["chat_template_kwargs"] == {"enable_thinking": True}
        assert "response_format" not in body                       # no grammar while thinking
        assert "JSON Schema" in body["messages"][0]["content"]     # schema in prompt instead

        from PIL import Image
        import io
        buf = io.BytesIO()
        Image.new("RGB", (2000, 1000), (10, 20, 30)).save(buf, format="JPEG")
        cl, _ = prov.structured_with_images(system="sys", messages=[{"role": "user", "content": "judge"}],
                                            schema=JudgeChecklist, images=[buf.getvalue()] * 2,
                                            image_captions=["[img0] overview", "[img1] trail"])
        assert cl.direction == "forward"
        body = srv.requests[1]
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["response_format"]["type"] == "json_schema"
        assert body["response_format"]["json_schema"]["name"] == "JudgeChecklist"
        parts = body["messages"][1]["content"]
        imgs = [p for p in parts if p["type"] == "image_url"]
        assert len(imgs) == 2 and imgs[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        assert parts[0] == {"type": "text", "text": "[img0] overview"}
        assert body["temperature"] == prof.sampling_plain["temperature"]
    finally:
        srv.stop()


def test_repair_retry_then_success_and_give_up():
    bad = json.dumps({**CHECKLIST, "direction": "sideways"})
    srv = FakeOpenAIServer(responses=[bad, json.dumps(CHECKLIST)]).start()
    try:
        prof = _external(srv.base_url)
        prov = LocalOpenAIProvider(judge=prof, designer=prof, manager=LocalModelManager())
        cl, usage = prov.structured_with_images(system="s", messages=[{"role": "user", "content": "j"}],
                                                schema=JudgeChecklist, images=[])
        assert cl.direction == "forward" and len(srv.requests) == 2
        assert usage.total_tokens == 36
        assert "not a valid JudgeChecklist" in srv.requests[1]["messages"][-1]["content"]
        assert prov.calls[-1]["attempts"] == 2
    finally:
        srv.stop()
    srv = FakeOpenAIServer(default="not json").start()
    try:
        prof = _external(srv.base_url)
        prov = LocalOpenAIProvider(judge=prof, designer=prof, manager=LocalModelManager())
        with pytest.raises(LocalOutputError):
            prov.structured(system="s", messages=[{"role": "user", "content": "x"}], schema=ReflectionDraft)
        from forge.config import MAX_REPAIR_ROUNDS
        assert len(srv.requests) == 1 + MAX_REPAIR_ROUNDS
    finally:
        srv.stop()


def test_truncated_thinking_falls_back_to_grammar_without_parsing_partial_json():
    # Seen on the workstation: thinking ran into max_tokens, and the cut-off answer contained only a
    # balanced inner object ("fitness"), which used to be parsed and fail validation.
    partial = '<think>long plan</think>{"analysis": "x", "next_candidates": [{"label": "A", "terms": [{"name": "up"'
    srv = FakeOpenAIServer(responses=[(partial, "length"), json.dumps(REFLECTION)]).start()
    try:
        prof = _external(srv.base_url)
        prov = LocalOpenAIProvider(judge=prof, designer=prof, manager=LocalModelManager())
        draft, usage = prov.structured(system="sys", messages=[{"role": "user", "content": "reflect"}],
                                       schema=ReflectionDraft)
        assert draft.next_candidates[0].label == "Upright" and len(srv.requests) == 2
        retry = srv.requests[1]
        assert retry["chat_template_kwargs"] == {"enable_thinking": False}
        assert retry["response_format"]["json_schema"]["name"] == "ReflectionDraft"
        assert [m["role"] for m in retry["messages"]] == ["system", "user"]   # truncated text not replayed
        assert prov.calls[-1] == {"profile": prof.id, "schema": "ReflectionDraft", "thinking": False,
                                  "grammar": True, "attempts": 2}
        assert usage.total_tokens == 36
    finally:
        srv.stop()


def test_get_llm_provider_local(monkeypatch):
    from forge.llm import get_llm_provider
    prov = get_llm_provider("local")
    assert isinstance(prov, LocalOpenAIProvider) and prov.model_label() == "qwen3.8-27b-q3kxl (UD-Q3_K_XL)"


# --- lifecycle -----------------------------------------------------------------------------

def _managed_fake_profile(port_unused=None) -> ModelProfile:
    server = str(Path(__file__).parent / "fake_openai_server.py")
    return ModelProfile(id="managed-fake", server="llama.cpp", model_name="fake-model",
                        command=[sys.executable, server, "--port", "{port}"])


def test_managed_server_start_reuse_stop(monkeypatch):
    monkeypatch.setenv("FORGE_LOCAL_PORT", str(_free_port()))
    monkeypatch.setenv("FORGE_LOCAL_KEEP_ALIVE", "false")
    mgr = LocalModelManager()
    prof = _managed_fake_profile()
    url = mgr.ensure(prof)
    proc = mgr.process
    assert proc is not None and proc.poll() is None and local_server.check_health(url)
    assert mgr.ensure(prof) == url and mgr.starts == 1           # reused, not restarted
    mgr.end_generation()
    assert proc.poll() is not None                               # process exited -> VRAM returned
    assert mgr.resident_profile_id is None and not local_server.check_health(url, timeout=1.0)


def test_keep_alive_auto_only_when_training_on_cpu(monkeypatch):
    monkeypatch.setenv("FORGE_LOCAL_PORT", str(_free_port()))
    mgr = LocalModelManager()
    prof = _managed_fake_profile()
    mgr.ensure(prof)
    proc = mgr.process
    try:
        mgr.end_generation()                                     # auto + cpu training -> keep alive
        assert proc.poll() is None and mgr.resident_profile_id == prof.id
        monkeypatch.setattr(local_server, "training_uses_gpu", lambda *a, **k: True)
        assert local_server.keep_alive_enabled() is False
        monkeypatch.setenv("FORGE_LOCAL_KEEP_ALIVE", "true")
        assert local_server.keep_alive_enabled() is False        # refused with CUDA training
    finally:
        mgr.shutdown()
    assert proc.poll() is not None


def test_managed_server_crash_is_reported(monkeypatch):
    monkeypatch.setenv("FORGE_LOCAL_PORT", str(_free_port()))
    prof = ModelProfile(id="crash", server="llama.cpp", model_name="x",
                        command=[sys.executable, "-c", "import sys; sys.exit(3)"])
    with pytest.raises(local_server.LocalServerError, match="exited with code 3"):
        LocalModelManager().ensure(prof)


# --- GPU lock -------------------------------------------------------------------------------

def test_gpu_lock_reader_writer(tmp_path):
    path = str(tmp_path / "l.lock")
    a = GPULock(path).acquire(shared=True, timeout=1)
    b = GPULock(path).acquire(shared=True, timeout=1)            # two CUDA trainings: fine
    with pytest.raises(GPULockTimeout):
        GPULock(path).acquire(shared=False, timeout=0.6, poll_s=0.1)   # model server must wait
    a.release()
    b.release()
    ex = GPULock(path).acquire(shared=False, timeout=1)
    with pytest.raises(GPULockTimeout):
        GPULock(path).acquire(shared=True, timeout=0.6, poll_s=0.1)    # training waits for server
    ex.release()
    GPULock(path).acquire(shared=True, timeout=1).release()


def test_gpu_lock_is_cross_process(tmp_path):
    path = str(tmp_path / "x.lock")
    code = ("import sys,time; sys.path.insert(0, %r); from forge.gpu_lock import GPULock; "
            "GPULock(%r).acquire(shared=True); print('held', flush=True); time.sleep(30)") % (os.getcwd(), path)
    child = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "held"
        with pytest.raises(GPULockTimeout):
            GPULock(path).acquire(shared=False, timeout=0.6, poll_s=0.1)
    finally:
        child.kill()
        child.wait()
    GPULock(path).acquire(shared=False, timeout=2).release()     # freed when the holder died


def test_manager_waits_for_cuda_training(monkeypatch, tmp_path):
    monkeypatch.setenv("FORGE_LOCAL_PORT", str(_free_port()))
    monkeypatch.setenv("FORGE_GPU_LOCK_TIMEOUT_S", "0.8")
    monkeypatch.setattr(local_server, "training_uses_gpu", lambda *a, **k: True)
    training = GPULock().acquire(shared=True)
    try:
        with pytest.raises(GPULockTimeout):
            LocalModelManager().ensure(_managed_fake_profile())
    finally:
        training.release()
    mgr = LocalModelManager()
    mgr.ensure(_managed_fake_profile())
    assert mgr._gpu_lock.mode == "exclusive"
    with pytest.raises(GPULockTimeout):
        GPULock().acquire(shared=True, timeout=0.5, poll_s=0.1)  # new CUDA training blocked
    mgr.end_generation()                                          # gpu training -> stop + release
    GPULock().acquire(shared=True, timeout=1).release()


def test_gpu_catalog_env_always_counts_as_cuda_training(monkeypatch, tmp_path):
    """Brax-*/Playground-* train in the JAX worker on the GPU whatever FORGE_DEVICE says: the model server
    must take the exclusive lock and must NOT be kept alive between generations."""
    from forge.gpu_lock import training_uses_gpu
    monkeypatch.setenv("FORGE_DEVICE", "cpu")
    monkeypatch.delenv("FORGE_TRAINER_BACKEND", raising=False)
    assert training_uses_gpu("Brax-Hopper") and training_uses_gpu("Playground-Go1JoystickFlatTerrain")
    assert not training_uses_gpu("Hopper-v5") and not training_uses_gpu()
    assert local_server.keep_alive_enabled("Brax-Hopper") is False
    monkeypatch.setenv("FORGE_LOCAL_KEEP_ALIVE", "true")
    assert local_server.keep_alive_enabled("Brax-Hopper") is False
    monkeypatch.setenv("FORGE_GPU_LOCK_PATH", str(tmp_path / "g.lock"))
    monkeypatch.setenv("FORGE_LOCAL_PORT", str(_free_port()))
    mgr = LocalModelManager()
    mgr.ensure(_managed_fake_profile(), environment_id="Brax-Hopper")
    proc = mgr.process
    assert mgr._gpu_lock.mode == "exclusive"
    with pytest.raises(GPULockTimeout):
        GPULock().acquire(shared=False, timeout=0.5, poll_s=0.1)      # mjx training waits for the server
    mgr.end_generation()
    assert proc.poll() is not None                                    # stopped, not kept alive
    GPULock().acquire(shared=False, timeout=1).release()              # GPU handed back to training
