"""Judge packet pipeline: gait/event detection, composites on a real MuJoCo rollout, checklist judge.

Set FORGE_TEST_COMPOSITES_DIR to keep the generated composites for visual inspection.
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).parent))
from fake_openai_server import FakeOpenAIServer  # noqa: E402

from forge.judge_frames import (  # noqa: E402
    build_judge_packet, detect_events, detect_gait, focus_clip_from_video, select_keyframes, telemetry_row,
)
from forge.judge import judge_with_packet, score_checklist, evaluate_visual_alignment  # noqa: E402
from forge.models import JudgeChecklist  # noqa: E402

CHECK = {"direction": "forward", "upright": True, "locomotion": "galloping", "torso_ground_contact": False,
         "goal_behavior_visible": "yes", "exploit_suspected": False, "exploit_description": "",
         "behavior_summary": "Gallops forward.", "concerns": [], "evidence": ["img0"], "confidence": "high",
         "suspicious_steps": []}


def _rows_sine(n=300, period=20, vx=1.0, fall_at=None):
    rows = []
    for t in range(n):
        z = 1.2 + 0.1 * np.sin(2 * np.pi * t / period)
        if fall_at is not None and t >= fall_at:
            z = 0.5
        rows.append({"t": t, "x": vx * t * 0.01, "z": z, "angle": 0.0, "vx": vx, "reward": 1.0,
                     "terminated": fall_at is not None and t == n - 1, "contacts": ["foot_geom"]})
    return rows


def test_gait_period_from_autocorrelation():
    g = detect_gait(_rows_sine(period=20))
    assert g["signal"] == "z" and abs(g["period"] - 20) <= 1 and g["confidence"] > 0.8
    flat = [{**r, "z": 1.0, "vx": 0.0, "angle": 0.0} for r in _rows_sine()]
    assert detect_gait(flat)["period"] is None


def test_events_fall_termination_reversal_and_selection():
    rows = _rows_sine(n=200, fall_at=150)
    for r in rows[60:100]:
        r["vx"] = -1.0                                          # back and forth
    rows[120]["contacts"] = ["torso_geom"]
    kinds = {e["kind"] for e in detect_events("Hopper-v5", rows)}
    assert {"termination", "fall", "direction_reversal", "body_contact"} <= kinds
    sel = select_keyframes("Hopper-v5", rows, max_frames=9)
    reasons = [s["reason"] for s in sel]
    assert len(sel) <= 9 and reasons[0] == "start" and "fall" in reasons and "termination" in reasons
    assert [s["index"] for s in sel] == sorted(s["index"] for s in sel)


def _rollout(env_id, steps, ctrl, video_dir=None, stem="ep"):
    import gymnasium as gym
    env = gym.make(env_id, render_mode="rgb_array")
    obs, info = env.reset(seed=0)
    u = env.unwrapped
    frames, rows = [env.render()], [telemetry_row(env_id, env, obs, info, 0.0, 0)]
    qp, qv = [u.data.qpos.copy()], [u.data.qvel.copy()]
    for t in range(1, steps + 1):
        obs, r, term, trunc, info = env.step(ctrl(t, env.action_space.shape[0]))
        frames.append(env.render())
        rows.append(telemetry_row(env_id, env, obs, info, r, t, term))
        qp.append(u.data.qpos.copy())
        qv.append(u.data.qvel.copy())
        if term or trunc:
            break
    env.close()
    if video_dir is not None:
        import imageio.v2 as imageio
        imageio.mimsave(Path(video_dir) / f"{stem}.mp4", frames, fps=25)
    return frames, rows, {"qpos": np.array(qp), "qvel": np.array(qv)}


def _keep(paths):
    out = os.getenv("FORGE_TEST_COMPOSITES_DIR")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        for p in paths:
            shutil.copy(p, Path(out) / Path(p).name)


def test_halfcheetah_packet_composites(tmp_path):
    frames, rows, states = _rollout("HalfCheetah-v5", 160, lambda t, n: np.sin(t * 0.35 + np.arange(n) * 1.3) * 0.9,
                                    video_dir=tmp_path, stem="cheetah")
    m = build_judge_packet("HalfCheetah-v5", frames, rows, tmp_path, "cheetah", states=states)
    kinds = [i["kind"] for i in m["images"]]
    assert kinds[:4] == ["overview", "motion_trail", "gait_mid", "telemetry_chart"]
    assert m["gait"]["period"] and m["net_dx"] > 0.5
    trail = next(i for i in m["images"] if i["kind"] == "motion_trail")
    assert trail["camera"].startswith("fixed-side")              # MuJoCo state replay, fixed camera
    for img in m["images"]:
        assert Path(img["path"]).is_file() and len(img["sha256"]) == 64 and max(img["size"]) <= 1024
    saved = json.loads(Path(m["packet_path"]).read_text())
    assert saved["images"][0]["steps"] == m["images"][0]["steps"]
    assert len(json.loads(Path(m["telemetry_path"]).read_text())) == len(rows)
    focus = focus_clip_from_video(tmp_path / "cheetah.mp4", rows, 40, 70, tmp_path / "cheetah-focus.jpg")
    assert Path(focus["path"]).is_file() and focus["steps"][0] == 40
    _keep([i["path"] for i in m["images"]] + [focus["path"]])


def test_hopper_packet_falls(tmp_path):
    frames, rows, states = _rollout("Hopper-v5", 200, lambda t, n: np.sin(t * 0.4 + np.arange(n) * 0.8) * 0.6)
    m = build_judge_packet("Hopper-v5", frames, rows, tmp_path, "hopper", states=states)
    kinds = {e["kind"] for e in m["events"]}
    assert "termination" in kinds and "fall" in kinds
    assert any(i["kind"].startswith("clip_") for i in m["images"])
    _keep([i["path"] for i in m["images"]])


def test_score_checklist_telemetry_wins():
    good = JudgeChecklist(**CHECK)
    a, ok, extra = score_checklist(good, {"net_dx": 3.0})
    assert a == 9 and ok and not extra
    a, ok, extra = score_checklist(good, {"net_dx": -3.0})       # judge says forward, robot went back
    assert a <= 5 and not ok and "telemetry measured 'backward'" in extra[0]
    exploit = JudgeChecklist(**{**CHECK, "exploit_suspected": True, "exploit_description": "lies on back"})
    a, ok, _ = score_checklist(exploit, {"net_dx": 3.0})
    assert a == 5 and not ok
    low = JudgeChecklist(**{**CHECK, "goal_behavior_visible": "no", "confidence": "low"})
    assert score_checklist(low, {"net_dx": 3.0})[0] == 3


def test_packet_judge_end_to_end_with_second_pass(tmp_path, monkeypatch):
    from forge.local_models import ModelProfile
    from forge.local_provider import LocalOpenAIProvider
    from forge.local_server import LocalModelManager
    monkeypatch.setenv("FORGE_GPU_LOCK_PATH", str(tmp_path / "gpu.lock"))
    monkeypatch.setenv("FORGE_DEVICE", "cpu")
    frames, rows, states = _rollout("HalfCheetah-v5", 120, lambda t, n: np.sin(t * 0.35 + np.arange(n) * 1.3) * 0.9,
                                    video_dir=tmp_path, stem="ep")
    m = build_judge_packet("HalfCheetah-v5", frames, rows, tmp_path, "ep", states=states)
    m["video_path"] = str(tmp_path / "ep.mp4")
    Path(m["packet_path"]).write_text(json.dumps(m, default=float))
    first = {**CHECK, "confidence": "low", "suspicious_steps": [50, 70]}
    srv = FakeOpenAIServer(responses=[json.dumps(first), json.dumps(CHECK)]).start()
    try:
        prof = ModelProfile(id="ext", server="external", model_name="m", base_url=srv.base_url, max_images=4)
        prov = LocalOpenAIProvider(judge=prof, designer=prof, manager=LocalModelManager())
        verdict, usage = evaluate_visual_alignment(
            goal="run forward fast", environment_id="HalfCheetah-v5", keyframe_paths=[],
            telemetry={"fitness_mean": 1.0}, provider=prov, judge_packet_path=m["packet_path"], random_fitness=0.1)
        assert verdict.passes == 2 and verdict.alignment == 9 and verdict.matches_goal
        assert verdict.checklist["first_pass"]["confidence"] == "low"
        kinds = [e["kind"] for e in verdict.evidence]
        assert kinds[-1] == "focus_clip" and len(kinds) == 5      # 4 packet images (budget) + focus
        assert all(len(e["sha256"]) == 64 for e in verdict.evidence)
        n_imgs = [sum(1 for p in r["messages"][1]["content"] if p["type"] == "image_url") for r in srv.requests]
        assert n_imgs == [4, 2]
        assert "Net x displacement" in srv.requests[0]["messages"][1]["content"][-1]["text"]
        assert usage.total_tokens == 36
        assert verdict.judge_model == "ext"
    finally:
        srv.stop()


def test_evaluator_writes_packet_and_fake_judge_uses_it(tmp_path):
    from stable_baselines3 import PPO
    from policy_loop.evaluator import evaluate_generic
    from forge.llm import FakeProvider
    import gymnasium as gym
    model = PPO("MlpPolicy", gym.make("CartPole-v1"), n_steps=64, batch_size=32, n_epochs=1, seed=1, device="cpu")
    ckpt = tmp_path / "m.zip"
    model.save(ckpt)
    res = evaluate_generic(checkpoint_path=ckpt, environment_id="CartPole-v1", algorithm_id="PPO", seeds=[42],
                           max_steps=60, fitness_spec=None, video_dir=tmp_path, video_stem="cp", keyframes=6)
    assert res["judge_packet_error"] is None and res["judge_packet_path"]
    assert len(res["keyframe_paths"]) == 6                         # legacy keyframes unchanged
    assert res["judge_packet_images"] and all(Path(p).is_file() for p in res["judge_packet_images"])
    verdict, _ = evaluate_visual_alignment("balance the pole", "CartPole-v1", res["keyframe_paths"], res,
                                           provider=FakeProvider(), judge_packet_path=res["judge_packet_path"])
    assert verdict.evidence and verdict.checklist and verdict.alignment == 9
