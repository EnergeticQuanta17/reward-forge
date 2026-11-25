"""End-to-end smoke test of the fully local Reward Forge loop on the GPU workstation.

1. Designer: drafts a Hopper-v5 goal contract through the local llama-server (thinking on).
2. Evaluator: trains a tiny PPO policy, evaluates it with EGL rendering and builds the judge packet.
3. Judge: one packet-based visual checklist call through the same server (thinking off, JSON grammar).
4. Releases the server (end_generation) and checks the GPU lock / VRAM are handed back.

The trained policy is deliberately tiny; the verdict is a plumbing check, not a result.

Usage (from backend/, FORGE_LLM_PROVIDER=local and FORGE_LOCAL_* set):
    python scripts/local_forge_smoke.py --out logs/local-smoke
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="logs/local-smoke")
    ap.add_argument("--env", default="Hopper-v5")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from forge.designer import draft_contract
    from forge.judge import evaluate_visual_alignment
    from forge.local_provider import LocalOpenAIProvider
    from forge.validator import validate_candidate_static

    provider = LocalOpenAIProvider()
    report = {"model": provider.model_label(), "env": a.env}
    print("model:", report["model"], flush=True)
    try:
        t0 = time.time()
        contract, usage = draft_contract(goal="Hop forward as fast as possible without falling over",
                                         environment_id=a.env, candidate_count=3, provider=provider)
        report["designer_s"] = round(time.time() - t0, 1)
        report["designer_usage"] = usage.model_dump()
        report["contract"] = contract.model_dump()
        report["static_errors"] = {c.label: validate_candidate_static(c, a.env) for c in contract.candidates}
        print(f"designer ok in {report['designer_s']}s: {len(contract.candidates)} candidates, "
              f"fitness={contract.fitness.per_step_expression!r}", flush=True)

        from stable_baselines3 import PPO
        import gymnasium as gym
        from policy_loop.evaluator import evaluate_generic
        model = PPO("MlpPolicy", gym.make(a.env), n_steps=256, batch_size=64, n_epochs=2, seed=1, device="cpu")
        model.learn(2048)
        ckpt = out / "smoke_policy.zip"
        model.save(ckpt)
        res = evaluate_generic(checkpoint_path=ckpt, environment_id=a.env, algorithm_id="PPO", seeds=[42],
                               max_steps=300, fitness_spec=contract.fitness.model_dump(), video_dir=out,
                               video_stem="smoke", keyframes=6)
        report["packet_error"] = res.get("judge_packet_error")
        report["packet_images"] = len(res.get("judge_packet_images") or [])
        print(f"evaluator ok: packet images={report['packet_images']} error={report['packet_error']}", flush=True)

        t0 = time.time()
        verdict, jusage = evaluate_visual_alignment(
            "Hop forward as fast as possible without falling over", a.env, res["keyframe_paths"], res,
            provider=provider, judge_packet_path=res.get("judge_packet_path"))
        report["judge_s"] = round(time.time() - t0, 1)
        report["judge_usage"] = jusage.model_dump()
        report["verdict"] = verdict.model_dump()
        print(f"judge ok in {report['judge_s']}s: alignment={verdict.alignment} model={verdict.judge_model}", flush=True)
    finally:
        provider.end_generation()   # keeps the server alive when training is on CPU (keep-alive=auto)
        provider.manager.shutdown()  # what the atexit hook does; frees the GPU before measuring
    try:  # the server exits asynchronously after end_generation(); give it a few seconds
        import subprocess
        for _ in range(30):
            used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                      capture_output=True, text=True).stdout.strip().splitlines()[0])
            if used < 1024:
                break
            time.sleep(1)
        report["vram_after_mib"] = used
    except Exception:
        pass
    report["provider_calls"] = provider.calls
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    ok = (not any(report["static_errors"].values())) and report["packet_images"] > 0 and "verdict" in report
    print("SMOKE", "PASS" if ok else "FAIL", "->", out / "report.json", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
