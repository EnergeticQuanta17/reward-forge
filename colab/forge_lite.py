"""A small Reward Forge for Colab: the project's designer + judge, a GPU worker per candidate, no Redis/RQ/FastAPI.

Why not the real orchestrator: backend/forge/orchestrator.py is built on the app stack (RQ job queue + Redis,
SQLite forge store, WebSocket broadcast, torch/SB3 for the Gymnasium tiers). Standing that up on Colab is possible
(see README) but slow and fragile. This module reuses the parts that matter and are light:

  * forge.designer.draft_contract / reflect_and_propose / repair   (LLM designer, project prompts)
  * forge.llm.AnthropicProvider                                    (Claude API, structured outputs)
  * forge.judge.evaluate_visual_alignment                          (VLM judge on keyframes)
  * gpu_worker (subprocess)                                        (PPO training + contract fitness on the GPU env)

What it does NOT do compared with the real forge: no random-baseline calibration, no multi-seed validation of the
finalists, no domain randomisation / successive halving, no reward-hacking diagnostics, no SQLite record, no
reflection verdict persistence. One search pass per generation only. Treat its numbers as a quick demo, not as
results to publish (Results Integrity rule of the project).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from rls_colab import build_spec, check_reward, show_video, train_cached


class ScriptedProvider:
    """NO LLM. Hard-coded Brax-Hopper contract so the pipeline can be exercised without an API key / network.
    Everything it produces is labelled 'scripted'. Only Brax-Hopper is supported."""

    model = "scripted-no-llm"

    def structured(self, *, system, messages, schema, effort="high", environment_id="Brax-Hopper"):
        from forge.models import GoalContractDraft, JudgeVerdict, ReflectionDraft, RewardCandidateDraft, Usage
        cands = [
            {"label": "speed-first", "strategy": "scripted: reward forward velocity, small posture guard",
             "base_reward_mode": "replace",
             "terms": [{"name": "speed", "expression": 'state["forward_vel"]', "weight": 2.0, "intent": "go forward"},
                       {"name": "alive", "expression": '1.0 if state["torso_z"] > 0.7 else 0.0', "weight": 1.0,
                        "intent": "stay up"}]},
            {"label": "smooth-hop", "strategy": "scripted: forward velocity with action-effort penalty",
             "base_reward_mode": "replace",
             "terms": [{"name": "speed", "expression": 'state["forward_vel"]', "weight": 1.0, "intent": "go forward"},
                       {"name": "effort", "expression": "action[0]**2 + action[1]**2 + action[2]**2", "weight": -0.01,
                        "intent": "save energy"},
                       {"name": "alive", "expression": '1.0 if state["torso_z"] > 0.7 else 0.0', "weight": 1.0,
                        "intent": "stay up"}]},
            {"label": "upright-speed", "strategy": "scripted: forward velocity, penalise torso pitch",
             "base_reward_mode": "replace",
             "terms": [{"name": "speed", "expression": 'state["forward_vel"]', "weight": 1.5, "intent": "go forward"},
                       {"name": "pitch", "expression": 'abs(state["torso_pitch"])', "weight": -0.5, "intent": "stay upright"},
                       {"name": "alive", "expression": '1.0 if state["torso_z"] > 0.7 else 0.0', "weight": 1.0,
                        "intent": "stay up"}]},
        ]
        usage = Usage()
        if schema is GoalContractDraft:
            return schema.model_validate({
                "interpretation": "scripted (no LLM): move forward quickly without falling",
                "fitness": {"description": "mean forward velocity of the torso over the episode",
                            "per_step_expression": 'state["forward_vel"]', "aggregate": "mean",
                            "direction": "maximize", "success_threshold": None},
                "ambiguities": [], "candidates": cands}), usage
        if schema is ReflectionDraft:
            return schema.model_validate({"analysis": "scripted (no LLM): reuse the first candidate with a tweak",
                                          "per_candidate": [], "next_candidates": [
                                              {**cands[0], "label": "speed-first-v2", "parent_candidate_id": None}]}), usage
        if schema is RewardCandidateDraft:
            return schema.model_validate(cands[0]), usage
        if schema is JudgeVerdict:
            return schema.model_validate({"alignment": 0, "behavior_summary": "scripted: no vision model was used",
                                          "matches_goal": False, "concerns": [], "skipped": "scripted"}), usage
        raise ValueError(f"ScriptedProvider has no data for {schema}")

    def structured_with_images(self, *, system, messages, schema, images, effort="medium", environment_id="Brax-Hopper"):
        return self.structured(system=system, messages=messages, schema=schema, effort=effort, environment_id=environment_id)


def make_provider(kind: str, api_key: Optional[str], model: str):
    """kind: 'anthropic' (needs api_key) or 'scripted' (no LLM, Brax-Hopper only)."""
    if kind == "scripted":
        return ScriptedProvider()
    if not api_key:
        raise ValueError("no Anthropic API key")
    from forge.llm import AnthropicProvider
    return AnthropicProvider(api_key=api_key, model=model)


def _terms(c) -> List[Dict[str, Any]]:
    return [{"name": t.name, "expression": t.expression, "weight": float(t.weight)} for t in c.terms]


def _validate(py, backend, env_id, c, work) -> List[str]:
    r = check_reward(py, backend, env_id, _terms(c), c.base_reward_mode, work)
    return list(r.get("errors", []))


def _keyframes(video: str, out_dir: Path, stem: str, n: int = 6) -> List[str]:
    import imageio.v2 as imageio
    out_dir.mkdir(parents=True, exist_ok=True)
    rd = imageio.get_reader(video)
    try:
        frames = [f for f in rd]   # not list(rd): imageio's ffmpeg reader reports an infinite length
    finally:
        rd.close()
    if not frames:
        return []
    idx = sorted({int(round(i * (len(frames) - 1) / max(1, n - 1))) for i in range(n)})
    paths = []
    for k, i in enumerate(idx):
        p = out_dir / f"{stem}-{k}.jpg"
        imageio.imwrite(p, frames[i])
        paths.append(str(p))
    return paths


def run_mini_forge(goal: str, env_id: str, backend_dir: str, py: str, work_dir: str, provider, *, candidates: int = 3,
                   generations: int = 1, steps: int = 500_000, num_envs: Optional[int] = 1024, seed: int = 0,
                   eval_seeds=(42, 43), judge: bool = True, require_gpu: bool = True, cpu: bool = False,
                   log=print) -> Dict[str, Any]:
    """Draft -> validate/repair -> train candidates + default-reward baseline -> rank by contract fitness -> judge."""
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)
    from forge.designer import draft_contract, reflect_and_propose, repair
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    total_cost, log_rows = 0.0, []

    def add_cost(u):
        nonlocal total_cost
        total_cost += float(getattr(u, "cost_usd", 0.0) or 0.0)

    log(f"[designer] {getattr(provider, 'model', '?')}: framing goal {goal!r} on {env_id}")
    contract, u = draft_contract(goal, env_id, candidate_count=candidates, provider=provider)
    add_cost(u)
    fit = contract.fitness
    log(f"[designer] interpretation: {contract.interpretation}")
    log(f"[designer] fitness (FIXED for the whole run): {fit.aggregate} of {fit.per_step_expression}  [{fit.direction}]")
    ferr = check_reward(py, backend_dir, env_id, [{"name": "fitness", "expression": fit.per_step_expression, "weight": 1.0}],
                        "replace", str(work / "fitness_check"))["errors"]
    if ferr:
        raise RuntimeError(f"the designer's fitness expression does not compile: {ferr}")
    fitness = {"per_step_expression": fit.per_step_expression, "aggregate": fit.aggregate}
    sign = 1.0 if fit.direction == "maximize" else -1.0

    results: List[Dict[str, Any]] = []

    def train_one(name, cand, gen):
        out = work / f"{name}"
        spec = build_spec(env_id, str(out), steps, num_envs, seed, terms=_terms(cand) if cand else None,
                          mode=cand.base_reward_mode if cand else "add", num_evals=4, eval_seeds=eval_seeds,
                          fitness=fitness, require_gpu=require_gpu, video=True)
        t0 = time.time()
        res = train_cached(py, backend_dir, spec, label=name, cpu=cpu)
        row = {"name": name, "generation": gen, "label": getattr(cand, "label", "default reward"),
               "strategy": getattr(cand, "strategy", "env default reward (baseline)"),
               "terms": _terms(cand) if cand else [], "mode": cand.base_reward_mode if cand else "default",
               "fitness": (res.get("fitness") or {}).get("mean"), "native_return": res["eval"]["mean_return_native"],
               "ep_len": res["eval"].get("mean_length"), "video": (res.get("video") or {}).get("path"),
               "wall_s": round(time.time() - t0, 1), "steps": res["training"]["timesteps_done"]}
        results.append(row)
        log(f"[{name}] fitness={row['fitness']} native_return={row['native_return']:.1f} ({row['wall_s']}s)")
        return row

    pool = list(contract.candidates)[:candidates]
    for gen in range(generations):
        valid = []
        for i, c in enumerate(pool):
            errs = _validate(py, backend_dir, env_id, c, str(work / f"check_g{gen}_{i}"))
            for rnd in range(2):
                if not errs:
                    break
                log(f"[validate] {c.label}: {errs} -> asking the designer to repair (round {rnd + 1})")
                c, u = repair(c, errs, env_id, provider=provider)
                add_cost(u)
                errs = _validate(py, backend_dir, env_id, c, str(work / f"check_g{gen}_{i}_r{rnd}"))
            if errs:
                log(f"[validate] {c.label}: dropped, still invalid: {errs}")
                continue
            valid.append(c)
        if not valid:
            raise RuntimeError("no valid candidate this generation")
        if gen == 0:
            train_one("baseline", None, 0)
        for i, c in enumerate(valid):
            try:
                train_one(f"g{gen}c{i}", c, gen)
            except RuntimeError as e:
                log(f"[g{gen}c{i}] {c.label} failed: {str(e)[:300]}")
        if gen + 1 < generations:
            summary = "\n".join(f"- {r['name']} ({r['label']}): fitness {r['fitness']}, native return {r['native_return']:.1f}, "
                                f"terms {json.dumps(r['terms'])}" for r in results if r["name"] != "baseline")
            refl, u = reflect_and_propose(goal, env_id, fit, gen, summary, candidate_count=candidates, provider=provider)
            add_cost(u)
            log(f"[designer] reflection: {refl.analysis[:300]}")
            pool = list(refl.next_candidates)[:candidates]

    ranked = sorted([r for r in results if r["name"] != "baseline" and r["fitness"] is not None],
                    key=lambda r: -sign * r["fitness"])
    base = next(r for r in results if r["name"] == "baseline")
    best = ranked[0] if ranked else None
    verdicts: Dict[str, Any] = {}
    if judge and best:
        from forge.judge import evaluate_visual_alignment
        for r in ([best, base] if base.get("video") else [best]):
            if not r.get("video"):
                continue
            kf = _keyframes(r["video"], work / "judge", r["name"])
            tel = {"env_return_mean": r["native_return"], "fitness_mean": r["fitness"], "termination_rate": 0.0,
                   "episode_length_mean": r["ep_len"] or 0.0}
            v, u = evaluate_visual_alignment(goal, env_id, kf, tel, provider=provider)
            add_cost(u)
            verdicts[r["name"]] = v.model_dump()
            log(f"[judge] {r['name']}: alignment {v.alignment}/10 matches_goal={v.matches_goal} :: {v.behavior_summary[:200]}")
    report = {"goal": goal, "env_id": env_id, "designer_model": getattr(provider, "model", None),
              "fitness": fitness, "direction": fit.direction, "results": results, "ranking": [r["name"] for r in ranked],
              "winner": best["name"] if best else None, "baseline_fitness": base["fitness"],
              "judge": verdicts, "llm_cost_usd": round(total_cost, 4),
              "caveat": "mini forge: single seed, no validation re-run, no hacking diagnostics; not a publishable result"}
    (work / "report.json").write_text(json.dumps(report, indent=2, default=str))
    return report


def show_report(report: Dict[str, Any]) -> None:
    from IPython.display import Markdown, display
    rows = ["| run | label | fitness | native return | steps | s |", "|---|---|---|---|---|---|"]
    for r in sorted(report["results"], key=lambda r: r["name"] != "baseline"):
        mark = " **(winner)**" if r["name"] == report["winner"] else ""
        rows.append(f"| {r['name']}{mark} | {r['label']} | {r['fitness']} | {r['native_return']:.1f} | {r['steps']:,} | {r['wall_s']} |")
    md = [f"### Forge report: {report['goal']}", f"Env `{report['env_id']}`, designer `{report['designer_model']}`, "
          f"fitness = {report['fitness']['aggregate']} of `{report['fitness']['per_step_expression']}` ({report['direction']}), "
          f"LLM cost ${report['llm_cost_usd']}", "", *rows, "", f"_{report['caveat']}_"]
    for r in report["results"]:
        if r["terms"]:
            md.append(f"\n**{r['name']} {r['label']}** ({r['mode']}): " + "; ".join(
                f"`{t['weight']}*({t['expression']})`" for t in r["terms"]))
    for n, v in report["judge"].items():
        md.append(f"\n**Judge on {n}:** alignment {v['alignment']}/10 - {v['behavior_summary']}")
    display(Markdown("\n".join(md)))
    by = {r["name"]: r for r in report["results"]}
    for n in ("baseline", report["winner"]):
        if n and by.get(n, {}).get("video"):
            print(f"--- {n} ({by[n]['label']}) ---")
            show_video(by[n]["video"])
