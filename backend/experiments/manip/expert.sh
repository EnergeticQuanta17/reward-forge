#!/usr/bin/env bash
# Baseline for a manipulation forge: train the env's own (Playground) reward at its PPO recipe and score it on the
# forge's fitness, steps (milestones) and cheat checks over 20 test episodes.
# usage: experiments/manip/expert.sh <Playground env id> <forge_goals name> <timesteps> <num_envs> <horizon>
set -u
ENV="$1"; GOAL="$2"; STEPS="$3"; NENV="$4"; HOR="$5"
HERE="$(cd "$(dirname "$0")" && pwd)"; BACKEND="$(cd "$HERE/../.." && pwd)"
D="$BACKEND/runs/manip/${GOAL}/expert_${STEPS}"; mkdir -p "$D"; cd "$BACKEND"
[ -f "$D/result.json" ] && { echo "[expert] $D done"; exit 0; }
venv-jax/bin/python - "$ENV" "$GOAL" "$STEPS" "$NENV" "$HOR" "$D" <<'PY'
import json, sys
from pathlib import Path
env, goal, steps, nenv, hor, d = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), Path(sys.argv[6])
fit = json.loads(Path(f"scripts/forge_goals/{goal}.fitness.json").read_text())
spec = {"env_id": env, "output_dir": str(d.resolve()), "seed": 11, "num_envs": nenv, "total_timesteps": steps,
        "num_evals": 5, "reward": None,
        "fitness": {k: fit[k] for k in ("per_step_expression", "aggregate", "termination_value", "milestones", "exploit_checks")},
        "eval": {"seeds": list(range(11, 31)), "horizon": hor, "video": True}, "require_gpu": True, "keep_checkpoints": 2}
(d / "spec.json").write_text(json.dumps(spec, indent=2))
PY
PYTHONPATH="$BACKEND" exec venv-jax/bin/python -m gpu_worker "$D/spec.json"
