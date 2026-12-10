#!/usr/bin/env bash
# Aloha peg insertion timing smoke: Playground's expert reward for a short budget, to measure env steps/s on the
# 5070 Ti (Warp, contact-rich) before sizing a forge, and to check the mid-air insertion fitness compiles on the GPU.
# usage: experiments/aloha_peg/smoke.sh [timesteps]   (default 5M; the env's PPO default is 150M)
set -u
STEPS="${1:-5000000}"
HERE="$(cd "$(dirname "$0")" && pwd)"; BACKEND="$(cd "$HERE/../.." && pwd)"
D="$BACKEND/runs/aloha_peg/expert_${STEPS}"; mkdir -p "$D"; cd "$BACKEND"
venv-jax/bin/python - "$STEPS" "$D" <<'PY'
import json, sys
from pathlib import Path
steps, d = int(sys.argv[1]), Path(sys.argv[2])
fit = json.loads(Path("scripts/forge_goals/aloha-peg-insertion.fitness.json").read_text())
spec = {"env_id": "Playground-AlohaSinglePegInsertion", "output_dir": str(d.resolve()), "seed": 11, "num_envs": 1024,
        "total_timesteps": steps, "num_evals": 5, "reward": None,
        "fitness": {"per_step_expression": fit["per_step_expression"], "aggregate": fit["aggregate"],
                    "termination_value": fit["termination_value"],
                    "milestones": fit["milestones"], "exploit_checks": fit["exploit_checks"]},
        "eval": {"seeds": list(range(11, 31)), "horizon": 1000, "video": True}, "require_gpu": True,
        "keep_checkpoints": 2}
(d / "spec.json").write_text(json.dumps(spec, indent=2))
PY
echo "[peg] start $(date -Is)"; t0=$(date +%s)
PYTHONPATH="$BACKEND" exec venv-jax/bin/python -m gpu_worker "$D/spec.json"
