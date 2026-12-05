#!/usr/bin/env bash
# Smoke test for the V2 hands (box contact fitted to the hand mesh, wrist damping, arm_vel cost) and the eval-env
# contact-buffer fix: G1HandstandHoldV2, 1 seed x 20M steps, 20 evals (the OOM used to hit on eval 16).
# Pass: no OOM, hold > 0, hand_check.json shows the hand no longer sinks (~0 cm, was -3 cm) and no wrist chatter
# (roll step << 0.3 rad/20 ms). usage (from backend/): experiments/g1_handstand/smoke_v2.sh
set -u
cd "$(dirname "$0")/../.."
D=runs/g1_handstand/smoke_v2
rm -rf "$D"
exec_rc=0
bash experiments/g1_handstand/run.sh G1HandstandHoldV2 "11" 20000000 || exec_rc=$?
# run.sh writes runs/g1_handstand/G1HandstandHoldV2/s11; move it so the real run starts clean
mkdir -p "$D" && mv runs/g1_handstand/G1HandstandHoldV2/s11 "$D/" && rmdir runs/g1_handstand/G1HandstandHoldV2 2>/dev/null
grep -c "out of memory" "$D/s11/worker.stderr.log" | sed 's/^/[smoke] OOM lines: /'
grep -c '"name": "auto_resume"' "$D/s11/worker.stdout.log" | sed 's/^/[smoke] auto-resumes: /'
[ -f "$D/s11/result.json" ] && PYTHONPATH=. venv-jax/bin/python experiments/g1_handstand/hand_check.py "$D/s11" | tail -40
exit $exec_rc
