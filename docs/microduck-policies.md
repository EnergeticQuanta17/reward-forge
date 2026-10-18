# Microduck policy collection

The Policy Library has a separate **Microduck** collection. Six pretrained
Pollen Robotics policies and one local residual-policy experiment have genuine
MuJoCo recordings. Cards autoplay silently and loop without player controls.
Downloads contain the original ONNX files, their manifest and license, the local
residual weights when applicable, and the rehearsal evidence.

## Sources and revisions

Retrieved 2026-10-02:

- [Official policies](https://huggingface.co/pollen-robotics/microduck-policies),
  revision `d5a8b55033e157f1af2ed6bd5c1e435b770a8ee0`.
- [Official simulation and training source](https://github.com/pollen-robotics/microduck_rl),
  revision `8d0db74916a4f833d1d9b95d6a1d7f4d13b9d5ec`.
- BAM revision `62bd8ce12154340be97e06f7f41a0ca8f116d967`, pinned by the
  upstream lockfile. The moving branch had an incompatible CPU-controller API.

Policy weights and RL source are Apache-2.0. Upstream robot 3D assets carry
CC BY-SA-NC; they are downloaded during setup and are not included in the
policy bundles. Source attribution and license information are visible on each
policy detail page.

| Card | Published policy | Local work |
| --- | --- | --- |
| Little waddle | `alpha_walking.onnx` | Five seeded walking rehearsals |
| Roller skating | `roller.onnx` | Five roller-model rehearsals |
| Sit and stand | `alpha_sitstand.onnx` | Sit, hold, and stand command sequence |
| Ground peck | `alpha_ground_pick.onnx` | Phase-driven mouth-to-floor sequence |
| Kick a ball | `ball_kick_left.onnx` | Ball scene, left kick, gait recovery |
| Forward roll | `roulade.onnx` | One-second roll, gait recovery |
| Steady stance · local remix | Frozen `velstand.onnx` plus SB3 residual | 8,192 CPU PPO steps |

## Install and reproduce

Run `bash scripts/setup-microduck.sh` from the project root. It requires `uv`
and Git, creates an isolated Python 3.12 environment, installs pinned optional
dependencies, and downloads the pinned policy set. It does not change the
backend virtual environment or upload anything to Hugging Face.

Record and register the official policies:

```bash
output/microduck/venv/bin/python backend/scripts/microduck_policies.py --register
```

Train a local adaptation, record it alongside the official policies, and register:

```bash
output/microduck/venv/bin/python backend/scripts/microduck_policies.py \
  --skills walk skate sit pick kick roll --train-steps 8192 --register
```

Each training run creates a distinct artifact. The category shows the latest
artifact per skill; All policies retains older registrations. Bundles reproduce
through the standard CLI after installing the optional runtime:

```bash
cd backend
venv/bin/python -m scripts.rl_studio reproduce --bundle /path/to/download.zip \
  --output reproduced.json
```

The backend uses a subprocess in the isolated environment for Microduck and a
threadpool while awaiting it, so API requests and WebSockets remain responsive.
`MICRODUCK_PYTHON` can override the isolated interpreter path.

## Training and evidence boundaries

The official mjlab/MuJoCo Warp training recipe requires CUDA. This Mac has no
CUDA device. The local experiment instead trains a 61-observation, 14-action
residual policy in CPU MuJoCo with the BAM M6 XL330 actuator model. The frozen
ONNX base supplies actions; the learner adds corrections scaled by 0.025.
PPO uses seed 7, 512-step rollouts, batch size 64, five epochs, learning rate
0.0001, and two 64-unit layers. Its mean output starts at zero. This is a
simulation-only adaptation, not an official-policy retrain or a robot-deployable
ONNX export. The 8,192-step budget establishes only that a local learner ran. It does not demonstrate improvement: no paired evaluation against the same frozen `velstand.onnx` base is recorded. The imported walking policy is a different controller and is not a valid baseline for the residual experiment. A future improvement claim requires matched seeds, commands, reset noise, and evaluation duration, with both the task reward and posture diagnostics reported. The library and detail pages identify imported weights and show the local residual training budget with this evidence boundary.

Rehearsals run eight seconds at 50 Hz, physics timestep 0.005 with four substeps,
BAM firmware stiffness 200, fixed voltage 7.4 V, and no voltage sag. Roller
bearing friction is fixed to 0.001 in this local protocol. Joint positions get
seeded 0.001-radian reset noise. The five seeds are 11, 23, 37, 41, 59; the first
seed supplies the preview rather than choosing the best rollout. Walking uses
0.25 m/s command, skating 0.18 m/s, and the local residual experiment uses the
standing-capable base at 0.12 m/s.

Upright fraction counts frames with projected-gravity z below -0.65 and trunk
height above 0.075 m. The 0.9 threshold is a **posture diagnostic**, not a task
success gate. Intentional crouching/rolling can reduce it. All skill gates remain
inconclusive. The seed interval shown is an observed range, not a confidence
interval. No physical robot evaluation was performed.

The dedicated walking policy moved 0.55–0.58 m over eight seconds across the five
seeds. Original model checkpoints, recording files, and full results persist in
`backend/models`, `backend/videos`, `backend/database/policies.db`, and
`output/microduck/results.json`. Generated assets are intentionally outside Git.

## Verification

All seven live previews decoded and autoplayed without controls when visible.
All seven downloaded bundles reproduced the original posture fractions and
distances to 1e-8. The local-remix page completed and persisted a real five-seed
re-evaluation, and its 390-pixel detail layout had no horizontal overflow.
Production build, targeted ESLint, studio foundation checks, and 23 backend
policy tests passed. The complete browser run against the live upstream had
130 passes and one environment-route timeout; that route and both Microduck
tests passed on an isolated retry. One existing browser test was skipped.
