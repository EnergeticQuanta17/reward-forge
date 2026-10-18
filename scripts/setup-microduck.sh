#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"
source_revision=8d0db74916a4f833d1d9b95d6a1d7f4d13b9d5ec
hub_revision=d5a8b55033e157f1af2ed6bd5c1e435b770a8ee0
mkdir -p output/microduck
if [ ! -d output/microduck/upstream/.git ]; then
  git clone https://github.com/pollen-robotics/microduck_rl.git output/microduck/upstream
  git -C output/microduck/upstream checkout "$source_revision"
fi
if [ "$(git -C output/microduck/upstream rev-parse HEAD)" != "$source_revision" ]; then
  echo "Existing Microduck checkout differs from the pinned source; use a separate checkout." >&2
  exit 1
fi
uv venv --python 3.12 --allow-existing output/microduck/venv
uv pip install --python output/microduck/venv/bin/python -r backend/requirements-microduck.txt
output/microduck/venv/bin/python - "$hub_revision" <<'PY'
import json, sys, urllib.request
from pathlib import Path
root = Path('output/microduck')
revision = sys.argv[1]
files = ['manifest.json', 'alpha_walking.onnx', 'velstand.onnx', 'roller.onnx',
         'alpha_sitstand.onnx', 'alpha_ground_pick.onnx', 'ball_kick_left.onnx', 'roulade.onnx']
for filename in files:
    urllib.request.urlretrieve(f'https://huggingface.co/pollen-robotics/microduck-policies/resolve/{revision}/{filename}', root / filename)
(root / 'hub-metadata.json').write_text(json.dumps({'sha': revision}))
print('Microduck runtime and pinned official policies are ready.')
PY
