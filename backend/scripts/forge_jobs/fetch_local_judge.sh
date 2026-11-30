#!/usr/bin/env bash
# Fetch the local forge judge (Qwen3.8-27B IQ4_XS + mmproj) into the HF cache (resumes partial
# downloads) and expose it at FORGE_LOCAL_MODELS_DIR via symlinks. Then smoke-test llama-server.
set -euo pipefail
REPO=unsloth/Qwen3.8-27B-GGUF
DEST="${FORGE_LOCAL_MODELS_DIR:-/home/preetham/models/gguf/qwen3.8-27b}"
mkdir -p "$DEST"
# MODE=download (no GPU) | smoke (GPU) | all
MODE="${1:-all}"
if [ "$MODE" != smoke ]; then
for f in Qwen3.8-27B-UD-IQ4_XS.gguf mmproj-F16.gguf; do
  for attempt in 1 2 3 4 5; do
    # hf >= 1.x prints "path=<file>" instead of a bare path; strip the prefix. Keep stderr in the
    # job log (progress bars off) so a failure says why.
    if p=$(HF_HUB_DISABLE_PROGRESS_BARS=1 hf download "$REPO" "$f" | tail -1 | sed -E 's/^path=//') && [ -s "$p" ]; then break; fi
    echo "download $f attempt $attempt failed; retrying in 60s"; sleep 60; p=""
  done
  [ -n "$p" ] || { echo "FAIL could not download $f"; exit 1; }
  ln -sfn "$(readlink -f "$p")" "$DEST/$f"
  echo "OK $f -> $(readlink -f "$p") ($(stat -Lc %s "$DEST/$f") bytes)"
done
fi
[ "$MODE" = download ] && { echo "PASS download done"; exit 0; }
for f in Qwen3.8-27B-UD-IQ4_XS.gguf mmproj-F16.gguf; do [ -s "$DEST/$f" ] || { echo "FAIL missing $DEST/$f"; exit 1; }; done

# Smoke test through the forge's own launcher (same profile, flags and health check as a real forge).
cd "$(dirname "$0")/../.."
export FORGE_LLM_PROVIDER=local
export FORGE_LOCAL_LLAMA_SERVER="${FORGE_LOCAL_LLAMA_SERVER:-/home/preetham/Desktop/Experiments/LLM_Workspace/1_inference_and_serving/qwen_3.8_27b_inference_optimization/llama.cpp/build/bin/llama-server}"
export FORGE_LOCAL_MODELS_DIR="$DEST"
export FORGE_LOCAL_MODELS_FILE="${FORGE_LOCAL_MODELS_FILE:-$PWD/scripts/forge_goals/local-models-forge.json}"
export FORGE_LOCAL_JUDGE_MODEL="${FORGE_LOCAL_JUDGE_MODEL:-qwen3.8-27b-iq4xs-offload}"
export FORGE_LOCAL_STARTUP_TIMEOUT_S="${FORGE_LOCAL_STARTUP_TIMEOUT_S:-900}"
unset PYTHONPATH
venv/bin/python - <<'PY'
import time, requests
from forge.local_models import judge_profile
from forge.local_server import get_manager, build_command
p = judge_profile()
print("command:", " ".join(build_command(p, 0)))
m = get_manager(); t = time.time()
try:
    url = m.ensure(p)
    r = requests.post(f"{url}/chat/completions", json={"model": p.model_name, "max_tokens": 16,
        "messages": [{"role": "user", "content": "Reply with the word ready."}]}, timeout=300)
    r.raise_for_status()
    print("reply:", r.json()["choices"][0]["message"].get("content", "")[:200])
    print(f"PASS judge model healthy and answering after {time.time()-t:.0f}s")
finally:
    m.shutdown()
PY
