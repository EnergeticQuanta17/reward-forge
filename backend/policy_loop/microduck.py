"""Run Microduck in its isolated runtime without changing backend dependencies."""
import json
import os
import subprocess
import tempfile
from pathlib import Path

SKILLS = {"walk", "skate", "sit", "pick", "kick", "roll", "adapt"}


def evaluate_microduck(checkpoint_path, environment_id, seeds, max_steps=400, video_dir=None, video_stem=None):
    skill = environment_id.removeprefix("Microduck-")
    if skill not in SKILLS:
        raise ValueError("Unknown Microduck skill.")
    if not checkpoint_path.is_file():
        raise FileNotFoundError("Microduck checkpoint is missing.")
    root = Path(__file__).resolve().parents[2]
    python = Path(os.environ.get("MICRODUCK_PYTHON", root / "output/microduck/venv/bin/python"))
    if not python.is_file():
        raise ValueError("Microduck runtime is not installed. Follow docs/microduck-policies.md.")
    with tempfile.TemporaryDirectory(prefix="microduck-evaluation-") as temporary:
        output = Path(temporary) / "result.json"
        command = [str(python), str(root / "backend/scripts/microduck_policies.py"), "--skills", skill,
                   "--checkpoint", str(checkpoint_path), "--seeds", *map(str, seeds),
                   "--seconds", str(max_steps / 50), "--output", str(output)]
        if video_dir:
            command += ["--video-dir", str(video_dir), "--video-stem", video_stem or "microduck-evaluation"]
        else:
            command.append("--no-record")
        try:
            subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            raise ValueError("Microduck simulation failed; inspect the isolated runtime and pinned source dependencies.") from error
        return json.loads(output.read_text())[skill]
