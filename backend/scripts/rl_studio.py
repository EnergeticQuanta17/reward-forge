"""Headless reproduction command for RL Studio policy bundles."""

import argparse
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Dict


def _read_json(bundle: zipfile.ZipFile, name: str) -> Dict[str, Any]:
    try:
        return json.loads(bundle.read(name))
    except KeyError as error:
        raise ValueError(f"Bundle is missing required file: {name}") from error


def _validate_member(name: str) -> None:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe bundle member: {name}")


def inspect_bundle(bundle_path: Path) -> Dict[str, Any]:
    with zipfile.ZipFile(bundle_path) as bundle:
        for name in bundle.namelist():
            _validate_member(name)
        manifest = _read_json(bundle, "manifest.json")
        suite = _read_json(bundle, "evaluation-suite.json")
        if manifest.get("schema") != "rl-studio-policy-bundle/v1":
            raise ValueError("Unsupported or missing policy bundle schema.")
        environment_id = manifest.get("environment", {}).get("id", "")
        if environment_id not in {"CartPole-v1", "Humanoid-v5", "HumanoidStandup-v5"} and not environment_id.startswith("Microduck-"):
            raise ValueError("This CLI supports CartPole, MuJoCo humanoid and Microduck bundles only.")
        model_path = manifest.get("model_path")
        if manifest.get("model_included") and (not model_path or model_path not in bundle.namelist()):
            raise ValueError("Manifest declares a model, but its model_path is missing from the bundle.")
        expected_digest = manifest.get('source', {}).get('checkpoint_digest')
        if manifest.get('model_included') and expected_digest:
            actual_digest = hashlib.sha256(bundle.read(model_path)).hexdigest()
            if actual_digest != expected_digest:
                raise ValueError('Checkpoint digest does not match its recorded source')
        return {
            "checkpoint_digest_verified": bool(expected_digest and manifest.get('model_included')),
            "execution_mode": "checkpoint_re_evaluation; training reproduction is not performed",
            "artifact_id": manifest.get("artifact_id"),
            "environment_id": manifest["environment"]["id"],
            "algorithm_id": manifest["algorithm"]["id"],
            "model_path": model_path,
            "seeds": suite["seeds"],
            "threshold": float(suite["threshold"]),
            "max_steps": int(suite["max_steps"]),
            "protocol_revision": suite["protocol_revision"],
            "environment_kwargs": suite.get("environment_kwargs", {}),
        }


def reproduce(bundle_path: Path, trajectory_dir: Path | None = None) -> Dict[str, Any]:
    inspection = inspect_bundle(bundle_path)
    if not inspection["model_path"]:
        raise ValueError("The bundle has no native checkpoint to reproduce.")
    with tempfile.TemporaryDirectory(prefix="rl-studio-reproduce-") as directory:
        target = Path(directory)
        with zipfile.ZipFile(bundle_path) as bundle:
            for name in bundle.namelist():
                _validate_member(name)
            bundle.extractall(target)
        from policy_loop.evaluator import evaluate_checkpoint
        return evaluate_checkpoint(
            checkpoint_path=target / inspection["model_path"],
            environment_id=inspection["environment_id"],
            algorithm_id=inspection["algorithm_id"],
            seeds=inspection["seeds"],
            threshold=inspection["threshold"],
            max_steps=inspection["max_steps"],
            environment_kwargs=inspection["environment_kwargs"],
            trajectory_dir=trajectory_dir,
        )


def main() -> int:
    parser = argparse.ArgumentParser(prog="rl-studio", description="Re-evaluate a saved RL Studio checkpoint; this does not reproduce training.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    command = subparsers.add_parser("reproduce", aliases=["reevaluate"])
    command.add_argument("--bundle", required=True, type=Path)
    command.add_argument("--output", type=Path)
    command.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    trajectory_dir = args.output.parent / (args.output.stem + "-trajectories") if args.output else None
    result = inspect_bundle(args.bundle) if args.dry_run else reproduce(args.bundle, trajectory_dir=trajectory_dir)
    encoded = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    else:
        print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
