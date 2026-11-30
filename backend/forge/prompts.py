import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional

from rewards.expression import GRAMMAR_DOC
from rewards.state_schema import get_schema
from .env_facts import episode_facts

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parents[1] / "prompts" / "forge"
ENV_REF_PATH = Path(__file__).parents[2] / "frontend" / "src" / "config" / "environment-reference.json"


def _load_env_reference() -> Dict[str, Any]:
    if not ENV_REF_PATH.exists():
        logger.warning(f"Environment reference not found at {ENV_REF_PATH}")
        return {}
    try:
        with open(ENV_REF_PATH, "r") as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Failed to load environment reference: {e}")
        return {}


def format_env_context(environment_id: str) -> str:
    """Format rich context about the environment, observations, actions, and info keys."""
    ref_data = _load_env_reference()
    envs = ref_data.get("environments", {})
    env = envs.get(environment_id, {})

    lines = [
        f"Environment: {environment_id}",
        f"Summary: {env.get('description', 'Standard Gymnasium environment')}",
    ]

    obs_block = env.get("observation", env.get("observation_space", {}))
    obs_space = obs_block.get("space", obs_block)
    obs_list = obs_block.get("variables", obs_space.get("observations", []))
    if obs_list:
        lines.append("\nObservation Space:")
        for idx, obs in enumerate(obs_list):
            name = obs.get("name", f"obs[{idx}]")
            desc = obs.get("description", "")
            unit = obs.get("unit", "")
            unit_str = f" ({unit})" if unit else ""
            lines.append(f"  - obs[{idx}]: {name}{unit_str} - {desc}")
    elif obs_space.get("shape"):
        shape = obs_space["shape"]
        lines.append(f"\nObservation Space: Box shape {shape} (indices obs[0] to obs[{shape[0]-1}])")

    act_block = env.get("action", env.get("action_space", {}))
    act_space = act_block.get("space", act_block)
    forge_block = env.get("forge", {})
    action_vars = forge_block.get("actionVariables", act_block.get("variables", []))
    if action_vars:
        lines.append("\nAction Variables:")
        for act in action_vars:
            idx = act.get("index", 0)
            name = act.get("name", f"action[{idx}]")
            desc = act.get("description", "")
            lines.append(f"  - action[{idx}]: {name}" + (f" ({desc})" if desc else ""))
    elif act_space.get("type") == "Discrete":
        n = act_space.get("n", 2)
        lines.append(f"\nAction Space: Discrete({n}) with integer values 0 to {n-1}")
    elif act_space.get("shape"):
        lines.append(f"\nAction Space: Continuous vector shape {act_space['shape']}")

    state_schema = get_schema(environment_id)
    if state_schema is not None:
        lines.append("\n" + state_schema.describe())

    info_vars = forge_block.get("infoVariables", [])
    if info_vars:
        lines.append("\nInfo Dictionary Keys (accessible via info['<key>']):")
        for iv in info_vars:
            k = iv.get("key")
            d = iv.get("description", "")
            lines.append(f"  - info['{k}']: {d}")

    default_hint = forge_block.get("defaultFitnessHint")
    if default_hint:
        lines.append(f"\nDefault Fitness Hint: {default_hint}")

    return "\n".join(lines)


def get_prompt_template(name: str) -> str:
    """Read a markdown prompt template from backend/prompts/forge/."""
    file_path = PROMPTS_DIR / f"{name}.md"
    if not file_path.exists():
        raise FileNotFoundError(f"Prompt template {name} not found at {file_path}")
    return file_path.read_text(encoding="utf-8")


def render_system_prompt(environment_id: str) -> str:
    """Render the main system prompt with grammar docs and environment context."""
    template = get_prompt_template("system")
    env_context = format_env_context(environment_id)
    return (template.replace("{{GRAMMAR_DOC}}", GRAMMAR_DOC).replace("{{ENV_CONTEXT}}", env_context)
            .replace("{{EPISODE_FACTS}}", episode_facts(environment_id)))


def render_prompt(template_name: str, variables: Dict[str, Any]) -> str:
    """Render a named prompt template with substitution variables."""
    content = get_prompt_template(template_name)
    for key, value in variables.items():
        placeholder = f"{{{{{key}}}}}"
        content = content.replace(placeholder, str(value))
    return content
