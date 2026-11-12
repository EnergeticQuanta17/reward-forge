"""
Reward Policy Manager for Custom Reward Functions

This module provides functionality for creating, managing, and applying
custom reward policies to Gymnasium environments.
"""

import os
import json
import logging
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field, asdict
from datetime import datetime
import numpy as np
import math
import ast
from .expression import parse_expression

logger = logging.getLogger(__name__)


@dataclass
class RewardRule:
    """A single reward rule definition."""
    id: str
    observation: str  # Name of the observation to monitor
    condition: str    # "Increases", "Decreases", "Goes Above", "Goes Below", "Stays Stable"
    threshold: Optional[float] = None  # Required for "Goes Above" and "Goes Below"
    reward: float = 0.0  # Fixed bonus/penalty, or formula scale
    name: str = ""
    expression: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> 'RewardRule':
        """Create from dictionary."""
        return RewardRule(**data)


@dataclass
class RewardPolicy:
    """A collection of reward rules forming a custom reward policy."""
    id: str
    name: str
    environment_id: str
    rules: List[RewardRule]
    description: str = ""
    created_at: str = ""
    updated_at: str = ""
    is_template: bool = False
    base_reward_mode: str = "add"  # "add" | "replace"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Set timestamps if not provided."""
        if not self.created_at:
            self.created_at = datetime.utcnow().isoformat()
        if not self.updated_at:
            self.updated_at = datetime.utcnow().isoformat()
        if self.base_reward_mode not in ("add", "replace"):
            self.base_reward_mode = "add"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "environment_id": self.environment_id,
            "rules": [rule.to_dict() for rule in self.rules],
            "description": self.description,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "is_template": self.is_template,
            "base_reward_mode": self.base_reward_mode,
            "metadata": self.metadata,
        }

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> 'RewardPolicy':
        """Create from dictionary."""
        rules = [RewardRule.from_dict(r) for r in data.get("rules", [])]
        return RewardPolicy(
            id=data["id"],
            name=data["name"],
            environment_id=data["environment_id"],
            rules=rules,
            description=data.get("description", ""),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            is_template=data.get("is_template", False),
            base_reward_mode=data.get("base_reward_mode", "add"),
            metadata=data.get("metadata", {}) or {},
        )


class RewardPolicyManager:
    """Manages reward policies including storage, retrieval, and templates."""

    def __init__(self, storage_dir: str = "./reward_policies"):
        """
        Initialize the reward policy manager.

        Args:
            storage_dir: Directory to store reward policies
        """
        self.storage_dir = storage_dir
        self.templates_dir = os.path.join(storage_dir, "templates")

        # Create directories
        os.makedirs(self.storage_dir, exist_ok=True)
        os.makedirs(self.templates_dir, exist_ok=True)

        # Initialize templates
        self._initialize_templates()

        logger.info(f"RewardPolicyManager initialized with storage_dir={storage_dir}")

    def _get_policy_path(self, environment_id: str, policy_id: str, is_template: bool = False) -> str:
        """Get the file path for a policy."""
        base_dir = self.templates_dir if is_template else self.storage_dir
        env_dir = os.path.join(base_dir, environment_id)
        os.makedirs(env_dir, exist_ok=True)
        return os.path.join(env_dir, f"{policy_id}.json")

    def save_policy(self, policy: RewardPolicy) -> bool:
        """
        Save a reward policy to disk.

        Args:
            policy: The reward policy to save

        Returns:
            True if successful, False otherwise
        """
        try:
            # Update timestamp
            policy.updated_at = datetime.utcnow().isoformat()

            # Get file path
            filepath = self._get_policy_path(
                policy.environment_id,
                policy.id,
                policy.is_template
            )

            # Save to file
            with open(filepath, 'w') as f:
                json.dump(policy.to_dict(), f, indent=2)

            logger.info(f"Saved reward policy: {policy.name} ({policy.id}) for {policy.environment_id}")
            return True

        except Exception as e:
            logger.error(f"Failed to save reward policy {policy.id}: {e}")
            return False

    def load_policy(self, environment_id: str, policy_id: str, is_template: bool = False) -> Optional[RewardPolicy]:
        """
        Load a reward policy from disk.

        Args:
            environment_id: The environment ID
            policy_id: The policy ID
            is_template: Whether this is a template

        Returns:
            The loaded policy, or None if not found
        """
        try:
            filepath = self._get_policy_path(environment_id, policy_id, is_template)

            if not os.path.exists(filepath):
                logger.warning(f"Policy file not found: {filepath}")
                return None

            with open(filepath, 'r') as f:
                data = json.load(f)

            policy = RewardPolicy.from_dict(data)
            logger.info(f"Loaded reward policy: {policy.name} ({policy.id})")
            return policy

        except Exception as e:
            logger.error(f"Failed to load reward policy {policy_id}: {e}")
            return None

    def list_policies(self, environment_id: str, include_templates: bool = True) -> List[Dict[str, Any]]:
        """
        List all policies for an environment.

        Args:
            environment_id: The environment ID
            include_templates: Whether to include templates

        Returns:
            List of policy summaries
        """
        policies = []

        # List user policies
        env_dir = os.path.join(self.storage_dir, environment_id)
        if os.path.exists(env_dir):
            for filename in os.listdir(env_dir):
                if filename.endswith('.json'):
                    policy_id = filename[:-5]  # Remove .json
                    policy = self.load_policy(environment_id, policy_id, is_template=False)
                    if policy:
                        policies.append({
                            "id": policy.id,
                            "name": policy.name,
                            "description": policy.description,
                            "rule_count": len(policy.rules),
                            "created_at": policy.created_at,
                            "updated_at": policy.updated_at,
                            "is_template": False
                        })

        # List templates
        if include_templates:
            template_dir = os.path.join(self.templates_dir, environment_id)
            if os.path.exists(template_dir):
                for filename in os.listdir(template_dir):
                    if filename.endswith('.json'):
                        policy_id = filename[:-5]
                        policy = self.load_policy(environment_id, policy_id, is_template=True)
                        if policy:
                            policies.append({
                                "id": policy.id,
                                "name": policy.name,
                                "description": policy.description,
                                "rule_count": len(policy.rules),
                                "created_at": policy.created_at,
                                "updated_at": policy.updated_at,
                                "is_template": True
                            })

        return policies

    def delete_policy(self, environment_id: str, policy_id: str, is_template: bool = False) -> bool:
        """
        Delete a reward policy.

        Args:
            environment_id: The environment ID
            policy_id: The policy ID
            is_template: Whether this is a template

        Returns:
            True if successful, False otherwise
        """
        try:
            # Prevent deletion of templates by default
            if is_template:
                logger.warning(f"Attempted to delete template policy: {policy_id}")
                return False

            filepath = self._get_policy_path(environment_id, policy_id, is_template)

            if os.path.exists(filepath):
                os.remove(filepath)
                logger.info(f"Deleted reward policy: {policy_id}")
                return True
            else:
                logger.warning(f"Policy file not found for deletion: {filepath}")
                return False

        except Exception as e:
            logger.error(f"Failed to delete reward policy {policy_id}: {e}")
            return False

    def validate_policy(self, policy: RewardPolicy, env_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate a reward policy against an environment configuration.

        Args:
            policy: The reward policy to validate
            env_config: The environment configuration

        Returns:
            Validation result with 'valid' flag and 'errors' list
        """
        errors = []

        # Check if environment matches
        if policy.environment_id != env_config.get("id"):
            errors.append(f"Policy environment ({policy.environment_id}) doesn't match config ({env_config.get('id')})")

        # Get observation names from config
        observation_space = env_config.get("observation_space", {})
        observations = observation_space.get("observations", [])
        valid_observation_names = [obs.get("name") for obs in observations]

        # Validate each rule
        for i, rule in enumerate(policy.rules):
            if not math.isfinite(rule.reward):
                errors.append(f"Rule {i+1}: Reward value must be finite")
            if rule.condition == "Expression":
                if not rule.name.strip():
                    errors.append(f"Rule {i+1}: Give the custom reward a name")
                try:
                    tree = parse_expression(rule.expression)
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
                            if node.value.id in ("obs", "prev_obs", "action"):
                                space = env_config.get("action_space" if node.value.id == "action" else "observation_space", {})
                                shape = space.get("shape")
                                size = math.prod(shape) if shape else 1 if space.get("type") == "Discrete" else None
                                if size is not None and node.slice.value >= size:
                                    errors.append(f"Rule {i+1}: {node.value.id}[{node.slice.value}] is outside this environment's {size} values")
                            elif node.value.id == "info":
                                forge_block = env_config.get("forge", {})
                                info_vars = {v["key"] for v in forge_block.get("infoVariables", [])}
                                if info_vars and node.slice.value not in info_vars:
                                    errors.append(f"Rule {i+1}: info['{node.slice.value}'] is not a recognized info variable for this environment")
                except ValueError as exc:
                    errors.append(f"Rule {i+1}: {exc}")
                if abs(rule.reward) > 10000:
                    errors.append(f"Rule {i+1}: Formula scale is too large")
                continue
            # Check if observation exists
            if rule.observation not in valid_observation_names:
                errors.append(f"Rule {i+1}: Unknown observation '{rule.observation}'")

            # Check if condition is valid
            valid_conditions = ["Increases", "Decreases", "Goes Above", "Goes Below", "Stays Stable"]
            if rule.condition not in valid_conditions:
                errors.append(f"Rule {i+1}: Invalid condition '{rule.condition}'")

            # Check if threshold is provided when needed
            if rule.condition in ["Goes Above", "Goes Below"] and rule.threshold is None:
                errors.append(f"Rule {i+1}: Threshold required for condition '{rule.condition}'")

            # Check reward value is reasonable
            if abs(rule.reward) > 10000:
                errors.append(f"Rule {i+1}: Reward value {rule.reward} seems unreasonably large")

        return {
            "valid": len(errors) == 0,
            "errors": errors
        }

    def _initialize_templates(self):
        """Initialize predefined reward policy templates."""
        # Templates will be created in the next step
        pass


# Global instance
_reward_policy_manager = None

def get_reward_policy_manager() -> RewardPolicyManager:
    """Get the global reward policy manager instance."""
    global _reward_policy_manager
    if _reward_policy_manager is None:
        # REWARD_POLICY_DIR lets tests keep their generated policies out of the dev directory.
        _reward_policy_manager = RewardPolicyManager(os.environ.get("REWARD_POLICY_DIR", "./reward_policies"))
    return _reward_policy_manager
