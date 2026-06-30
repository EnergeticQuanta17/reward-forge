"""
Predefined Reward Policy Templates

This module contains factory functions for creating common reward policy templates
for different types of tasks (walking, balancing, speed, etc.).
"""

import uuid
from typing import Dict, List
from rewards.policy_manager import RewardPolicy, RewardRule


def create_walking_template(environment_id: str) -> RewardPolicy:
    """
    Create a walking template focused on forward movement and balance.

    Args:
        environment_id: The environment ID (e.g., "Humanoid-v5")

    Returns:
        A reward policy template for walking
    """
    # Generic observation names - will be validated against actual environment
    rules = [
        RewardRule(
            id=f"walk_rule_{uuid.uuid4().hex[:8]}",
            observation="Forward Velocity",
            condition="Increases",
            reward=10.0
        ),
        RewardRule(
            id=f"walk_rule_{uuid.uuid4().hex[:8]}",
            observation="Robot Height",
            condition="Goes Above",
            threshold=0.5,
            reward=5.0
        ),
        RewardRule(
            id=f"walk_rule_{uuid.uuid4().hex[:8]}",
            observation="Robot Height",
            condition="Goes Below",
            threshold=0.3,
            reward=-20.0
        ),
    ]

    return RewardPolicy(
        id="template_walking",
        name="Walking Template",
        environment_id=environment_id,
        rules=rules,
        description="Encourages forward movement while maintaining upright posture",
        is_template=True
    )


def create_balancing_template(environment_id: str) -> RewardPolicy:
    """
    Create a balancing template focused on stability and upright posture.

    Args:
        environment_id: The environment ID

    Returns:
        A reward policy template for balancing
    """
    rules = [
        RewardRule(
            id=f"balance_rule_{uuid.uuid4().hex[:8]}",
            observation="Robot Height",
            condition="Stays Stable",
            reward=5.0
        ),
        RewardRule(
            id=f"balance_rule_{uuid.uuid4().hex[:8]}",
            observation="Robot Height",
            condition="Goes Above",
            threshold=0.8,
            reward=10.0
        ),
        RewardRule(
            id=f"balance_rule_{uuid.uuid4().hex[:8]}",
            observation="Robot Center X",
            condition="Stays Stable",
            reward=3.0
        ),
    ]

    return RewardPolicy(
        id="template_balancing",
        name="Balancing Template",
        environment_id=environment_id,
        rules=rules,
        description="Rewards maintaining stable upright position",
        is_template=True
    )


def create_speed_template(environment_id: str) -> RewardPolicy:
    """
    Create a speed template focused on maximizing forward velocity.

    Args:
        environment_id: The environment ID

    Returns:
        A reward policy template for speed
    """
    rules = [
        RewardRule(
            id=f"speed_rule_{uuid.uuid4().hex[:8]}",
            observation="Forward Velocity",
            condition="Increases",
            reward=20.0
        ),
        RewardRule(
            id=f"speed_rule_{uuid.uuid4().hex[:8]}",
            observation="Forward Velocity",
            condition="Goes Above",
            threshold=1.0,
            reward=15.0
        ),
        RewardRule(
            id=f"speed_rule_{uuid.uuid4().hex[:8]}",
            observation="Forward Velocity",
            condition="Decreases",
            reward=-5.0
        ),
    ]

    return RewardPolicy(
        id="template_speed",
        name="Speed Template",
        environment_id=environment_id,
        rules=rules,
        description="Maximizes forward velocity with penalties for slowing down",
        is_template=True
    )


def create_efficiency_template(environment_id: str) -> RewardPolicy:
    """
    Create an efficiency template that balances movement with energy conservation.

    Args:
        environment_id: The environment ID

    Returns:
        A reward policy template for efficiency
    """
    rules = [
        RewardRule(
            id=f"eff_rule_{uuid.uuid4().hex[:8]}",
            observation="Forward Velocity",
            condition="Stays Stable",
            reward=5.0
        ),
        RewardRule(
            id=f"eff_rule_{uuid.uuid4().hex[:8]}",
            observation="Forward Velocity",
            condition="Goes Above",
            threshold=0.5,
            reward=10.0
        ),
        RewardRule(
            id=f"eff_rule_{uuid.uuid4().hex[:8]}",
            observation="Robot Height",
            condition="Stays Stable",
            reward=3.0
        ),
    ]

    return RewardPolicy(
        id="template_efficiency",
        name="Efficiency Template",
        environment_id=environment_id,
        rules=rules,
        description="Balances forward movement with stability and energy conservation",
        is_template=True
    )


# Template registry
TEMPLATE_FACTORIES = {
    "walking": create_walking_template,
    "balancing": create_balancing_template,
    "speed": create_speed_template,
    "efficiency": create_efficiency_template,
}


def get_available_templates() -> List[str]:
    """Get list of available template names."""
    return list(TEMPLATE_FACTORIES.keys())


def create_template(template_name: str, environment_id: str) -> RewardPolicy:
    """
    Create a reward policy template by name.

    Args:
        template_name: Name of the template (e.g., "walking", "balancing")
        environment_id: The environment ID

    Returns:
        A reward policy template

    Raises:
        ValueError: If template name is not found
    """
    factory = TEMPLATE_FACTORIES.get(template_name.lower())
    if factory is None:
        raise ValueError(f"Unknown template: {template_name}. Available: {list(TEMPLATE_FACTORIES.keys())}")

    return factory(environment_id)


def initialize_templates_for_environment(environment_id: str, policy_manager) -> int:
    """
    Initialize all templates for a specific environment.

    Args:
        environment_id: The environment ID
        policy_manager: The RewardPolicyManager instance

    Returns:
        Number of templates initialized
    """
    count = 0
    for template_name in TEMPLATE_FACTORIES.keys():
        try:
            template = create_template(template_name, environment_id)
            if policy_manager.save_policy(template):
                count += 1
        except Exception as e:
            print(f"Failed to initialize template {template_name}: {e}")

    return count
