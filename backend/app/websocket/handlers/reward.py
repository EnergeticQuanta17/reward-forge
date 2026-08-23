import uuid
import logging
from typing import Dict, Any

from utils.serialization import create_websocket_message
from training.config_loader import get_config_manager
from rewards.policy_manager import get_reward_policy_manager, RewardPolicy, RewardRule
from rewards.templates import create_template, get_available_templates
from app import state

logger = logging.getLogger(__name__)


async def handle_save_reward_policy(connection_id: str, data: Dict[str, Any]):
    """Handle save reward policy request."""
    try:
        policy_data = data.get("policy")
        if not policy_data:
            raise ValueError("Missing policy data")

        rules = [RewardRule.from_dict(r) for r in policy_data.get("rules", [])]

        policy = RewardPolicy(
            id=policy_data.get("id", f"policy_{uuid.uuid4().hex[:8]}"),
            name=policy_data.get("name", "Custom Policy"),
            environment_id=policy_data.get("environment_id"),
            rules=rules,
            description=policy_data.get("description", ""),
            is_template=False
        )

        config_manager = get_config_manager()
        env_config = config_manager.get_environment(policy.environment_id)

        if not env_config:
            response = create_websocket_message("error", {
                "message": f"Environment '{policy.environment_id}' not found"
            })
            await state.manager.send_message(connection_id, response)
            return

        policy_manager = get_reward_policy_manager()
        validation = policy_manager.validate_policy(policy, env_config)

        if not validation["valid"]:
            response = create_websocket_message("reward_policy_validation_error", {
                "errors": validation["errors"]
            })
            await state.manager.send_message(connection_id, response)
            return

        policy_manager = get_reward_policy_manager()
        success = policy_manager.save_policy(policy)

        if success:
            response = create_websocket_message("reward_policy_saved", {
                "policy_id": policy.id,
                "policy_name": policy.name,
                "environment_id": policy.environment_id,
                "rule_count": len(policy.rules)
            })
        else:
            response = create_websocket_message("error", {
                "message": "Failed to save reward policy"
            })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        logger.error(f"Failed to save reward policy: {e}")
        error_response = create_websocket_message("error", {
            "message": f"Failed to save reward policy: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_load_reward_policy(connection_id: str, data: Dict[str, Any]):
    """Handle load reward policy request."""
    try:
        environment_id = data.get("environment_id")
        policy_id = data.get("policy_id")
        is_template = data.get("is_template", False)

        if not environment_id or not policy_id:
            raise ValueError("Missing environment_id or policy_id")

        policy_manager = get_reward_policy_manager()
        policy = policy_manager.load_policy(environment_id, policy_id, is_template)

        if policy:
            response = create_websocket_message("reward_policy_loaded", {
                "policy": policy.to_dict()
            })
        else:
            response = create_websocket_message("error", {
                "message": f"Policy {policy_id} not found"
            })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        logger.error(f"Failed to load reward policy: {e}")
        error_response = create_websocket_message("error", {
            "message": f"Failed to load reward policy: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_list_reward_policies(connection_id: str, data: Dict[str, Any]):
    """Handle list reward policies request."""
    try:
        environment_id = data.get("environment_id")
        include_templates = data.get("include_templates", True)

        if not environment_id:
            raise ValueError("Missing environment_id")

        policy_manager = get_reward_policy_manager()
        policies = policy_manager.list_policies(environment_id, include_templates)

        response = create_websocket_message("reward_policies_list", {
            "environment_id": environment_id,
            "policies": policies,
            "total_count": len(policies)
        })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        logger.error(f"Failed to list reward policies: {e}")
        error_response = create_websocket_message("error", {
            "message": f"Failed to list reward policies: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_delete_reward_policy(connection_id: str, data: Dict[str, Any]):
    """Handle delete reward policy request."""
    try:
        environment_id = data.get("environment_id")
        policy_id = data.get("policy_id")

        if not environment_id or not policy_id:
            raise ValueError("Missing environment_id or policy_id")

        policy_manager = get_reward_policy_manager()
        success = policy_manager.delete_policy(environment_id, policy_id)

        if success:
            response = create_websocket_message("reward_policy_deleted", {
                "policy_id": policy_id,
                "environment_id": environment_id
            })
        else:
            response = create_websocket_message("error", {
                "message": f"Failed to delete policy {policy_id}"
            })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        logger.error(f"Failed to delete reward policy: {e}")
        error_response = create_websocket_message("error", {
            "message": f"Failed to delete reward policy: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_get_reward_templates(connection_id: str, data: Dict[str, Any]):
    """Handle get reward templates request."""
    try:
        environment_id = data.get("environment_id")

        if not environment_id:
            raise ValueError("Missing environment_id")

        template_names = get_available_templates()

        templates = []
        for name in template_names:
            template = create_template(name, environment_id)
            templates.append({
                "id": template.id,
                "name": template.name,
                "description": template.description,
                "rule_count": len(template.rules),
                "template_type": name
            })

        response = create_websocket_message("reward_templates_list", {
            "environment_id": environment_id,
            "templates": templates
        })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        logger.error(f"Failed to get reward templates: {e}")
        error_response = create_websocket_message("error", {
            "message": f"Failed to get reward templates: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_load_reward_template(connection_id: str, data: Dict[str, Any]):
    """Handle load reward template request."""
    try:
        environment_id = data.get("environment_id")
        template_type = data.get("template_type")

        if not environment_id or not template_type:
            raise ValueError("Missing environment_id or template_type")

        template = create_template(template_type, environment_id)

        response = create_websocket_message("reward_template_loaded", {
            "policy": template.to_dict()
        })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        logger.error(f"Failed to load reward template: {e}")
        error_response = create_websocket_message("error", {
            "message": f"Failed to load reward template: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)
