import logging
from typing import Dict, Any
from datetime import datetime

from utils.serialization import create_websocket_message
from training.config_loader import get_config_manager
from training.environment_reference import get_environment_reference
from app import state

logger = logging.getLogger(__name__)


async def handle_get_environments(connection_id: str, data: Dict[str, Any]):
    """Handle get environments request with dynamic configuration loading."""
    try:
        config_manager = get_config_manager()

        category_filter = data.get("category")
        tags_filter = data.get("tags")
        difficulty_filter = data.get("difficulty")
        search_query = data.get("search")

        if search_query:
            environments = config_manager.search_environments(search_query)
        else:
            environments = config_manager.list_environments(
                category=category_filter,
                tags=tags_filter,
                difficulty=difficulty_filter
            )

        categories = config_manager.get_environment_categories()
        stats = config_manager.get_statistics()

        response = create_websocket_message("environments_list", {
            "environments": environments,
            "categories": categories,
            "statistics": stats['environments'],
            "total_count": len(environments),
            "filters_applied": {
                "category": category_filter,
                "tags": tags_filter,
                "difficulty": difficulty_filter,
                "search": search_query
            }
        })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        logger.error(f"Failed to get environments: {e}")
        error_response = create_websocket_message("error", {
            "message": f"Failed to get environments: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_get_algorithms(connection_id: str, data: Dict[str, Any]):
    """Handle get algorithms request with dynamic configuration loading."""
    try:
        config_manager = get_config_manager()

        category_filter = data.get("category")
        action_space_filter = data.get("action_space_type")
        tags_filter = data.get("tags")
        search_query = data.get("search")
        environment_id = data.get("environment_id")

        if search_query:
            algorithms = config_manager.search_algorithms(search_query)
        elif environment_id:
            algorithms = config_manager.get_compatible_algorithms(environment_id)
        else:
            algorithms = config_manager.list_algorithms(
                category=category_filter,
                action_space_type=action_space_filter,
                tags=tags_filter
            )

        stats = config_manager.get_statistics()

        response = create_websocket_message("algorithms_list", {
            "algorithms": algorithms,
            "statistics": stats['algorithms'],
            "total_count": len(algorithms),
            "filters_applied": {
                "category": category_filter,
                "action_space_type": action_space_filter,
                "tags": tags_filter,
                "search": search_query,
                "environment_id": environment_id
            }
        })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        logger.error(f"Failed to get algorithms: {e}")
        error_response = create_websocket_message("error", {
            "message": f"Failed to get algorithms: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_get_environment_details(connection_id: str, data: Dict[str, Any]):
    """Handle request for detailed environment information."""
    try:
        env_id = data.get("environment_id")
        if not env_id:
            raise ValueError("Missing environment_id")

        config_manager = get_config_manager()
        env_config = config_manager.get_environment(env_id)

        if not env_config:
            raise ValueError(f"Environment {env_id} not found")

        compatible_algorithms = config_manager.get_compatible_algorithms(env_id)

        response = create_websocket_message("environment_details", {
            "environment": env_config,
            "reference": get_environment_reference(env_id),
            "compatible_algorithms": compatible_algorithms
        })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        logger.error(f"Failed to get environment details: {e}")
        error_response = create_websocket_message("error", {
            "message": f"Failed to get environment details: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_get_algorithm_details(connection_id: str, data: Dict[str, Any]):
    """Handle request for detailed algorithm information."""
    try:
        algo_id = data.get("algorithm_id")
        env_id = data.get("environment_id")

        if not algo_id:
            raise ValueError("Missing algorithm_id")

        config_manager = get_config_manager()
        algo_config = config_manager.get_algorithm(algo_id)

        if not algo_config:
            raise ValueError(f"Algorithm {algo_id} not found")

        recommended_hyperparams = {}
        if env_id:
            recommended_hyperparams = config_manager.get_recommended_hyperparameters(algo_id, env_id)

        response = create_websocket_message("algorithm_details", {
            "algorithm": algo_config,
            "recommended_hyperparameters": recommended_hyperparams,
            "environment_id": env_id
        })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        logger.error(f"Failed to get algorithm details: {e}")
        error_response = create_websocket_message("error", {
            "message": f"Failed to get algorithm details: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_validate_hyperparameters(connection_id: str, data: Dict[str, Any]):
    """Handle hyperparameter validation request."""
    try:
        algo_id = data.get("algorithm_id")
        hyperparams = data.get("hyperparameters", {})

        if not algo_id:
            raise ValueError("Missing algorithm_id")

        config_manager = get_config_manager()
        validation_result = config_manager.validate_hyperparameters(algo_id, hyperparams)

        response = create_websocket_message("hyperparameter_validation", {
            "algorithm_id": algo_id,
            "is_valid": validation_result.is_valid,
            "errors": validation_result.errors,
            "warnings": validation_result.warnings,
            "validated_hyperparameters": hyperparams
        })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        logger.error(f"Failed to validate hyperparameters: {e}")
        error_response = create_websocket_message("error", {
            "message": f"Failed to validate hyperparameters: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)


async def handle_get_config_statistics(connection_id: str, data: Dict[str, Any]):
    """Handle request for configuration statistics."""
    try:
        config_manager = get_config_manager()
        stats = config_manager.get_statistics()

        response = create_websocket_message("config_statistics", {
            "statistics": stats,
            "timestamp": datetime.utcnow().isoformat()
        })

        await state.manager.send_message(connection_id, response)

    except Exception as e:
        logger.error(f"Failed to get config statistics: {e}")
        error_response = create_websocket_message("error", {
            "message": f"Failed to get config statistics: {str(e)}"
        })
        await state.manager.send_message(connection_id, error_response)
