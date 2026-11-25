"""
Configuration loader and manager for dynamic environment and algorithm loading.

This module provides functionality to:
- Load environment and algorithm configurations from JSON files
- Validate configuration schemas
- Provide dynamic access to environment and algorithm metadata
- Support filtering and searching of configurations
"""

import json
import os
import logging
from typing import Dict, List, Any, Optional, Union
from pathlib import Path
import gymnasium as gym
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)

# Optional import for gymnasium - fallback gracefully if not available
try:
    import gymnasium as gym
    GYMNASIUM_AVAILABLE = True
except ImportError:
    gym = None
    GYMNASIUM_AVAILABLE = False
    logger.warning("Gymnasium not available - some validation features will be limited")

class ConfigType(Enum):
    """Types of configuration files."""
    ENVIRONMENT = "environments"
    ALGORITHM = "algorithms"
    CATEGORY = "categories"

@dataclass
class ValidationResult:
    """Result of configuration validation."""
    is_valid: bool
    errors: List[str]
    warnings: List[str]

class ConfigManager:
    """Manages loading and access to environment and algorithm configurations."""
    
    def __init__(self, config_root: str = None):
        """
        Initialize the configuration manager.
        
        Args:
            config_root: Root directory containing configuration files.
                        Defaults to configs/ in the same directory as this file.
        """
        if config_root is None:
            # config_loader.py moved to training/ — walk up one level to backend root
            current_dir = Path(__file__).parent.parent
            config_root = current_dir / "configs"
        
        self.config_root = Path(config_root)
        self.environments: Dict[str, Dict[str, Any]] = {}
        self.algorithms: Dict[str, Dict[str, Any]] = {}
        self.categories: Dict[str, Dict[str, Any]] = {}
        
        # Load all configurations
        self._load_all_configs()
        logger.info(f"ConfigManager initialized with {len(self.environments)} environments, "
                   f"{len(self.algorithms)} algorithms, {len(self.categories)} categories")
    
    def _load_all_configs(self):
        """Load all configuration files."""
        try:
            self._load_config_type(ConfigType.ENVIRONMENT)
            self._load_config_type(ConfigType.ALGORITHM)
            self._load_config_type(ConfigType.CATEGORY)
        except Exception as e:
            logger.error(f"Failed to load configurations: {e}")
            raise
    
    def _load_config_type(self, config_type: ConfigType):
        """Load configurations of a specific type."""
        config_dir = self.config_root / config_type.value
        
        if not config_dir.exists():
            logger.warning(f"Configuration directory not found: {config_dir}")
            return
        
        # Map config types to their storage dictionaries
        if config_type == ConfigType.ENVIRONMENT:
            target_dict = self.environments
        elif config_type == ConfigType.ALGORITHM:
            target_dict = self.algorithms
        elif config_type == ConfigType.CATEGORY:
            target_dict = self.categories
        else:
            logger.error(f"Unknown config type: {config_type}")
            return
        
        for config_file in config_dir.glob("*.json"):
            try:
                with open(config_file, 'r', encoding='utf-8') as f:
                    config_data = json.load(f)
                
                config_id = config_data.get('id', config_file.stem)
                
                # Validate configuration
                validation = self._validate_config(config_data, config_type)
                if validation.warnings:
                    for warning in validation.warnings:
                        logger.warning(f"Config {config_file.name}: {warning}")
                
                if not validation.is_valid:
                    logger.error(f"Invalid configuration in {config_file.name}: {validation.errors}")
                    continue
                
                # Add file metadata
                config_data['_metadata'] = {
                    'file_path': str(config_file),
                    'file_name': config_file.name,
                    'loaded_at': None  # Will be set when actually loaded
                }
                
                target_dict[config_id] = config_data
                logger.debug(f"Loaded {config_type.value} configuration: {config_id}")
                
            except json.JSONDecodeError as e:
                logger.error(f"Invalid JSON in {config_file}: {e}")
            except Exception as e:
                logger.error(f"Failed to load {config_file}: {e}")
    
    def _validate_config(self, config: Dict[str, Any], config_type: ConfigType) -> ValidationResult:
        """Validate a configuration against its schema."""
        errors = []
        warnings = []
        
        # Basic validation - ensure required fields exist
        required_fields = {
            ConfigType.ENVIRONMENT: ['id', 'name', 'category', 'description'],
            ConfigType.ALGORITHM: ['id', 'name', 'category', 'description'],
            ConfigType.CATEGORY: ['id', 'name', 'description']
        }
        
        for field in required_fields[config_type]:
            if field not in config:
                errors.append(f"Missing required field: {field}")
        
        # Environment-specific validation
        if config_type == ConfigType.ENVIRONMENT:
            # Validate action space
            if 'action_space' in config:
                action_space = config['action_space']
                if 'type' not in action_space:
                    errors.append("action_space missing 'type' field")
            
            # Validate observation space
            if 'observation_space' in config:
                obs_space = config['observation_space']
                if 'type' not in obs_space:
                    errors.append("observation_space missing 'type' field")
            
            # Check if environment is actually available in gymnasium
            env_id = config.get('id')
            if config.get('gpu'):
                pass  # GPU (mjx) catalog env: lives in Brax/Playground, not in the Gymnasium registry
            elif env_id and GYMNASIUM_AVAILABLE:
                try:
                    # Try to create the environment to verify it exists
                    test_env = gym.make(env_id)
                    test_env.close()
                except Exception as e:
                    warnings.append(f"Environment {env_id} not available in gymnasium: {e}")
            elif env_id and not GYMNASIUM_AVAILABLE:
                warnings.append(f"Cannot validate environment {env_id} - gymnasium not available")
        
        # Algorithm-specific validation
        elif config_type == ConfigType.ALGORITHM:
            if 'hyperparameters' in config:
                hyperparams = config['hyperparameters']
                for param_name, param_config in hyperparams.items():
                    if not isinstance(param_config, dict):
                        errors.append(f"Hyperparameter {param_name} must be a dictionary")
                    else:
                        required_param_fields = ['default', 'type', 'description']
                        for field in required_param_fields:
                            if field not in param_config:
                                warnings.append(f"Hyperparameter {param_name} missing field: {field}")
        
        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings
        )
    
    def get_environment(self, env_id: str) -> Optional[Dict[str, Any]]:
        """Get environment configuration by ID."""
        return self.environments.get(env_id)
    
    def get_algorithm(self, algo_id: str) -> Optional[Dict[str, Any]]:
        """Get algorithm configuration by ID."""
        return self.algorithms.get(algo_id)
    
    def get_category(self, category_id: str) -> Optional[Dict[str, Any]]:
        """Get category configuration by ID."""
        return self.categories.get(category_id)
    
    def list_environments(self, category: Optional[str] = None, 
                         tags: Optional[List[str]] = None,
                         difficulty: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        List environments with optional filtering.
        
        Args:
            category: Filter by category (e.g., 'classic_control')
            tags: Filter by tags (environment must have all specified tags)
            difficulty: Filter by difficulty level
            
        Returns:
            List of environment configurations matching the filters
        """
        envs = list(self.environments.values())
        
        if category:
            envs = [env for env in envs if env.get('category') == category]
        
        if tags:
            envs = [env for env in envs 
                   if all(tag in env.get('tags', []) for tag in tags)]
        
        if difficulty:
            envs = [env for env in envs if env.get('difficulty') == difficulty]
        
        return envs
    
    def list_algorithms(self, category: Optional[str] = None,
                       action_space_type: Optional[str] = None,
                       tags: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        List algorithms with optional filtering.
        
        Args:
            category: Filter by category (e.g., 'value_based')
            action_space_type: Filter by action space type ('discrete', 'continuous', 'both')
            tags: Filter by tags
            
        Returns:
            List of algorithm configurations matching the filters
        """
        algos = list(self.algorithms.values())
        
        if category:
            algos = [algo for algo in algos if algo.get('category') == category]
        
        if action_space_type:
            algos = [algo for algo in algos 
                    if algo.get('action_space_type') in [action_space_type, 'both']]
        
        if tags:
            algos = [algo for algo in algos
                    if all(tag in algo.get('tags', []) for tag in tags)]
        
        return algos
    
    def get_compatible_algorithms(self, env_id: str) -> List[Dict[str, Any]]:
        """Get algorithms compatible with a specific environment."""
        env_config = self.get_environment(env_id)
        if not env_config:
            return []
        
        # Get environment's action space type
        action_space = env_config.get('action_space', {})
        action_type = action_space.get('type', '').lower()
        
        # Map gymnasium action space types to our categories
        if action_type == 'discrete':
            compatible_type = 'discrete'
        elif action_type == 'box':
            compatible_type = 'continuous'
        else:
            compatible_type = 'both'  # For complex spaces, allow both types
        
        # Get algorithms that work with this action space type
        compatible_algos = []
        for algo in self.algorithms.values():
            algo_action_type = algo.get('action_space_type', 'both')
            
            if (algo_action_type == 'both' or 
                algo_action_type == compatible_type or
                compatible_type == 'both'):
                
                # Check explicit compatibility lists if they exist
                env_compatibility = algo.get('environment_compatibility', {})
                best_suited = env_compatibility.get('best_suited', [])
                not_compatible = env_compatibility.get('not_compatible', [])
                
                if env_id in not_compatible:
                    continue
                
                # Add compatibility score
                algo_copy = algo.copy()
                if env_id in best_suited:
                    algo_copy['compatibility_score'] = 'high'
                else:
                    algo_copy['compatibility_score'] = 'medium'
                
                compatible_algos.append(algo_copy)
        
        return compatible_algos
    
    def get_environment_categories(self) -> Dict[str, Dict[str, Any]]:
        """Get all environment categories with their associated environments."""
        result = {}
        
        for category_id, category_config in self.categories.items():
            category_envs = self.list_environments(category=category_id)
            
            result[category_id] = {
                **category_config,
                'environments': category_envs,
                'environment_count': len(category_envs)
            }
        
        return result
    
    def search_environments(self, query: str) -> List[Dict[str, Any]]:
        """Search environments by name, description, or tags."""
        query = query.lower()
        results = []
        
        for env in self.environments.values():
            # Search in name, description, and tags
            searchable_text = [
                env.get('name', '').lower(),
                env.get('description', '').lower(),
                ' '.join(env.get('tags', [])).lower()
            ]
            
            if any(query in text for text in searchable_text):
                results.append(env)
        
        return results
    
    def search_algorithms(self, query: str) -> List[Dict[str, Any]]:
        """Search algorithms by name, description, or tags."""
        query = query.lower()
        results = []
        
        for algo in self.algorithms.values():
            # Search in name, description, and tags
            searchable_text = [
                algo.get('name', '').lower(),
                algo.get('description', '').lower(),
                ' '.join(algo.get('tags', [])).lower()
            ]
            
            if any(query in text for text in searchable_text):
                results.append(algo)
        
        return results
    
    def get_recommended_hyperparameters(self, algo_id: str, env_id: str) -> Dict[str, Any]:
        """Get recommended hyperparameters for a specific algorithm-environment combination."""
        algo_config = self.get_algorithm(algo_id)
        env_config = self.get_environment(env_id)
        
        if not algo_config or not env_config:
            return {}
        
        # Start with algorithm defaults
        defaults = {}
        hyperparams = algo_config.get('hyperparameters', {})
        for param_name, param_config in hyperparams.items():
            defaults[param_name] = param_config.get('default')
        
        # Check for environment-specific recommendations in algorithm config
        recommended = algo_config.get('recommended_hyperparameters', {})
        if env_id in recommended:
            defaults.update(recommended[env_id])
        
        # Check for algorithm-specific recommendations in environment config
        env_recommended = env_config.get('recommended_hyperparameters', {})
        if algo_id in env_recommended:
            defaults.update(env_recommended[algo_id])
        
        return defaults
    
    def validate_hyperparameters(self, algo_id: str, hyperparams: Dict[str, Any]) -> ValidationResult:
        """Validate hyperparameters against algorithm configuration."""
        algo_config = self.get_algorithm(algo_id)
        if not algo_config:
            return ValidationResult(False, [f"Algorithm {algo_id} not found"], [])
        
        errors = []
        warnings = []
        
        algo_hyperparams = algo_config.get('hyperparameters', {})
        
        for param_name, param_value in hyperparams.items():
            if param_name not in algo_hyperparams:
                warnings.append(f"Unknown hyperparameter: {param_name}")
                continue
            
            param_config = algo_hyperparams[param_name]
            param_type = param_config.get('type')
            param_range = param_config.get('range')
            
            # Type validation
            if param_type == 'int' and not isinstance(param_value, int):
                try:
                    param_value = int(param_value)
                except (ValueError, TypeError):
                    errors.append(f"Parameter {param_name} must be an integer")
                    continue
            elif param_type == 'float' and not isinstance(param_value, (int, float)):
                try:
                    param_value = float(param_value)
                except (ValueError, TypeError):
                    errors.append(f"Parameter {param_name} must be a number")
                    continue
            
            # Range validation
            if param_range and isinstance(param_range, list) and len(param_range) == 2:
                min_val, max_val = param_range
                if param_value < min_val or param_value > max_val:
                    warnings.append(f"Parameter {param_name} = {param_value} is outside recommended range [{min_val}, {max_val}]")
        
        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings
        )
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about loaded configurations."""
        return {
            'environments': {
                'total': len(self.environments),
                'by_category': {
                    cat_id: len(self.list_environments(category=cat_id))
                    for cat_id in self.categories.keys()
                },
                'by_difficulty': {
                    difficulty: len(self.list_environments(difficulty=difficulty))
                    for difficulty in ['Easy', 'Medium', 'Hard']
                }
            },
            'algorithms': {
                'total': len(self.algorithms),
                'by_category': {
                    cat: len([a for a in self.algorithms.values() if a.get('category') == cat])
                    for cat in set(a.get('category') for a in self.algorithms.values())
                },
                'by_action_space': {
                    space_type: len(self.list_algorithms(action_space_type=space_type))
                    for space_type in ['discrete', 'continuous', 'both']
                }
            },
            'categories': len(self.categories)
        }
    
    def reload_configs(self):
        """Reload all configuration files."""
        self.environments.clear()
        self.algorithms.clear()
        self.categories.clear()
        self._load_all_configs()
        logger.info("Configuration files reloaded")

# Global instance
_config_manager = None

def get_config_manager() -> ConfigManager:
    """Get the global configuration manager instance."""
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager()
    return _config_manager

# Convenience functions
def get_environment_config(env_id: str) -> Optional[Dict[str, Any]]:
    """Get environment configuration by ID."""
    return get_config_manager().get_environment(env_id)

def get_algorithm_config(algo_id: str) -> Optional[Dict[str, Any]]:
    """Get algorithm configuration by ID."""
    return get_config_manager().get_algorithm(algo_id)

def list_available_environments(**filters) -> List[Dict[str, Any]]:
    """List available environments with optional filtering."""
    return get_config_manager().list_environments(**filters)

def list_available_algorithms(**filters) -> List[Dict[str, Any]]:
    """List available algorithms with optional filtering."""
    return get_config_manager().list_algorithms(**filters)

def get_compatible_algorithms_for_env(env_id: str) -> List[Dict[str, Any]]:
    """Get algorithms compatible with a specific environment."""
    return get_config_manager().get_compatible_algorithms(env_id)
