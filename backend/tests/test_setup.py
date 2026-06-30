#!/usr/bin/env python3
"""
Simple test script to validate the RL Playground Backend setup.
This script tests basic functionality without requiring full dependencies.
"""

import sys
import os
# Add parent directory to path so we can import from the main package
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def test_imports():
    """Test if core modules can be imported."""
    print("Testing imports...")
    
    try:
        from core.config import WEBSOCKET_HOST, WEBSOCKET_PORT
        print("✓ Config module imported successfully")
    except ImportError as e:
        print(f"✗ Config import failed: {e}")
        return False
    
    try:
        from training.algorithm_configs import ALGORITHM_CONFIGS, ENVIRONMENT_CATEGORIES
        print("✓ Algorithm configs imported successfully")
    except ImportError as e:
        print(f"✗ Algorithm configs import failed: {e}")
        return False
    
    try:
        from utils.serialization import serialize_observation, create_websocket_message
        print("✓ Serialization utils imported successfully")
    except ImportError as e:
        print(f"✗ Serialization utils import failed: {e}")
        return False
    
    return True

def test_config_values():
    """Test configuration values."""
    print("\nTesting configuration values...")
    
    from core.config import WEBSOCKET_HOST, WEBSOCKET_PORT, MAX_CONCURRENT_SESSIONS
    from training.algorithm_configs import ALGORITHM_CONFIGS
    
    # Test basic config
    assert isinstance(WEBSOCKET_HOST, str), "WEBSOCKET_HOST should be string"
    assert isinstance(WEBSOCKET_PORT, int), "WEBSOCKET_PORT should be integer"
    assert isinstance(MAX_CONCURRENT_SESSIONS, int), "MAX_CONCURRENT_SESSIONS should be integer"
    print("✓ Basic configuration values are valid")
    
    # Test algorithm configs
    assert len(ALGORITHM_CONFIGS) > 0, "Should have algorithm configurations"
    for algo_name, config in ALGORITHM_CONFIGS.items():
        assert "description" in config, f"Algorithm {algo_name} missing description"
        assert "action_space_type" in config, f"Algorithm {algo_name} missing action_space_type"
    print(f"✓ Algorithm configurations valid ({len(ALGORITHM_CONFIGS)} algorithms)")
    
    return True

def test_serialization():
    """Test serialization functions."""
    print("\nTesting serialization functions...")
    
    from utils.serialization import (
        serialize_observation, 
        serialize_action, 
        create_websocket_message,
        parse_websocket_message
    )
    import numpy as np
    
    # Test observation serialization
    obs = np.array([1.0, 2.0, 3.0])
    serialized_obs = serialize_observation(obs)
    assert isinstance(serialized_obs, list), "Serialized observation should be list"
    assert serialized_obs == [1.0, 2.0, 3.0], "Serialized values should match"
    print("✓ Observation serialization works")
    
    # Test action serialization
    action = np.array(1)
    serialized_action = serialize_action(action)
    assert isinstance(serialized_action, (int, float)), "Serialized action should be number"
    print("✓ Action serialization works")
    
    # Test WebSocket message creation
    message = create_websocket_message("test", {"key": "value"}, "session123")
    parsed = parse_websocket_message(message)
    assert parsed["type"] == "test", "Message type should be preserved"
    assert parsed["data"]["key"] == "value", "Message data should be preserved"
    assert parsed["session_id"] == "session123", "Session ID should be preserved"
    print("✓ WebSocket message serialization works")
    
    return True

def test_environment_configs():
    """Test environment configurations."""
    print("\nTesting environment configurations...")
    
    from training.algorithm_configs import ENVIRONMENT_CATEGORIES
    
    # Check structure
    assert isinstance(ENVIRONMENT_CATEGORIES, dict), "Environment categories should be dict"
    
    total_envs = 0
    for category_id, category_data in ENVIRONMENT_CATEGORIES.items():
        assert "name" in category_data, f"Category {category_id} missing name"
        assert "environments" in category_data, f"Category {category_id} missing environments"
        
        for env in category_data["environments"]:
            required_fields = ["id", "name", "description", "difficulty", "action_space", "observation_space"]
            for field in required_fields:
                assert field in env, f"Environment {env.get('id', 'unknown')} missing {field}"
            total_envs += 1
    
    print(f"✓ Environment configurations valid ({total_envs} environments)")
    return True

def test_directory_structure():
    """Test if required directories exist."""
    print("\nTesting directory structure...")
    
    required_dirs = ["models", "utils"]
    for dirname in required_dirs:
        if not os.path.exists(dirname):
            os.makedirs(dirname)
            print(f"✓ Created directory: {dirname}")
        else:
            print(f"✓ Directory exists: {dirname}")
    
    return True

def main():
    """Run all tests."""
    print("RL Playground Backend - Setup Validation")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_config_values,
        test_serialization,
        test_environment_configs,
        test_directory_structure
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"✗ Test {test.__name__} failed with exception: {e}")
            failed += 1
    
    print("\n" + "=" * 50)
    print(f"Tests completed: {passed} passed, {failed} failed")
    
    if failed == 0:
        print("🎉 All tests passed! Backend setup is valid.")
        print("\nNext steps:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Start server: python main.py")
        print("3. Connect via WebSocket at ws://localhost:8000/ws")
        return 0
    else:
        print("❌ Some tests failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
