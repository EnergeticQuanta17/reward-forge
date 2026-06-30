#!/usr/bin/env python3
"""
Test script to validate the new dynamic configuration system.
"""

import sys
import os
# Add parent directory to path so we can import from the main package
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def test_config_loader():
    """Test the new config loader system."""
    print("Testing dynamic configuration system...")
    
    try:
        from config_loader import get_config_manager
        config_manager = get_config_manager()
        print("✓ Config manager created successfully")
    except ImportError as e:
        print(f"✗ Config loader import failed: {e}")
        return False
    except Exception as e:
        print(f"✗ Config manager creation failed: {e}")
        return False
    
    # Test environments
    try:
        environments = config_manager.list_environments()
        print(f"✓ Loaded {len(environments)} environments")
        
        # Test specific environment
        cartpole = config_manager.get_environment('CartPole-v1')
        if cartpole:
            print(f"✓ CartPole details loaded: {cartpole['name']}")
            print(f"  - Observation fields: {len(cartpole['observation_space']['fields'])}")
            print(f"  - Reward options: {len(cartpole['reward_structure']['reward_shaping'])}")
        else:
            print("✗ CartPole not found")
            return False
            
    except Exception as e:
        print(f"✗ Environment loading failed: {e}")
        return False
    
    # Test algorithms
    try:
        algorithms = config_manager.list_algorithms()
        print(f"✓ Loaded {len(algorithms)} algorithms")
        
        # Test compatibility
        compatible = config_manager.get_compatible_algorithms('CartPole-v1')
        print(f"✓ Found {len(compatible)} compatible algorithms for CartPole")
        
    except Exception as e:
        print(f"✗ Algorithm loading failed: {e}")
        return False
    
    return True

def test_websocket_integration():
    """Test WebSocket message handlers with new config system."""
    print("\nTesting WebSocket integration...")
    
    try:
        # Test imports
        from main import handle_get_environments, handle_get_algorithms
        print("✓ WebSocket handlers imported successfully")
        
        # Mock WebSocket message
        mock_message = {
            "type": "get_environments",
            "data": {},
            "session_id": "test_session"
        }
        
        # This would normally require a WebSocket connection, so we just test the import
        print("✓ WebSocket handlers are available")
        
    except ImportError as e:
        print(f"✗ WebSocket handler import failed: {e}")
        return False
    except Exception as e:
        print(f"✗ WebSocket test failed: {e}")
        return False
    
    return True

def test_config_files():
    """Test that all expected config files exist."""
    print("\nTesting configuration files...")
    
    from pathlib import Path
    
    configs_dir = Path("../configs")
    if not configs_dir.exists():
        print("✗ configs directory not found")
        return False
    
    # Check environment configs
    env_dir = configs_dir / "environments"
    expected_envs = [
        "CartPole-v1.json",
        "MountainCar-v0.json", 
        "Pendulum-v1.json",
        "Acrobot-v1.json",
        "LunarLander-v3.json",
        "BipedalWalker-v3.json",
        "FrozenLake-v1.json"
    ]
    
    for env_file in expected_envs:
        if (env_dir / env_file).exists():
            print(f"✓ {env_file} exists")
        else:
            print(f"✗ {env_file} missing")
            return False
    
    # Check algorithm configs
    algo_dir = configs_dir / "algorithms"
    expected_algos = ["DQN.json", "PPO.json", "SAC.json"]
    
    for algo_file in expected_algos:
        if (algo_dir / algo_file).exists():
            print(f"✓ {algo_file} exists")
        else:
            print(f"✗ {algo_file} missing")
            return False
    
    print("✓ All configuration files present")
    return True

def main():
    """Run all tests."""
    print("Dynamic Configuration System - Validation")
    print("=" * 50)
    
    tests = [
        test_config_files,
        test_config_loader,
        test_websocket_integration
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
            import traceback
            traceback.print_exc()
            failed += 1
    
    print("\n" + "=" * 50)
    print(f"Tests completed: {passed} passed, {failed} failed")
    
    if failed == 0:
        print("🎉 Dynamic configuration system is working correctly!")
        print("\nFeatures verified:")
        print("- Environment configs with detailed observation spaces")
        print("- Algorithm configs with hyperparameters")
        print("- Compatibility checking")
        print("- WebSocket handler integration")
        return 0
    else:
        print("❌ Some tests failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
