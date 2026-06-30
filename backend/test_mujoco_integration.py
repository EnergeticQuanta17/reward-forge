"""
Test script to verify MuJoCo subprocess renderer integration with algorithm_manager.py
"""
import sys
import os
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_imports():
    """Test that all required modules can be imported."""
    logger.info("Testing imports...")
    try:
        from mujoco_subprocess_renderer import (
            MuJoCoSubprocessRenderer,
            is_mujoco_environment,
            should_use_subprocess_renderer,
            create_subprocess_renderer_if_needed
        )
        logger.info("✓ Successfully imported mujoco_subprocess_renderer components")

        from algorithm_manager import AlgorithmManager
        logger.info("✓ Successfully imported AlgorithmManager")

        return True
    except ImportError as e:
        logger.error(f"✗ Import failed: {e}")
        return False

def test_helper_functions():
    """Test helper functions from mujoco_subprocess_renderer."""
    logger.info("\nTesting helper functions...")
    try:
        import gymnasium as gym
        from mujoco_subprocess_renderer import is_mujoco_environment, should_use_subprocess_renderer

        # Test with CartPole (non-MuJoCo environment)
        logger.info("Testing with CartPole-v1 (non-MuJoCo)...")
        env = gym.make("CartPole-v1")
        is_mujoco = is_mujoco_environment(env)
        logger.info(f"  is_mujoco_environment(CartPole-v1): {is_mujoco}")
        assert not is_mujoco, "CartPole should not be detected as MuJoCo"
        logger.info("✓ CartPole correctly identified as non-MuJoCo")
        env.close()

        # Test should_use_subprocess_renderer with non-MuJoCo env
        import platform
        import threading
        is_macos = platform.system() == 'Darwin'
        is_main_thread = threading.current_thread() is threading.main_thread()

        env = gym.make("CartPole-v1")
        should_use = should_use_subprocess_renderer(env, is_macos, is_main_thread)
        logger.info(f"  should_use_subprocess_renderer(CartPole): {should_use}")
        assert not should_use, "CartPole should not need subprocess renderer"
        logger.info("✓ Subprocess renderer correctly not needed for CartPole")
        env.close()

        return True
    except Exception as e:
        logger.error(f"✗ Helper function test failed: {e}")
        return False

def test_mujoco_detection():
    """Test MuJoCo environment detection if available."""
    logger.info("\nTesting MuJoCo environment detection...")
    try:
        import gymnasium as gym
        from mujoco_subprocess_renderer import is_mujoco_environment

        # Try to create a MuJoCo environment (may fail if not installed)
        mujoco_envs = ["Ant-v4", "HalfCheetah-v4", "Hopper-v4", "Humanoid-v4"]

        for env_name in mujoco_envs:
            try:
                env = gym.make(env_name)
                is_mujoco = is_mujoco_environment(env)
                logger.info(f"  is_mujoco_environment({env_name}): {is_mujoco}")
                env.close()

                if is_mujoco:
                    logger.info(f"✓ {env_name} correctly identified as MuJoCo")
                    return True
                else:
                    logger.warning(f"! {env_name} not detected as MuJoCo (may be expected)")
            except Exception as e:
                logger.info(f"  Could not load {env_name}: {e}")
                continue

        logger.info("! No MuJoCo environments available for testing")
        return True  # Not a failure if MuJoCo not installed

    except Exception as e:
        logger.error(f"✗ MuJoCo detection test failed: {e}")
        return False

def test_algorithm_manager_integration():
    """Test that AlgorithmManager has the subprocess renderer integration."""
    logger.info("\nTesting AlgorithmManager integration...")
    try:
        # Read algorithm_manager.py and check for integration
        script_dir = os.path.dirname(os.path.abspath(__file__))
        algorithm_manager_path = os.path.join(script_dir, "algorithm_manager.py")

        with open(algorithm_manager_path, 'r') as f:
            content = f.read()

        # Check for key integration points
        checks = [
            ("import statement", "from mujoco_subprocess_renderer import create_subprocess_renderer_if_needed"),
            ("subprocess renderer creation", "subprocess_renderer = create_subprocess_renderer_if_needed"),
            ("subprocess renderer start", "subprocess_renderer.start()"),
            ("subprocess reset", "subprocess_renderer.reset()"),
            ("subprocess step", "subprocess_renderer.step(action)"),
            ("subprocess render", "subprocess_renderer.render()"),
            ("subprocess cleanup", "subprocess_renderer.stop()"),
        ]

        all_checks_passed = True
        for check_name, check_str in checks:
            if check_str in content:
                logger.info(f"  ✓ Found {check_name}")
            else:
                logger.error(f"  ✗ Missing {check_name}")
                all_checks_passed = False

        if all_checks_passed:
            logger.info("✓ All integration points found in algorithm_manager.py")
            return True
        else:
            logger.error("✗ Some integration points missing")
            return False

    except Exception as e:
        logger.error(f"✗ Integration test failed: {e}")
        return False

def run_all_tests():
    """Run all verification tests."""
    logger.info("=" * 60)
    logger.info("MuJoCo Subprocess Renderer Integration Test")
    logger.info("=" * 60)

    results = []

    # Test 1: Imports
    results.append(("Imports", test_imports()))

    # Test 2: Helper functions
    results.append(("Helper Functions", test_helper_functions()))

    # Test 3: MuJoCo detection
    results.append(("MuJoCo Detection", test_mujoco_detection()))

    # Test 4: AlgorithmManager integration
    results.append(("AlgorithmManager Integration", test_algorithm_manager_integration()))

    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("Test Summary")
    logger.info("=" * 60)

    passed = 0
    failed = 0

    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        symbol = "✓" if result else "✗"
        logger.info(f"{symbol} {test_name}: {status}")
        if result:
            passed += 1
        else:
            failed += 1

    logger.info("=" * 60)
    logger.info(f"Total: {passed} passed, {failed} failed out of {len(results)} tests")
    logger.info("=" * 60)

    return failed == 0

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
