"""
Stage 2 Multi-Agent Testing Script
===================================

Tests the PettingZoo integration and multi-agent training functionality.

Run this script to verify:
1. PettingZoo environments can be created
2. Multi-agent environments work with unified wrapper
3. IPPO trainer can be created
4. Basic multi-agent training loop works

Usage:
    # First install PettingZoo:
    pip install pettingzoo[mpe] supersuit

    # Then run test:
    python test_stage2_multiagent.py
"""

import sys
import traceback
from typing import List, Tuple

# Test results tracking
test_results: List[Tuple[str, bool, str]] = []


def test_result(test_name: str, passed: bool, message: str = ""):
    """Record a test result."""
    test_results.append((test_name, passed, message))
    status = "✅ PASS" if passed else "❌ FAIL"
    print(f"{status}: {test_name}")
    if message:
        print(f"   {message}")

test_result.__test__ = False


def print_test_summary():
    """Print summary of all test results."""
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)

    passed = sum(1 for _, p, _ in test_results if p)
    total = len(test_results)

    for name, passed_flag, message in test_results:
        status = "✅" if passed_flag else "❌"
        print(f"{status} {name}")
        if not passed_flag and message:
            print(f"   Error: {message}")

    print("=" * 70)
    print(f"Results: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 All tests passed! Stage 2 is working.")
    else:
        print(f"⚠️  {total - passed} test(s) failed. Review errors above.")

    return passed == total


# ============================================================================
# Test 1: PettingZoo Installation
# ============================================================================

def test_pettingzoo_installation():
    """Test that PettingZoo is installed."""
    print("\n" + "=" * 70)
    print("TEST 1: PettingZoo Installation")
    print("=" * 70)

    try:
        import pettingzoo
        test_result("Import pettingzoo", True, f"Version: {pettingzoo.__version__}")
    except ImportError as e:
        test_result("Import pettingzoo", False,
                   "Install with: pip install pettingzoo[mpe]")
        return False

    try:
        from pettingzoo.mpe import simple_spread_v3
        test_result("Import simple_spread_v3", True)
    except ImportError as e:
        test_result("Import simple_spread_v3", False, str(e))
        return False

    try:
        import supersuit
        test_result("Import supersuit", True)
    except ImportError as e:
        test_result("Import supersuit", False,
                   "Install with: pip install supersuit")

    return True


# ============================================================================
# Test 2: PettingZoo Adapter
# ============================================================================

def test_pettingzoo_adapter():
    """Test PettingZoo adapter."""
    print("\n" + "=" * 70)
    print("TEST 2: PettingZoo Adapter")
    print("=" * 70)

    try:
        from pettingzoo_adapter import (
            PettingZooParallelWrapper,
            create_pettingzoo_env,
            register_pettingzoo_environments
        )
        test_result("Import pettingzoo_adapter", True)
    except ImportError as e:
        test_result("Import pettingzoo_adapter", False, str(e))
        return False

    # Test environment creation
    try:
        env = create_pettingzoo_env('simple_spread_v3')
        test_result("Create simple_spread_v3", True,
                   f"Created environment")

        # Test properties
        if env.num_agents == 3:
            test_result("Number of agents", True, "num_agents = 3")
        else:
            test_result("Number of agents", False,
                       f"Expected 3, got {env.num_agents}")

        if env.is_multi_agent:
            test_result("Is multi-agent", True)
        else:
            test_result("Is multi-agent", False)

        if len(env.agent_ids) == 3:
            test_result("Agent IDs", True, f"agent_ids = {env.agent_ids}")
        else:
            test_result("Agent IDs", False,
                       f"Expected 3 agent IDs, got {env.agent_ids}")

        # Test reset
        obs_dict, info_dict = env.reset()
        if len(obs_dict) == 3:
            test_result("Reset returns 3 observations", True,
                       f"Keys: {list(obs_dict.keys())}")
        else:
            test_result("Reset returns 3 observations", False,
                       f"Got {len(obs_dict)} observations")

        # Test step
        actions = {agent_id: env.action_spaces[agent_id].sample()
                   for agent_id in env.agent_ids}
        obs_dict, rewards_dict, dones_dict, truncated_dict, infos_dict = env.step(actions)

        if len(rewards_dict) == 3:
            test_result("Step returns 3 rewards", True,
                       f"Rewards: {rewards_dict}")
        else:
            test_result("Step returns 3 rewards", False)

        # Close environment
        env.close()
        test_result("Close environment", True)

        return True

    except Exception as e:
        test_result("PettingZoo adapter tests", False, str(e))
        traceback.print_exc()
        return False


# ============================================================================
# Test 3: EnvironmentManager Integration
# ============================================================================

def test_environment_manager_integration():
    """Test EnvironmentManager can create multi-agent environments."""
    print("\n" + "=" * 70)
    print("TEST 3: EnvironmentManager Integration")
    print("=" * 70)

    try:
        from environment_manager import EnvironmentManager
        from unified_environment_wrapper import is_multi_agent_env

        env_manager = EnvironmentManager()

        # Test multi-agent detection
        is_ma = is_multi_agent_env('simple_spread_v3')
        if is_ma:
            test_result("Detect multi-agent environment", True,
                       "simple_spread_v3 is multi-agent")
        else:
            test_result("Detect multi-agent environment", False)

        # Test create_unified_environment
        unified_env = env_manager.create_unified_environment('simple_spread_v3')

        if unified_env.is_multi_agent:
            test_result("Create unified multi-agent environment", True,
                       f"{unified_env.num_agents} agents")
        else:
            test_result("Create unified multi-agent environment", False)

        unified_env.close()
        return True

    except Exception as e:
        test_result("EnvironmentManager integration", False, str(e))
        traceback.print_exc()
        return False


# ============================================================================
# Test 4: Multi-Agent Algorithm Manager
# ============================================================================

def test_multi_agent_algorithm_manager():
    """Test MultiAgentAlgorithmManager."""
    print("\n" + "=" * 70)
    print("TEST 4: Multi-Agent Algorithm Manager")
    print("=" * 70)

    try:
        from multi_agent_algorithm_manager import (
            MultiAgentAlgorithmManager,
            IndependentPPOTrainer
        )
        test_result("Import MultiAgentAlgorithmManager", True)
    except ImportError as e:
        test_result("Import MultiAgentAlgorithmManager", False, str(e))
        return False

    # Test supported algorithms
    try:
        algorithms = MultiAgentAlgorithmManager.get_supported_algorithms()
        if 'IPPO' in algorithms:
            test_result("IPPO algorithm supported", True,
                       f"Supported: {list(algorithms.keys())}")
        else:
            test_result("IPPO algorithm supported", False)
    except Exception as e:
        test_result("Get supported algorithms", False, str(e))

    # Test trainer creation
    try:
        from environment_manager import EnvironmentManager

        env_manager = EnvironmentManager()
        env = env_manager.create_unified_environment('simple_spread_v3')

        trainer = MultiAgentAlgorithmManager.create_trainer(
            algorithm_name='IPPO',
            env=env,
            hyperparameters={'learning_rate': 3e-4},
            session_id='test-session'
        )

        if isinstance(trainer, IndependentPPOTrainer):
            test_result("Create IPPO trainer", True,
                       f"Trainer created with {len(trainer.policies)} policies")
        else:
            test_result("Create IPPO trainer", False,
                       f"Wrong type: {type(trainer)}")

        # Check policies created for each agent
        if len(trainer.policies) == 3:
            test_result("IPPO policies per agent", True,
                       f"3 policies created")
        else:
            test_result("IPPO policies per agent", False,
                       f"Expected 3, got {len(trainer.policies)}")

        env.close()
        return True

    except Exception as e:
        test_result("MultiAgentAlgorithmManager tests", False, str(e))
        traceback.print_exc()
        return False


# ============================================================================
# Test 5: Short Training Run
# ============================================================================

def test_short_training_run():
    """Test a very short multi-agent training run."""
    print("\n" + "=" * 70)
    print("TEST 5: Short Training Run (100 timesteps)")
    print("=" * 70)

    try:
        from environment_manager import EnvironmentManager
        from multi_agent_algorithm_manager import MultiAgentAlgorithmManager

        env_manager = EnvironmentManager()
        env = env_manager.create_unified_environment('simple_spread_v3')

        trainer = MultiAgentAlgorithmManager.create_trainer(
            algorithm_name='IPPO',
            env=env,
            hyperparameters={
                'learning_rate': 3e-4,
                'n_steps': 32,  # Small for quick test
                'batch_size': 16
            },
            session_id='test-training'
        )

        # Run very short training
        progress_updates = []

        def progress_callback(data):
            progress_updates.append(data)
            print(f"   Episode {data['episode']}: Global reward = {data['global_reward']:.2f}")

        print("   Starting training for 100 timesteps...")
        trainer.train(
            total_timesteps=100,
            progress_callback=progress_callback
        )

        if len(progress_updates) > 0:
            test_result("Training produces episodes", True,
                       f"{len(progress_updates)} episodes completed")
        else:
            test_result("Training produces episodes", False,
                       "No episodes completed")

        if len(trainer.training_data.episode_data) > 0:
            test_result("Training data collected", True,
                       f"{len(trainer.training_data.episode_data)} episodes recorded")
        else:
            test_result("Training data collected", False)

        env.close()
        test_result("Short training run completed", True)
        return True

    except Exception as e:
        test_result("Short training run", False, str(e))
        traceback.print_exc()
        return False


# ============================================================================
# Main Test Runner
# ============================================================================

def main():
    """Run all tests."""
    print("\n" + "=" * 70)
    print("STAGE 2 MULTI-AGENT TESTING")
    print("=" * 70)
    print("\nThis script tests PettingZoo integration and multi-agent training.")
    print("Make sure you've installed: pip install pettingzoo[mpe] supersuit\n")

    all_passed = True

    # Run all test suites
    all_passed &= test_pettingzoo_installation()

    if not all_passed:
        print("\n❌ PettingZoo not installed. Please install it first:")
        print("   pip install pettingzoo[mpe] supersuit")
        return 1

    all_passed &= test_pettingzoo_adapter()
    all_passed &= test_environment_manager_integration()
    all_passed &= test_multi_agent_algorithm_manager()
    all_passed &= test_short_training_run()

    # Print final summary
    success = print_test_summary()

    if success:
        print("\n✨ Stage 2 multi-agent support is working!")
        print("   You can now train multi-agent environments with IPPO.")
        print("\n   Next: Implement UI for multi-agent mode (Stage 3)")
        return 0
    else:
        print("\n⚠️  Some tests failed. Review errors before proceeding.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
