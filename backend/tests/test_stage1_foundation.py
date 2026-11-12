"""
Stage 1 Foundation Testing Script
==================================

Tests the unified environment wrapper and multi-agent data structures
to verify Stage 1 implementation is solid before proceeding to Stage 2.

Run this script to verify:
1. UnifiedEnvironmentWrapper works correctly
2. SingleAgentWrapper properly wraps Gymnasium environments
3. Multi-agent data structures are functional
4. Backward compatibility is maintained
5. No breaking changes to existing code

Usage:
    python test_stage1_foundation.py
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
        print("🎉 All tests passed! Stage 1 foundation is solid.")
    else:
        print(f"⚠️  {total - passed} test(s) failed. Review errors above.")

    return passed == total


# ============================================================================
# Test 1: Import Tests
# ============================================================================

def test_imports():
    """Test that all new modules can be imported."""
    print("\n" + "=" * 70)
    print("TEST 1: Import Tests")
    print("=" * 70)

    # Test unified_environment_wrapper imports
    try:
        from unified_environment_wrapper import (
            UnifiedEnvironmentWrapper,
            SingleAgentWrapper,
            TeamStructure,
            MultiAgentEnvironmentInfo,
            register_multi_agent_env,
            is_multi_agent_env,
            get_multi_agent_env_info
        )
        test_result("Import unified_environment_wrapper", True)
    except Exception as e:
        test_result("Import unified_environment_wrapper", False, str(e))
        return False

    # Test multi_agent_data_structures imports
    try:
        from multi_agent_data_structures import (
            AgentStatus,
            ScenarioType,
            AgentMetrics,
            TeamMetrics,
            MultiAgentEpisodeData,
            MultiAgentStepData,
            MultiAgentTrajectory,
            CoordinationMetrics,
            MultiAgentSessionTrainingData,
            MultiAgentExplanation,
            compute_interaction_heatmap,
            compute_cooperation_score
        )
        test_result("Import multi_agent_data_structures", True)
    except Exception as e:
        test_result("Import multi_agent_data_structures", False, str(e))
        return False

    # Test environment_manager imports
    try:
        from training.environment_manager import EnvironmentManager
        test_result("Import EnvironmentManager", True)
    except Exception as e:
        test_result("Import EnvironmentManager", False, str(e))
        return False

    # Test rl_manager imports
    try:
        from rl_manager import TrainingSession, TrainingState
        test_result("Import TrainingSession", True)
    except Exception as e:
        test_result("Import TrainingSession", False, str(e))
        return False

    return True


# ============================================================================
# Test 2: SingleAgentWrapper Tests
# ============================================================================

def test_single_agent_wrapper():
    """Test SingleAgentWrapper with Gymnasium environment."""
    print("\n" + "=" * 70)
    print("TEST 2: SingleAgentWrapper Tests")
    print("=" * 70)

    try:
        import gymnasium as gym
        from unified_environment_wrapper import SingleAgentWrapper

        # Create CartPole environment
        gym_env = gym.make('CartPole-v1')
        wrapper = SingleAgentWrapper(gym_env)

        # Test properties
        if wrapper.num_agents == 1:
            test_result("SingleAgentWrapper.num_agents", True, "num_agents = 1")
        else:
            test_result("SingleAgentWrapper.num_agents", False,
                       f"Expected 1, got {wrapper.num_agents}")

        if wrapper.agent_ids == ["agent_0"]:
            test_result("SingleAgentWrapper.agent_ids", True, "agent_ids = ['agent_0']")
        else:
            test_result("SingleAgentWrapper.agent_ids", False,
                       f"Expected ['agent_0'], got {wrapper.agent_ids}")

        if not wrapper.is_multi_agent:
            test_result("SingleAgentWrapper.is_multi_agent", True, "is_multi_agent = False")
        else:
            test_result("SingleAgentWrapper.is_multi_agent", False, "Should be False")

        if wrapper.scenario_type == "single-agent":
            test_result("SingleAgentWrapper.scenario_type", True, "scenario_type = 'single-agent'")
        else:
            test_result("SingleAgentWrapper.scenario_type", False,
                       f"Expected 'single-agent', got {wrapper.scenario_type}")

        # Test observation/action spaces
        if "agent_0" in wrapper.observation_spaces:
            test_result("SingleAgentWrapper.observation_spaces", True,
                       "Contains 'agent_0' key")
        else:
            test_result("SingleAgentWrapper.observation_spaces", False,
                       "Missing 'agent_0' key")

        if "agent_0" in wrapper.action_spaces:
            test_result("SingleAgentWrapper.action_spaces", True,
                       "Contains 'agent_0' key")
        else:
            test_result("SingleAgentWrapper.action_spaces", False,
                       "Missing 'agent_0' key")

        # Test reset
        obs_dict, info_dict = wrapper.reset()
        if isinstance(obs_dict, dict) and "agent_0" in obs_dict:
            test_result("SingleAgentWrapper.reset() returns dict", True,
                       f"Observation keys: {list(obs_dict.keys())}")
        else:
            test_result("SingleAgentWrapper.reset() returns dict", False,
                       f"Expected dict with 'agent_0', got {type(obs_dict)}")

        # Test step
        actions = {"agent_0": wrapper.action_spaces["agent_0"].sample()}
        obs_dict, reward_dict, done_dict, truncated_dict, info_dict = wrapper.step(actions)

        if isinstance(obs_dict, dict) and "agent_0" in obs_dict:
            test_result("SingleAgentWrapper.step() observations", True)
        else:
            test_result("SingleAgentWrapper.step() observations", False)

        if isinstance(reward_dict, dict) and "agent_0" in reward_dict:
            test_result("SingleAgentWrapper.step() rewards", True,
                       f"Reward: {reward_dict['agent_0']}")
        else:
            test_result("SingleAgentWrapper.step() rewards", False)

        if isinstance(done_dict, dict) and "agent_0" in done_dict:
            test_result("SingleAgentWrapper.step() dones", True)
        else:
            test_result("SingleAgentWrapper.step() dones", False)

        # Test render
        frame = wrapper.render()
        if frame is not None:
            test_result("SingleAgentWrapper.render()", True,
                       f"Frame shape: {frame.shape}")
        else:
            test_result("SingleAgentWrapper.render()", True,
                       "Render returned None (acceptable)")

        # Test get_agent_view
        agent_view = wrapper.get_agent_view("agent_0")
        if agent_view is not None:
            test_result("SingleAgentWrapper.get_agent_view()", True,
                       f"View shape: {agent_view.shape}")
        else:
            test_result("SingleAgentWrapper.get_agent_view()", True,
                       "Returned None (acceptable)")

        # Close environment
        wrapper.close()
        test_result("SingleAgentWrapper.close()", True)

        return True

    except Exception as e:
        test_result("SingleAgentWrapper tests", False, str(e))
        traceback.print_exc()
        return False


# ============================================================================
# Test 3: EnvironmentManager Integration
# ============================================================================

def test_environment_manager_integration():
    """Test EnvironmentManager.create_unified_environment()."""
    print("\n" + "=" * 70)
    print("TEST 3: EnvironmentManager Integration")
    print("=" * 70)

    try:
        from training.environment_manager import EnvironmentManager

        env_manager = EnvironmentManager()

        # Test create_unified_environment
        unified_env = env_manager.create_unified_environment('CartPole-v1')

        if unified_env is not None:
            test_result("EnvironmentManager.create_unified_environment()", True,
                       f"Created unified env for CartPole-v1")
        else:
            test_result("EnvironmentManager.create_unified_environment()", False,
                       "Returned None")
            return False

        # Verify it's a UnifiedEnvironmentWrapper
        from unified_environment_wrapper import UnifiedEnvironmentWrapper
        if isinstance(unified_env, UnifiedEnvironmentWrapper):
            test_result("Returns UnifiedEnvironmentWrapper instance", True)
        else:
            test_result("Returns UnifiedEnvironmentWrapper instance", False,
                       f"Got {type(unified_env)}")

        # Test auto mode detection
        unified_env_auto = env_manager.create_unified_environment('CartPole-v1', mode='auto')
        if unified_env_auto.is_multi_agent == False:
            test_result("Auto mode detection (single-agent)", True)
        else:
            test_result("Auto mode detection (single-agent)", False)

        # Test is_multi_agent_environment
        is_ma = env_manager.is_multi_agent_environment('CartPole-v1')
        if is_ma == False:
            test_result("is_multi_agent_environment()", True, "CartPole-v1 is single-agent")
        else:
            test_result("is_multi_agent_environment()", False)

        unified_env.close()
        return True

    except Exception as e:
        test_result("EnvironmentManager integration", False, str(e))
        traceback.print_exc()
        return False


# ============================================================================
# Test 4: Multi-Agent Data Structures
# ============================================================================

def test_data_structures():
    """Test multi-agent data structures."""
    print("\n" + "=" * 70)
    print("TEST 4: Multi-Agent Data Structures")
    print("=" * 70)

    try:
        from multi_agent_data_structures import (
            AgentStatus, ScenarioType, AgentMetrics, TeamMetrics,
            MultiAgentEpisodeData, MultiAgentStepData,
            compute_cooperation_score, compute_interaction_heatmap
        )
        import numpy as np

        # Test AgentMetrics
        agent_metrics = AgentMetrics(
            agent_id="agent_0",
            episode_reward=100.0,
            actions_taken=200,
            status=AgentStatus.ACTIVE
        )
        test_result("Create AgentMetrics", True,
                   f"agent_id={agent_metrics.agent_id}, reward={agent_metrics.episode_reward}")

        # Test TeamMetrics
        team_metrics = TeamMetrics(
            team_id="blue",
            agent_ids=["agent_0", "agent_1"],
            team_reward=200.0
        )
        test_result("Create TeamMetrics", True,
                   f"team_id={team_metrics.team_id}, agents={len(team_metrics.agent_ids)}")

        # Test MultiAgentEpisodeData
        episode_data = MultiAgentEpisodeData(
            episode=1,
            timestamp=0.0,
            agent_metrics={"agent_0": agent_metrics},
            global_reward=100.0,
            episode_length=200
        )
        test_result("Create MultiAgentEpisodeData", True,
                   f"episode={episode_data.episode}, global_reward={episode_data.global_reward}")

        # Test MultiAgentStepData
        step_data = MultiAgentStepData(
            step=0,
            observations={"agent_0": [0.1, 0.2]},
            actions={"agent_0": 1},
            rewards={"agent_0": 1.0},
            dones={"agent_0": False},
            truncated={"agent_0": False},
            infos={"agent_0": {}}
        )
        test_result("Create MultiAgentStepData", True,
                   f"step={step_data.step}, agents={list(step_data.observations.keys())}")

        # Test compute_cooperation_score
        agent_rewards = {
            "agent_0": [1.0, 2.0, 3.0, 4.0],
            "agent_1": [1.5, 2.5, 3.5, 4.5]
        }
        global_rewards = [2.5, 4.5, 6.5, 8.5]
        coop_score = compute_cooperation_score(agent_rewards, global_rewards)

        if 0 <= coop_score <= 1:
            test_result("compute_cooperation_score()", True,
                       f"Score: {coop_score:.3f} (0-1 range)")
        else:
            test_result("compute_cooperation_score()", False,
                       f"Score {coop_score} out of range [0, 1]")

        # Test compute_interaction_heatmap
        trajectories = {
            "agent_0": [{"position": [0, 0]}, {"position": [1, 0]}, {"position": [2, 0]}],
            "agent_1": [{"position": [0, 1]}, {"position": [1, 1]}, {"position": [2, 1]}]
        }
        heatmap = compute_interaction_heatmap(trajectories, distance_threshold=2.0)

        if isinstance(heatmap, np.ndarray) and heatmap.shape == (2, 2):
            test_result("compute_interaction_heatmap()", True,
                       f"Heatmap shape: {heatmap.shape}")
        else:
            test_result("compute_interaction_heatmap()", False,
                       f"Expected (2, 2), got {heatmap.shape if isinstance(heatmap, np.ndarray) else type(heatmap)}")

        return True

    except Exception as e:
        test_result("Multi-agent data structures", False, str(e))
        traceback.print_exc()
        return False


# ============================================================================
# Test 5: TrainingSession Extension
# ============================================================================

def test_training_session_extension():
    """Test TrainingSession multi-agent fields."""
    print("\n" + "=" * 70)
    print("TEST 5: TrainingSession Extension")
    print("=" * 70)

    try:
        from rl_manager import TrainingSession, TrainingState
        from datetime import datetime

        # Create session with default values (single-agent)
        session = TrainingSession(
            session_id="test-session",
            environment_id="CartPole-v1",
            algorithm_name="DQN",
            hyperparameters={},
            total_timesteps=10000,
            state=TrainingState.IDLE,
            created_at=datetime.utcnow()
        )

        # Test default values for backward compatibility
        if session.mode == 'single-agent':
            test_result("TrainingSession.mode default", True, "mode = 'single-agent'")
        else:
            test_result("TrainingSession.mode default", False,
                       f"Expected 'single-agent', got {session.mode}")

        if session.num_agents == 1:
            test_result("TrainingSession.num_agents default", True, "num_agents = 1")
        else:
            test_result("TrainingSession.num_agents default", False,
                       f"Expected 1, got {session.num_agents}")

        if session.agent_type == 'homogeneous':
            test_result("TrainingSession.agent_type default", True, "agent_type = 'homogeneous'")
        else:
            test_result("TrainingSession.agent_type default", False,
                       f"Expected 'homogeneous', got {session.agent_type}")

        if session.team_structure is None:
            test_result("TrainingSession.team_structure default", True, "team_structure = None")
        else:
            test_result("TrainingSession.team_structure default", False)

        if session.communication_enabled == False:
            test_result("TrainingSession.communication_enabled default", True,
                       "communication_enabled = False")
        else:
            test_result("TrainingSession.communication_enabled default", False)

        # Test creating multi-agent session
        ma_session = TrainingSession(
            session_id="test-ma-session",
            environment_id="simple_spread_v3",
            algorithm_name="MAPPO",
            hyperparameters={},
            total_timesteps=50000,
            state=TrainingState.IDLE,
            created_at=datetime.utcnow(),
            mode='multi-agent',
            num_agents=3,
            agent_type='homogeneous',
            communication_enabled=False
        )

        if ma_session.mode == 'multi-agent' and ma_session.num_agents == 3:
            test_result("TrainingSession multi-agent creation", True,
                       f"mode={ma_session.mode}, num_agents={ma_session.num_agents}")
        else:
            test_result("TrainingSession multi-agent creation", False)

        return True

    except Exception as e:
        test_result("TrainingSession extension", False, str(e))
        traceback.print_exc()
        return False


# ============================================================================
# Test 6: Backward Compatibility
# ============================================================================

def test_backward_compatibility():
    """Test that existing code patterns still work."""
    print("\n" + "=" * 70)
    print("TEST 6: Backward Compatibility")
    print("=" * 70)

    try:
        from training.environment_manager import EnvironmentManager, EnvironmentWrapper
        import gymnasium as gym

        env_manager = EnvironmentManager()

        # Test old-style environment creation still works
        try:
            old_env = env_manager.create_environment("test-session", "CartPole-v1")
            if isinstance(old_env, EnvironmentWrapper):
                test_result("Old EnvironmentWrapper still works", True,
                           "create_environment() unchanged")
                env_manager.close_environment("test-session")
            else:
                test_result("Old EnvironmentWrapper still works", False)
        except Exception as e:
            test_result("Old EnvironmentWrapper still works", False, str(e))

        # Test that Gymnasium environments still work directly
        try:
            gym_env = gym.make('CartPole-v1')
            obs, info = gym_env.reset()
            action = gym_env.action_space.sample()
            obs, reward, terminated, truncated, info = gym_env.step(action)
            gym_env.close()
            test_result("Direct Gymnasium usage still works", True,
                       "gym.make() unchanged")
        except Exception as e:
            test_result("Direct Gymnasium usage still works", False, str(e))

        return True

    except Exception as e:
        test_result("Backward compatibility", False, str(e))
        traceback.print_exc()
        return False


# ============================================================================
# Test 7: Multiple Environments
# ============================================================================

def test_multiple_environments():
    """Test unified wrapper with multiple environment types."""
    print("\n" + "=" * 70)
    print("TEST 7: Multiple Environment Types")
    print("=" * 70)

    environments_to_test = [
        'CartPole-v1',
        'MountainCar-v0',
        'Pendulum-v1',
        'Acrobot-v1'
    ]

    from training.environment_manager import EnvironmentManager

    env_manager = EnvironmentManager()
    success_count = 0

    for env_id in environments_to_test:
        try:
            unified_env = env_manager.create_unified_environment(env_id)

            # Quick sanity check
            if (unified_env.num_agents == 1 and
                not unified_env.is_multi_agent and
                "agent_0" in unified_env.agent_ids):
                test_result(f"Unified wrapper: {env_id}", True)
                success_count += 1
            else:
                test_result(f"Unified wrapper: {env_id}", False,
                           "Properties don't match expected values")

            unified_env.close()

        except Exception as e:
            test_result(f"Unified wrapper: {env_id}", False, str(e))

    if success_count == len(environments_to_test):
        test_result("Multiple environment types", True,
                   f"{success_count}/{len(environments_to_test)} environments work")
    else:
        test_result("Multiple environment types", False,
                   f"Only {success_count}/{len(environments_to_test)} passed")

    return success_count > 0


# ============================================================================
# Main Test Runner
# ============================================================================

def main():
    """Run all tests."""
    print("\n" + "=" * 70)
    print("STAGE 1 FOUNDATION TESTING")
    print("=" * 70)
    print("\nThis script tests the foundation layer for multi-agent RL support.")
    print("It verifies that Stage 1 implementation is solid and backward compatible.\n")

    all_passed = True

    # Run all test suites
    all_passed &= test_imports()
    all_passed &= test_single_agent_wrapper()
    all_passed &= test_environment_manager_integration()
    all_passed &= test_data_structures()
    all_passed &= test_training_session_extension()
    all_passed &= test_backward_compatibility()
    all_passed &= test_multiple_environments()

    # Print final summary
    success = print_test_summary()

    if success:
        print("\n✨ Stage 1 foundation is ready for Stage 2!")
        print("   You can now proceed with PettingZoo + MAPPO implementation.")
        return 0
    else:
        print("\n⚠️  Some tests failed. Review errors before proceeding.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
