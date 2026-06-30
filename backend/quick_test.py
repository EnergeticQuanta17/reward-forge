"""
Quick Stage 1 Verification
===========================

Ultra-fast test to verify Stage 1 basics are working.
Run this for a quick sanity check before running the full test suite.

Usage:
    python quick_test.py
"""

print("🔍 Quick Stage 1 Verification\n")

# Test 1: Imports
print("1. Testing imports...")
try:
    from unified_environment_wrapper import UnifiedEnvironmentWrapper, SingleAgentWrapper
    from multi_agent_data_structures import AgentMetrics, AgentStatus
    from environment_manager import EnvironmentManager
    from rl_manager import TrainingSession, TrainingState
    print("   ✅ All imports successful\n")
except ImportError as e:
    print(f"   ❌ Import failed: {e}\n")
    exit(1)

# Test 2: Create unified environment
print("2. Creating unified environment for CartPole-v1...")
try:
    env_manager = EnvironmentManager()
    unified_env = env_manager.create_unified_environment('CartPole-v1')
    print(f"   ✅ Created successfully")
    print(f"   - Num agents: {unified_env.num_agents}")
    print(f"   - Agent IDs: {unified_env.agent_ids}")
    print(f"   - Is multi-agent: {unified_env.is_multi_agent}\n")
    unified_env.close()
except Exception as e:
    print(f"   ❌ Failed: {e}\n")
    exit(1)

# Test 3: Test reset and step
print("3. Testing reset() and step()...")
try:
    unified_env = env_manager.create_unified_environment('CartPole-v1')
    obs, info = unified_env.reset()

    if 'agent_0' not in obs:
        print(f"   ❌ Reset observation missing 'agent_0' key")
        print(f"      Got keys: {list(obs.keys())}\n")
        exit(1)

    actions = {'agent_0': 1}
    obs, rewards, dones, truncated, infos = unified_env.step(actions)

    if 'agent_0' not in rewards:
        print(f"   ❌ Step rewards missing 'agent_0' key")
        print(f"      Got keys: {list(rewards.keys())}\n")
        exit(1)

    print(f"   ✅ Reset and step work correctly")
    print(f"   - Reset returned observation for: {list(obs.keys())}")
    print(f"   - Step returned reward: {rewards['agent_0']}\n")
    unified_env.close()
except Exception as e:
    print(f"   ❌ Failed: {e}\n")
    exit(1)

# Test 4: Data structures
print("4. Testing multi-agent data structures...")
try:
    metrics = AgentMetrics(
        agent_id="agent_0",
        episode_reward=100.0,
        actions_taken=200,
        status=AgentStatus.ACTIVE
    )
    print(f"   ✅ AgentMetrics created")
    print(f"   - Agent: {metrics.agent_id}, Reward: {metrics.episode_reward}\n")
except Exception as e:
    print(f"   ❌ Failed: {e}\n")
    exit(1)

# Test 5: TrainingSession defaults
print("5. Testing TrainingSession defaults...")
try:
    from datetime import datetime
    session = TrainingSession(
        session_id="test",
        environment_id="CartPole-v1",
        algorithm_name="DQN",
        hyperparameters={},
        total_timesteps=10000,
        state=TrainingState.IDLE,
        created_at=datetime.utcnow()
    )

    checks = [
        (session.mode == 'single-agent', f"mode = '{session.mode}'"),
        (session.num_agents == 1, f"num_agents = {session.num_agents}"),
        (session.agent_type == 'homogeneous', f"agent_type = '{session.agent_type}'"),
        (session.communication_enabled == False, f"communication_enabled = {session.communication_enabled}")
    ]

    all_good = True
    for check, value in checks:
        if not check:
            print(f"   ❌ Incorrect default: {value}")
            all_good = False

    if all_good:
        print(f"   ✅ All defaults correct")
        print(f"   - mode: {session.mode}")
        print(f"   - num_agents: {session.num_agents}\n")
    else:
        exit(1)
except Exception as e:
    print(f"   ❌ Failed: {e}\n")
    exit(1)

# Test 6: Backward compatibility
print("6. Testing backward compatibility...")
try:
    old_env = env_manager.create_environment("test-session", "CartPole-v1")
    print(f"   ✅ Old create_environment() still works")
    print(f"   - Type: {type(old_env).__name__}\n")
    env_manager.close_environment("test-session")
except Exception as e:
    print(f"   ❌ Failed: {e}\n")
    exit(1)

# All tests passed
print("=" * 60)
print("✨ All quick tests passed!")
print("=" * 60)
print("\nStage 1 foundation looks good. Run full test suite:")
print("    python test_stage1_foundation.py")
