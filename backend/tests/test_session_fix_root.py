#!/usr/bin/env python3
"""
Test script to verify the session handling fix.
Tests the scenario where initialize_session is called followed by start_training.
"""

import asyncio
import json
import sys
import os
from datetime import datetime

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

async def test_session_fix():
    """Test the session initialization and start training fix."""
    print("Testing session handling fix...")
    print("=" * 50)
    
    try:
        # Import the necessary modules
        from main import MessageHandler, manager, rl_manager
        from utils.redis_utils import redis_manager
        
        # Mock connection ID
        connection_id = "test_connection_123"
        
        # Test 1: Initialize session (simulating frontend behavior)
        print("Test 1: Initialize session")
        session_id = "sessionid-1758131041679-gljiz15oh"
        
        init_data = {
            "session_id": session_id
        }
        
        print(f"  Calling handle_initialize_session with session_id: {session_id}")
        await MessageHandler.handle_initialize_session(connection_id, init_data)
        
        # Check if session exists in Redis
        exists_in_redis = redis_manager.session_id_exists(session_id)
        print(f"  Session exists in Redis: {exists_in_redis}")
        
        # Check if session exists in RL manager
        exists_in_rl_manager = rl_manager.session_exists(session_id)
        print(f"  Session exists in RL manager: {exists_in_rl_manager}")
        
        # Test 2: Start training with existing session_id
        print("\nTest 2: Start training with existing session_id")
        
        training_data = {
            "session_id": session_id,
            "environment": "CartPole-v1",
            "algorithm": "DQN",
            "episodes": 100,
            "hyperparameters": {
                "learning_rate": 0.001,
                "gamma": 0.99,
                "epsilon_decay": 0.995
            }
        }
        
        print(f"  Calling handle_start_training with session_id: {session_id}")
        print(f"  Data: {training_data}")
        
        # This should now work with our fix
        try:
            await MessageHandler.handle_start_training(connection_id, training_data)
            print("  ✓ handle_start_training completed without error")
            
            # Check if session now exists in RL manager
            exists_in_rl_manager_after = rl_manager.session_exists(session_id)
            print(f"  Session exists in RL manager after start_training: {exists_in_rl_manager_after}")
            
            if exists_in_rl_manager_after:
                session_status = rl_manager.get_session_status(session_id)
                print(f"  Session status: {session_status.get('state', 'unknown')}")
                print("  ✓ Session successfully created in RL manager")
            else:
                print("  ✗ Session still not in RL manager")
                return False
                
        except Exception as e:
            print(f"  ✗ handle_start_training failed: {e}")
            return False
        
        # Test 3: Verify session details
        print("\nTest 3: Verify session details")
        try:
            session_details = rl_manager.get_session_status(session_id)
            print(f"  Environment: {session_details.get('environment_id')}")
            print(f"  Algorithm: {session_details.get('algorithm_name')}")
            print(f"  State: {session_details.get('state')}")
            print("  ✓ Session details retrieved successfully")
        except Exception as e:
            print(f"  ✗ Failed to get session details: {e}")
            return False
        
        # Clean up
        print("\nCleaning up...")
        try:
            if rl_manager.session_exists(session_id):
                rl_manager.delete_session(session_id)
                print("  ✓ Session cleaned up from RL manager")
        except Exception as e:
            print(f"  Warning: Failed to clean up session: {e}")
        
        print("\n" + "=" * 50)
        print("🎉 All tests passed! Session handling fix is working correctly.")
        return True
        
    except Exception as e:
        print(f"✗ Test failed with exception: {e}")
        import traceback
        traceback.print_exc()
        return False

async def test_scenario_without_session_id():
    """Test the scenario without providing session_id (should still work)."""
    print("\nTesting scenario without session_id...")
    print("=" * 50)
    
    try:
        from main import MessageHandler, rl_manager
        
        connection_id = "test_connection_456"
        
        training_data = {
            "environment": "CartPole-v1",
            "algorithm": "DQN",
            "episodes": 50,
            "hyperparameters": {
                "learning_rate": 0.001,
                "gamma": 0.99,
                "epsilon_decay": 0.995
            }
        }
        
        print("  Calling handle_start_training without session_id")
        print(f"  Data: {training_data}")
        
        try:
            await MessageHandler.handle_start_training(connection_id, training_data)
            print("  ✓ handle_start_training completed without error")
            
            # Find the created session
            sessions = rl_manager.list_sessions()
            if sessions:
                latest_session = sessions[-1]  # Get the most recent session
                session_id = latest_session['session_id']
                print(f"  ✓ New session created: {session_id}")
                
                # Clean up
                rl_manager.delete_session(session_id)
                print("  ✓ Session cleaned up")
            else:
                print("  ✗ No session found after start_training")
                return False
                
        except Exception as e:
            print(f"  ✗ handle_start_training failed: {e}")
            return False
        
        print("🎉 Test without session_id passed!")
        return True
        
    except Exception as e:
        print(f"✗ Test failed with exception: {e}")
        import traceback
        traceback.print_exc()
        return False

async def main():
    """Run all tests."""
    print("Session Handling Fix Test Suite")
    print("Testing the fix for session not found error")
    print(f"Started at: {datetime.now()}")
    print("\n")
    
    # Test 1: The main scenario that was failing
    test1_passed = await test_session_fix()
    
    # Test 2: Ensure we didn't break the existing scenario
    test2_passed = await test_scenario_without_session_id()
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Test 1 (initialize_session + start_training): {'✓ PASSED' if test1_passed else '✗ FAILED'}")
    print(f"Test 2 (start_training without session_id): {'✓ PASSED' if test2_passed else '✗ FAILED'}")
    
    if test1_passed and test2_passed:
        print("\n🎉 All tests passed! The session handling fix is working correctly.")
        print("\nThe fix addresses the original error:")
        print("  - initialize_session stores session_id in Redis")
        print("  - start_training now checks if session exists in RL manager")
        print("  - If not, it creates the session from the provided data")
        print("  - This handles both scenarios seamlessly")
        return 0
    else:
        print("\n❌ Some tests failed. The fix needs further investigation.")
        return 1

if __name__ == "__main__":
    sys.exit(asyncio.run(main()))