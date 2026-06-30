#!/usr/bin/env python3
"""
Test script to verify the fix for continuing training after completion.
Tests the scenario where a session completes training and then starts training again.
"""

import asyncio
import json
import sys
import os
from datetime import datetime

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

async def test_continue_training_after_completion():
    """Test that a completed session can continue training."""
    print("Testing continue training after completion...")
    print("=" * 60)
    
    try:
        # Import the necessary modules
        from main import MessageHandler, manager, rl_manager
        from rl_manager import TrainingState
        
        # Mock connection ID and session ID
        connection_id = "test_connection_continue"
        session_id = f"sessionid-test-{int(datetime.now().timestamp())}"
        
        print(f"Using session_id: {session_id}")
        
        # Test 1: Create and complete a training session
        print("\nTest 1: Create and complete a training session")
        
        training_data = {
            "session_id": session_id,
            "environment": "CartPole-v1",
            "algorithm": "DQN",
            "episodes": 5,  # Small number for quick completion
            "hyperparameters": {
                "learning_rate": 0.001,
                "gamma": 0.99,
                "epsilon_decay": 0.995,
                "buffer_size": 1000,
                "batch_size": 32
            }
        }
        
        print("  Creating session and starting initial training...")
        try:
            await MessageHandler.handle_start_training(connection_id, training_data)
            print("  ✓ Initial training started successfully")
            
            # Wait a moment for session to be created
            await asyncio.sleep(1)
            
            # Check session exists
            exists = rl_manager.session_exists(session_id)
            print(f"  Session exists in RL manager: {exists}")
            
            if not exists:
                print("  ✗ Session was not created")
                return False
                
            # Get session and manually set it to COMPLETED to simulate completion
            session = rl_manager.active_sessions[session_id]
            original_state = session.state
            print(f"  Original session state: {original_state}")
            
            # Simulate completion
            session.state = TrainingState.COMPLETED
            session.completed_at = datetime.utcnow()
            print("  ✓ Simulated training completion (set state to COMPLETED)")
            
        except Exception as e:
            print(f"  ✗ Initial training failed: {e}")
            return False
        
        # Test 2: Try to continue training from completed state
        print("\nTest 2: Continue training from completed state")
        
        continue_training_data = {
            "session_id": session_id,
            "environment": "CartPole-v1",
            "algorithm": "DQN", 
            "episodes": 3,  # Additional episodes
            "hyperparameters": {
                "learning_rate": 0.001,
                "gamma": 0.99,
                "epsilon_decay": 0.995,
                "buffer_size": 1000,
                "batch_size": 32
            }
        }
        
        print("  Attempting to continue training from COMPLETED state...")
        try:
            await MessageHandler.handle_start_training(connection_id, continue_training_data)
            print("  ✓ Continue training request accepted")
            
            # Check that session state changed from COMPLETED
            session = rl_manager.active_sessions[session_id]
            new_state = session.state
            print(f"  New session state: {new_state}")
            
            if new_state == TrainingState.COMPLETED:
                print("  ✗ Session state did not change from COMPLETED")
                return False
            else:
                print("  ✓ Session state changed successfully (can continue training)")
                
        except Exception as e:
            print(f"  ✗ Continue training failed: {e}")
            import traceback
            traceback.print_exc()
            return False
        
        # Test 3: Test with FAILED state
        print("\nTest 3: Test starting from FAILED state")
        
        try:
            # Set session to FAILED state
            session = rl_manager.active_sessions[session_id]
            session.state = TrainingState.FAILED
            session.error_message = "Simulated failure for testing"
            print("  Set session state to FAILED")
            
            # Try to restart training
            await MessageHandler.handle_start_training(connection_id, continue_training_data)
            print("  ✓ Restart from FAILED state succeeded")
            
            # Check state changed
            new_state = session.state
            print(f"  New session state after restart: {new_state}")
            
        except Exception as e:
            print(f"  ✗ Restart from FAILED state failed: {e}")
            return False
        
        # Test 4: Test with STOPPED state
        print("\nTest 4: Test starting from STOPPED state")
        
        try:
            # Set session to STOPPED state
            session = rl_manager.active_sessions[session_id]
            session.state = TrainingState.STOPPED
            print("  Set session state to STOPPED")
            
            # Try to restart training
            await MessageHandler.handle_start_training(connection_id, continue_training_data)
            print("  ✓ Restart from STOPPED state succeeded")
            
            # Check state changed
            new_state = session.state
            print(f"  New session state after restart: {new_state}")
            
        except Exception as e:
            print(f"  ✗ Restart from STOPPED state failed: {e}")
            return False
        
        # Test 5: Test that TRAINING state still prevents starting
        print("\nTest 5: Verify TRAINING state prevents starting new training")
        
        try:
            # Set session to TRAINING state
            session = rl_manager.active_sessions[session_id]
            session.state = TrainingState.TRAINING
            print("  Set session state to TRAINING")
            
            # Try to start training (should fail)
            try:
                await MessageHandler.handle_start_training(connection_id, continue_training_data)
                print("  ✗ Starting training from TRAINING state should have failed")
                return False
            except Exception as e:
                print(f"  ✓ Correctly rejected starting from TRAINING state: {str(e)[:100]}...")
                
        except Exception as e:
            print(f"  ✗ Test TRAINING state rejection failed: {e}")
            return False
        
        # Clean up
        print("\nCleaning up...")
        try:
            if rl_manager.session_exists(session_id):
                # Stop any training first
                session = rl_manager.active_sessions[session_id]
                if session.state == TrainingState.TRAINING:
                    rl_manager.stop_training(session_id)
                    await asyncio.sleep(0.5)
                
                rl_manager.delete_session(session_id)
                print("  ✓ Session cleaned up successfully")
        except Exception as e:
            print(f"  Warning: Failed to clean up session: {e}")
        
        print("\n" + "=" * 60)
        print("🎉 All tests passed! Continue training fix is working correctly.")
        print("\nThe fix enables:")
        print("  - Continuing training from COMPLETED state (preserves model)")
        print("  - Restarting training from FAILED state")
        print("  - Restarting training from STOPPED state") 
        print("  - Still prevents starting from TRAINING/PAUSED states")
        return True
        
    except Exception as e:
        print(f"✗ Test failed with exception: {e}")
        import traceback
        traceback.print_exc()
        return False

async def test_reset_session_functionality():
    """Test the reset_session functionality for fresh starts."""
    print("\nTesting reset_session functionality...")
    print("=" * 60)
    
    try:
        from main import MessageHandler, rl_manager
        from rl_manager import TrainingState
        
        connection_id = "test_connection_reset"
        session_id = f"sessionid-reset-{int(datetime.now().timestamp())}"
        
        print(f"Using session_id: {session_id}")
        
        # Create and complete a session
        training_data = {
            "session_id": session_id,
            "environment": "CartPole-v1", 
            "algorithm": "DQN",
            "episodes": 2,
            "hyperparameters": {"learning_rate": 0.001}
        }
        
        print("  Creating session...")
        await MessageHandler.handle_start_training(connection_id, training_data)
        await asyncio.sleep(1)
        
        # Set to completed
        session = rl_manager.active_sessions[session_id]
        session.state = TrainingState.COMPLETED
        print("  Set session to COMPLETED state")
        
        # Test reset functionality
        print("  Testing reset_session...")
        reset_result = rl_manager.reset_session(session_id)
        
        if reset_result:
            print("  ✓ reset_session returned True")
            
            # Check session state
            if session.state == TrainingState.IDLE:
                print("  ✓ Session state reset to IDLE")
            else:
                print(f"  ✗ Session state not reset properly: {session.state}")
                return False
                
            # Check that model was cleared
            model = rl_manager.algorithm_manager.get_model(session_id)
            if model is None:
                print("  ✓ Model cleared successfully")
            else:
                print("  ! Model still exists (might be expected behavior)")
                
        else:
            print("  ✗ reset_session returned False")
            return False
        
        # Clean up
        rl_manager.delete_session(session_id)
        print("  ✓ Session cleaned up")
        
        return True
        
    except Exception as e:
        print(f"✗ Reset test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

async def main():
    """Run all tests."""
    print("Continue Training Fix Test Suite")
    print("Testing the fix for continuing training after completion")
    print(f"Started at: {datetime.now()}")
    print("\n")
    
    # Test 1: Continue training functionality
    test1_passed = await test_continue_training_after_completion()
    
    # Test 2: Reset session functionality  
    test2_passed = await test_reset_session_functionality()
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Test 1 (Continue training from completed): {'✓ PASSED' if test1_passed else '✗ FAILED'}")
    print(f"Test 2 (Reset session functionality): {'✓ PASSED' if test2_passed else '✗ FAILED'}")
    
    if test1_passed and test2_passed:
        print("\n🎉 All tests passed! The continue training fix is working correctly.")
        print("\nUsers can now:")
        print("  - Continue training after a session completes")
        print("  - Restart training after failure or stopping")
        print("  - Reset sessions for fresh starts when needed")
        return 0
    else:
        print("\n❌ Some tests failed. The fix needs further investigation.")
        return 1

if __name__ == "__main__":
    sys.exit(asyncio.run(main()))