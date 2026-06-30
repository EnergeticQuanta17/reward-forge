"""
Test the exact error scenario from the frontend error message.

This reproduces the exact JSON that was causing the parse error:
WebSocketContext.tsx:168 [WebSocket sessionid-1760518176852-7ec23abrt] Failed to parse message:
SyntaxError: No number after minus sign in JSON at position 179

Raw data: {"type": "training_update", ..., "best_reward": -Infinity, ...}
"""

import json
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.serialization import create_websocket_message


def test_exact_error_scenario():
    """Test the exact data that was causing the frontend error."""
    print("Testing exact error scenario from frontend...")

    # This is the exact data structure from the error message
    exact_error_data = {
        "episode": 0,
        "total_episodes": 0,
        "current_reward": -10.0,
        "average_reward": 0.0,
        "best_reward": float('-inf'),  # THIS WAS THE PROBLEM
        "cumulative_reward": 0.0,
        "moving_average_reward": 0.0,
        "progress_percentage": 0.0,
        "elapsed_time_seconds": 0,
        "estimated_time_remaining_seconds": 0,
        "episode_length": 0,
        "exploration_steps": 0,
        "exploitation_steps": 0,
        "loss": 0.0,
        "epsilon": 0.0,
        "learning_rate": 0.0010000000000000002,
        "gradient_norm": 0.0,
        "policy_entropy": 0.0,
        "episodes_per_second_current": 0.0,
        "episodes_per_second_average": 0.0,
        "last_episode_duration_seconds": 0.0,
        "session_id": "sessionid-1760520826592-jrlyl3bf9"
    }

    print("\n  Creating WebSocket message with data containing best_reward: -Infinity...")

    # Create the message using our fixed function
    message_json = create_websocket_message("training_update", exact_error_data)

    print(f"\n  Generated JSON (first 200 chars):\n  {message_json[:200]}...")

    # This is what the frontend does - try to parse it
    print("\n  Simulating frontend JSON.parse()...")
    try:
        parsed_message = json.loads(message_json)
        print("  ✓ JSON.parse() succeeded!")
    except json.JSONDecodeError as e:
        print(f"  ✗ JSON.parse() FAILED: {e}")
        print(f"     This means the fix didn't work!")
        raise

    # Verify the data was sanitized correctly
    assert parsed_message["type"] == "training_update"
    print("  ✓ Message type correct")

    assert parsed_message["data"]["best_reward"] is None
    print("  ✓ best_reward is None (was -Infinity)")

    assert parsed_message["data"]["current_reward"] == -10.0
    print("  ✓ current_reward preserved correctly")

    # Verify no Infinity strings in the raw JSON
    assert "-Infinity" not in message_json
    assert "Infinity" not in message_json
    assert "NaN" not in message_json
    print("  ✓ No invalid JSON values in output")

    print("\n" + "=" * 70)
    print("SUCCESS! The exact error scenario is now fixed.")
    print("=" * 70)
    print("\nBefore fix:")
    print('  {"best_reward": -Infinity}  <- Invalid JSON, causes parse error')
    print("\nAfter fix:")
    print('  {"best_reward": null}       <- Valid JSON, parses successfully')
    print("=" * 70)


if __name__ == "__main__":
    test_exact_error_scenario()
