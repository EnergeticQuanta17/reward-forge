"""
Test for JSON serialization fix for Infinity, -Infinity, and NaN values.
"""

import json
import math
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.serialization import sanitize_float_value, sanitize_data_for_json, create_websocket_message


def test_sanitize_float_value():
    """Test sanitization of individual float values."""
    print("Testing sanitize_float_value...")

    # Test Infinity
    assert sanitize_float_value(float('inf')) is None
    print("  ✓ Infinity -> None")

    # Test -Infinity
    assert sanitize_float_value(float('-inf')) is None
    print("  ✓ -Infinity -> None")

    # Test NaN
    assert sanitize_float_value(float('nan')) is None
    print("  ✓ NaN -> None")

    # Test normal floats
    assert sanitize_float_value(3.14) == 3.14
    print("  ✓ Normal float preserved")

    # Test zero
    assert sanitize_float_value(0.0) == 0.0
    print("  ✓ Zero preserved")

    # Test negative normal float
    assert sanitize_float_value(-10.5) == -10.5
    print("  ✓ Negative float preserved")


def test_sanitize_nested_data():
    """Test sanitization of nested data structures."""
    print("\nTesting sanitize_data_for_json with nested structures...")

    # Test nested dictionary with Infinity values
    data = {
        "best_reward": float('-inf'),
        "current_reward": -10.0,
        "average_reward": 0.0,
        "nested": {
            "max_value": float('inf'),
            "min_value": -5.0,
            "nan_value": float('nan')
        },
        "list_values": [1.0, float('inf'), 3.0, float('-inf'), 5.0]
    }

    sanitized = sanitize_data_for_json(data)

    assert sanitized["best_reward"] is None
    print("  ✓ best_reward: -Infinity -> None")

    assert sanitized["current_reward"] == -10.0
    print("  ✓ current_reward: preserved")

    assert sanitized["average_reward"] == 0.0
    print("  ✓ average_reward: preserved")

    assert sanitized["nested"]["max_value"] is None
    print("  ✓ nested.max_value: Infinity -> None")

    assert sanitized["nested"]["min_value"] == -5.0
    print("  ✓ nested.min_value: preserved")

    assert sanitized["nested"]["nan_value"] is None
    print("  ✓ nested.nan_value: NaN -> None")

    assert sanitized["list_values"][0] == 1.0
    assert sanitized["list_values"][1] is None
    assert sanitized["list_values"][2] == 3.0
    assert sanitized["list_values"][3] is None
    assert sanitized["list_values"][4] == 5.0
    print("  ✓ list_values: Infinity values -> None")


def test_websocket_message_creation():
    """Test that WebSocket messages with Infinity values are created successfully."""
    print("\nTesting create_websocket_message...")

    # Simulate the exact data structure from the error message
    data = {
        "episode": 0,
        "total_episodes": 0,
        "current_reward": -10.0,
        "average_reward": 0.0,
        "best_reward": float('-inf'),  # This was causing the error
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
        "learning_rate": 0.001,
        "gradient_norm": 0.0,
        "policy_entropy": 0.0,
        "episodes_per_second_current": 0.0,
        "episodes_per_second_average": 0.0,
        "last_episode_duration_seconds": 0.0,
        "session_id": "sessionid-1760520826592-jrlyl3bf9"
    }

    # Create message
    message_str = create_websocket_message("training_update", data)

    # Verify it's valid JSON
    try:
        parsed = json.loads(message_str)
        print("  ✓ Message is valid JSON")
    except json.JSONDecodeError as e:
        print(f"  ✗ JSON parsing failed: {e}")
        raise

    # Verify best_reward is None instead of -Infinity
    assert parsed["data"]["best_reward"] is None
    print("  ✓ best_reward is None in JSON (was -Infinity)")

    # Verify other values are preserved
    assert parsed["data"]["current_reward"] == -10.0
    print("  ✓ Other values preserved correctly")

    # Verify no "Infinity" string appears in the JSON
    assert "Infinity" not in message_str
    assert "-Infinity" not in message_str
    print("  ✓ No 'Infinity' strings in JSON output")


def test_edge_cases():
    """Test edge cases and special scenarios."""
    print("\nTesting edge cases...")

    # Test with all special values
    data = {
        "inf": float('inf'),
        "-inf": float('-inf'),
        "nan": float('nan'),
        "very_large": 1e308,  # Large but not infinity
        "very_small": 1e-308,  # Small but not zero
        "zero": 0.0,
        "negative_zero": -0.0
    }

    sanitized = sanitize_data_for_json(data)

    assert sanitized["inf"] is None
    assert sanitized["-inf"] is None
    assert sanitized["nan"] is None
    assert sanitized["very_large"] == 1e308
    assert sanitized["very_small"] == 1e-308
    assert sanitized["zero"] == 0.0
    print("  ✓ All edge cases handled correctly")


if __name__ == "__main__":
    print("=" * 60)
    print("Testing JSON Serialization Fix for Infinity/NaN Values")
    print("=" * 60)

    try:
        test_sanitize_float_value()
        test_sanitize_nested_data()
        test_websocket_message_creation()
        test_edge_cases()

        print("\n" + "=" * 60)
        print("✓ All tests passed!")
        print("=" * 60)

    except AssertionError as e:
        print("\n" + "=" * 60)
        print(f"✗ Test failed: {e}")
        print("=" * 60)
        sys.exit(1)
    except Exception as e:
        print("\n" + "=" * 60)
        print(f"✗ Unexpected error: {e}")
        print("=" * 60)
        import traceback
        traceback.print_exc()
        sys.exit(1)
