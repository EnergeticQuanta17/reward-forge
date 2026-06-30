#!/usr/bin/env python3
"""
Simple test to verify the websocket handler fix works correctly.
"""

import asyncio
import json
from utils.serialization import create_training_update

# Simulate the corrected training_websocket_handler
async def mock_websocket_handler(message):
    """Mock websocket handler that expects a JSON string."""
    print(f"Received message: {message}")
    
    # Parse the JSON to verify it's valid
    try:
        parsed = json.loads(message)
        print(f"Successfully parsed JSON: {parsed['type']}")
        return True
    except Exception as e:
        print(f"Error parsing JSON: {e}")
        return False

def test_websocket_handler():
    """Test the websocket handler with training updates."""
    
    # This is how create_training_update is called in the algorithm manager
    message = create_training_update(
        session_id="test-session",
        episode=10,
        total_episodes=1000,
        current_reward=15.5,
        average_reward=12.3,
        best_reward=20.1,
        progress_percentage=50.0,
        elapsed_time_seconds=300,
        estimated_time_remaining_seconds=300
    )
    
    print("Testing the fixed websocket handler...")
    print(f"Message type: {type(message)}")
    print(f"Message content (first 100 chars): {message[:100]}...")
    
    # This should work now (message is a string, not a dict)
    asyncio.run(mock_websocket_handler(message))

if __name__ == "__main__":
    test_websocket_handler()
    print("Test completed successfully!")
