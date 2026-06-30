#!/usr/bin/env python3
"""
Test script to verify enhanced environment error logging.
"""

import logging
import sys
import os

# Add the parent directory to the path so we can import modules from main package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.environment_manager import EnvironmentManager

# Set up logging to see the output
logging.basicConfig(
    level=logging.ERROR,
    format='%(asctime)s | %(levelname)s | %(filename)s:%(lineno)d | %(funcName)s | %(message)s'
)

def test_invalid_environment():
    """Test that invalid environment creation logs available environments."""
    print("Testing invalid environment creation...")
    
    env_manager = EnvironmentManager()
    
    try:
        # Try to create the non-existent Breakout-v4 environment
        env_manager.create_environment("test_session", "Breakout-v4")
    except Exception as e:
        print(f"Caught expected exception: {e}")
        print("Check the logs above for available environments list.")
    
    print("Test completed.")

if __name__ == "__main__":
    test_invalid_environment()
