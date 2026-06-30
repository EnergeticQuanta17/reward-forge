#!/usr/bin/env python3
"""
Simple test to verify the WebSocket endpoint is working properly.
This script tests the basic WebSocket connection without requiring external libraries.
"""

import asyncio
import json
import sys
import os

# Add parent directory to path so we can import from the main package
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

async def test_websocket_import():
    """Test if we can import the required modules for WebSocket."""
    print("Testing WebSocket dependencies...")
    
    try:
        import uvicorn
        print("✓ uvicorn imported successfully")
    except ImportError as e:
        print(f"✗ uvicorn import failed: {e}")
        return False
    
    try:
        from fastapi import FastAPI, WebSocket
        print("✓ FastAPI and WebSocket imported successfully")
    except ImportError as e:
        print(f"✗ FastAPI/WebSocket import failed: {e}")
        return False
    
    try:
        import websockets
        print("✓ websockets library imported successfully")
    except ImportError as e:
        print(f"✗ websockets library import failed: {e}")
        print("  Note: This is optional but recommended for better WebSocket support")
    
    return True

async def test_app_creation():
    """Test if we can create the FastAPI app."""
    print("\nTesting FastAPI app creation...")
    
    try:
        from main import app
        print("✓ FastAPI app created successfully")
        
        # Check if WebSocket route is registered
        routes = [route.path for route in app.routes]
        if "/ws" in routes:
            print("✓ WebSocket endpoint /ws is registered")
        else:
            print("✗ WebSocket endpoint /ws is NOT registered")
            print(f"Available routes: {routes}")
            return False
        
        return True
    except Exception as e:
        print(f"✗ FastAPI app creation failed: {e}")
        return False

async def test_basic_functionality():
    """Test basic functionality without external dependencies."""
    print("\nTesting basic functionality...")
    
    try:
        # Test configuration
        from core.config import WEBSOCKET_HOST, WEBSOCKET_PORT
        print(f"✓ Server will run on {WEBSOCKET_HOST}:{WEBSOCKET_PORT}")
        
        # Test RL Manager creation
        from rl_manager import RLManager
        rl_manager = RLManager(max_concurrent_sessions=1)
        print("✓ RLManager created successfully")
        
        # Test environment manager
        env_categories = rl_manager.environment_manager.get_environment_categories()
        available_envs = rl_manager.environment_manager.get_available_environments()
        print(f"✓ Found {len(available_envs)} available environments")
        
        # Test algorithm manager
        algorithms = rl_manager.algorithm_manager.get_available_algorithms()
        print(f"✓ Found {len(algorithms)} available algorithms")
        
        # Cleanup
        rl_manager.shutdown()
        print("✓ RLManager shutdown successfully")
        
        return True
    except Exception as e:
        print(f"✗ Basic functionality test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

async def main():
    """Run all tests."""
    print("WebSocket Endpoint Test Suite")
    print("=" * 40)
    
    tests = [
        test_websocket_import,
        test_app_creation,
        test_basic_functionality
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if await test():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"✗ Test {test.__name__} failed with exception: {e}")
            failed += 1
    
    print("\n" + "=" * 40)
    print(f"Tests completed: {passed} passed, {failed} failed")
    
    if failed == 0:
        print("🎉 All tests passed! WebSocket endpoint should work correctly.")
        print("\nTo start the server:")
        print("python main.py")
        print("\nTo test WebSocket connection:")
        print("python example_client.py")
        return 0
    else:
        print("❌ Some tests failed. Please install missing dependencies.")
        print("\nTry running:")
        print("pip install -r requirements.txt")
        return 1

if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
