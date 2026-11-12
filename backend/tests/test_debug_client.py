#!/usr/bin/env python3
"""
Simple WebSocket client to test the debug server.
"""

import asyncio
import json
import sys
import pytest

pytestmark = pytest.mark.skip(reason="Manual debug client requires external running server")

async def test_websocket():
    """Test WebSocket connection without external dependencies."""
    try:
        import websockets
    except ImportError:
        print("websockets library not available. Please install: pip install websockets")
        return False
    
    try:
        # Connect to WebSocket
        print("Connecting to ws://localhost:8000/ws...")
        async with websockets.connect("ws://localhost:8000/ws") as websocket:
            print("✓ Connected successfully!")
            
            # Wait for welcome message
            welcome = await websocket.recv()
            print(f"✓ Received welcome: {welcome}")
            
            # Send test message
            test_message = {
                "type": "test",
                "data": {
                    "message": "Hello from test client!"
                }
            }
            
            await websocket.send(json.dumps(test_message))
            print("✓ Sent test message")
            
            # Receive response
            response = await websocket.recv()
            print(f"✓ Received response: {response}")
            
            print("🎉 WebSocket test completed successfully!")
            return True
            
    except Exception as e:
        print(f"✗ WebSocket test failed: {e}")
        return False

async def test_http():
    """Test HTTP endpoints."""
    import urllib.request
    import urllib.error
    
    try:
        # Test health endpoint
        with urllib.request.urlopen("http://localhost:8000/health") as response:
            data = response.read().decode()
            print(f"✓ Health endpoint response: {data}")
        
        # Test root endpoint
        with urllib.request.urlopen("http://localhost:8000/") as response:
            data = response.read().decode()
            print(f"✓ Root endpoint response: {data}")
        
        return True
    except Exception as e:
        print(f"✗ HTTP test failed: {e}")
        return False

async def main():
    print("Testing Debug Server")
    print("=" * 30)
    
    # Test HTTP first
    print("Testing HTTP endpoints...")
    if await test_http():
        print("✓ HTTP endpoints working")
    else:
        print("✗ HTTP endpoints failed")
        return 1
    
    print("\nTesting WebSocket...")
    if await test_websocket():
        print("✓ WebSocket working")
    else:
        print("✗ WebSocket failed")
        return 1
    
    print("\n🎉 All tests passed! The debug server is working correctly.")
    return 0

if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
