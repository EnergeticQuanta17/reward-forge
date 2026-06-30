#!/usr/bin/env python3
"""
Example client script for the RL Playground Backend.
Demonstrates how to interact with the WebSocket API.
"""

import asyncio
import json
import websockets
import logging
from typing import Dict, Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RLPlaygroundClient:
    """Client for interacting with RL Playground Backend."""
    
    def __init__(self, uri: str = "ws://localhost:8000/ws"):
        self.uri = uri
        self.websocket = None
        self.session_id = None
    
    async def connect(self):
        """Connect to the WebSocket server."""
        try:
            self.websocket = await websockets.connect(self.uri)
            logger.info(f"Connected to {self.uri}")
        except Exception as e:
            logger.error(f"Failed to connect: {e}")
            raise
    
    async def disconnect(self):
        """Disconnect from the WebSocket server."""
        if self.websocket:
            await self.websocket.close()
            logger.info("Disconnected from server")
    
    async def send_message(self, message_type: str, data: Dict[str, Any]):
        """Send a message to the server."""
        message = {
            "type": message_type,
            "data": data
        }
        await self.websocket.send(json.dumps(message))
    
    async def receive_message(self) -> Dict[str, Any]:
        """Receive a message from the server."""
        message = await self.websocket.recv()
        return json.loads(message)
    
    async def get_environments(self):
        """Get available environments."""
        await self.send_message("get_environments", {})
        response = await self.receive_message()
        return response
    
    async def get_algorithms(self):
        """Get available algorithms."""
        await self.send_message("get_algorithms", {})
        response = await self.receive_message()
        return response
    
    async def create_session(self, environment_id: str, algorithm_name: str, 
                           hyperparameters: Dict[str, Any], total_timesteps: int):
        """Create a training session."""
        await self.send_message("create_session", {
            "environment_id": environment_id,
            "algorithm_name": algorithm_name,
            "hyperparameters": hyperparameters,
            "total_timesteps": total_timesteps
        })
        response = await self.receive_message()
        
        if response["type"] == "session_created":
            self.session_id = response["data"]["session_id"]
            logger.info(f"Created session: {self.session_id}")
        
        return response
    
    async def start_training(self):
        """Start training for the current session."""
        if not self.session_id:
            raise ValueError("No session created")
        
        await self.send_message("start_training", {
            "session_id": self.session_id
        })
        response = await self.receive_message()
        return response
    
    async def stop_training(self):
        """Stop training for the current session."""
        if not self.session_id:
            raise ValueError("No session created")
        
        await self.send_message("stop_training", {
            "session_id": self.session_id
        })
        response = await self.receive_message()
        return response
    
    async def save_model(self, model_name: str):
        """Save the trained model."""
        if not self.session_id:
            raise ValueError("No session created")
        
        await self.send_message("save_model", {
            "session_id": self.session_id,
            "model_name": model_name
        })
        response = await self.receive_message()
        return response
    
    async def listen_for_updates(self, duration: int = 60):
        """Listen for training updates for specified duration."""
        logger.info(f"Listening for updates for {duration} seconds...")
        
        start_time = asyncio.get_event_loop().time()
        while (asyncio.get_event_loop().time() - start_time) < duration:
            try:
                # Wait for message with timeout
                message = await asyncio.wait_for(
                    self.receive_message(), timeout=1.0
                )
                
                message_type = message.get("type")
                data = message.get("data", {})
                
                if message_type == "training_progress":
                    step = data.get("step", 0)
                    progress = data.get("progress_percent", 0)
                    metrics = data.get("metrics", {})
                    logger.info(f"Progress: {progress:.1f}% | Step: {step} | Reward: {metrics.get('mean_reward', 0):.2f}")
                
                elif message_type == "episode_completed":
                    episode = data.get("episode", 0)
                    reward = data.get("reward", 0)
                    logger.info(f"Episode {episode} completed | Reward: {reward:.2f}")
                
                elif message_type == "training_completed":
                    logger.info("Training completed!")
                    final_metrics = data.get("final_metrics", {})
                    logger.info(f"Final metrics: {final_metrics}")
                    break
                
                elif message_type == "error":
                    logger.error(f"Error: {data.get('message', 'Unknown error')}")
                    break
                
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Error receiving message: {e}")
                break

async def run_example():
    """Run a complete training example."""
    client = RLPlaygroundClient()
    
    try:
        # Connect to server
        await client.connect()
        
        # Get available environments and algorithms
        logger.info("Getting available environments...")
        env_response = await client.get_environments()
        environments = env_response["data"]["available_environments"]
        logger.info(f"Available environments: {len(environments)}")
        
        logger.info("Getting available algorithms...")
        algo_response = await client.get_algorithms()
        algorithms = algo_response["data"]["algorithms"]
        logger.info(f"Available algorithms: {len(algorithms)}")
        
        # Choose first available environment and algorithm
        if not environments or not algorithms:
            logger.error("No environments or algorithms available")
            return
        
        env_id = environments[0]["id"]
        algo_name = algorithms[0]["name"]
        
        logger.info(f"Using environment: {env_id}")
        logger.info(f"Using algorithm: {algo_name}")
        
        # Create training session
        hyperparameters = {
            "learning_rate": 0.001,
            "batch_size": 32
        }
        
        logger.info("Creating training session...")
        session_response = await client.create_session(
            environment_id=env_id,
            algorithm_name=algo_name,
            hyperparameters=hyperparameters,
            total_timesteps=10000  # Short training for demo
        )
        
        if session_response["type"] != "session_created":
            logger.error(f"Failed to create session: {session_response}")
            return
        
        # Start training
        logger.info("Starting training...")
        start_response = await client.start_training()
        
        if start_response["type"] != "training_start_success":
            logger.error(f"Failed to start training: {start_response}")
            return
        
        # Listen for training updates
        await client.listen_for_updates(duration=120)  # Listen for 2 minutes
        
        # Save model
        logger.info("Saving model...")
        save_response = await client.save_model("example_model")
        
        if save_response["type"] == "model_saved":
            logger.info(f"Model saved: {save_response['data']['filepath']}")
        else:
            logger.error(f"Failed to save model: {save_response}")
    
    except Exception as e:
        logger.error(f"Example failed: {e}")
    
    finally:
        await client.disconnect()

async def interactive_mode():
    """Run in interactive mode for manual testing."""
    client = RLPlaygroundClient()
    
    try:
        await client.connect()
        logger.info("Connected! Available commands:")
        logger.info("1. envs - List environments")
        logger.info("2. algos - List algorithms")
        logger.info("3. create <env_id> <algo_name> - Create session")
        logger.info("4. start - Start training")
        logger.info("5. stop - Stop training")
        logger.info("6. save <model_name> - Save model")
        logger.info("7. quit - Exit")
        
        while True:
            try:
                command = input("\nEnter command: ").strip().split()
                
                if not command:
                    continue
                
                if command[0] == "quit":
                    break
                
                elif command[0] == "envs":
                    response = await client.get_environments()
                    envs = response["data"]["available_environments"]
                    for env in envs[:5]:  # Show first 5
                        print(f"  {env['id']} - {env['name']}")
                
                elif command[0] == "algos":
                    response = await client.get_algorithms()
                    algos = response["data"]["algorithms"]
                    for algo in algos:
                        print(f"  {algo['name']} - {algo['description']}")
                
                elif command[0] == "create" and len(command) == 3:
                    env_id, algo_name = command[1], command[2]
                    response = await client.create_session(
                        env_id, algo_name, {}, 10000
                    )
                    print(f"Response: {response['type']}")
                
                elif command[0] == "start":
                    response = await client.start_training()
                    print(f"Response: {response['type']}")
                    if response["type"] == "training_start_success":
                        asyncio.create_task(client.listen_for_updates(300))
                
                elif command[0] == "stop":
                    response = await client.stop_training()
                    print(f"Response: {response['type']}")
                
                elif command[0] == "save" and len(command) == 2:
                    model_name = command[1]
                    response = await client.save_model(model_name)
                    print(f"Response: {response['type']}")
                
                else:
                    print("Invalid command. Type 'quit' to exit.")
            
            except KeyboardInterrupt:
                break
            except Exception as e:
                logger.error(f"Command error: {e}")
    
    finally:
        await client.disconnect()

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "interactive":
        asyncio.run(interactive_mode())
    else:
        asyncio.run(run_example())
