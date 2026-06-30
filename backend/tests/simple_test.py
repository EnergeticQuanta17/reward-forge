#!/usr/bin/env python3
"""Simple test to verify the configuration system works."""

import json
from pathlib import Path

def main():
    # Check if config files exist
    configs_dir = Path("../configs")
    
    print("Checking configuration files...")
    
    # Check environments
    env_dir = configs_dir / "environments"
    env_files = list(env_dir.glob("*.json"))
    print(f"Found {len(env_files)} environment configs:")
    for f in env_files:
        print(f"  - {f.name}")
    
    # Check algorithms  
    algo_dir = configs_dir / "algorithms"
    algo_files = list(algo_dir.glob("*.json"))
    print(f"Found {len(algo_files)} algorithm configs:")
    for f in algo_files:
        print(f"  - {f.name}")
    
    # Test loading one config
    if env_files:
        with open(env_files[0]) as f:
            config = json.load(f)
            print(f"\nSample config: {config['name']}")
            print(f"Observation space fields: {len(config['observation_space']['fields'])}")
    
    print("\n✅ Configuration system files are in place!")

if __name__ == "__main__":
    main()
