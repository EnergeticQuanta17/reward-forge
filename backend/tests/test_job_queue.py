#!/usr/bin/env python3
"""
Job Queue System Test Script

This script tests the job queue functionality by creating test jobs,
monitoring their execution, and verifying the system works correctly.

Usage:
    python test_job_queue.py              # Run basic tests
    python test_job_queue.py --stress     # Run stress test with multiple jobs
    python test_job_queue.py --monitor    # Monitor queue status
"""

import requests
import json
import time
import argparse
import pytest
from datetime import datetime
from typing import List, Dict, Any

pytestmark = pytest.mark.skip(reason="Manual integration test script requiring live backend server")

# Configuration
BASE_URL = "http://localhost:8000"
JOBS_ENDPOINT = f"{BASE_URL}/api/jobs"
QUEUE_STATS_ENDPOINT = f"{BASE_URL}/api/queue/stats"


class Colors:
    """ANSI color codes for terminal output"""
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    END = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'


def print_header(text: str):
    """Print a formatted header"""
    print(f"\n{Colors.HEADER}{Colors.BOLD}{'=' * 70}{Colors.END}")
    print(f"{Colors.HEADER}{Colors.BOLD}{text:^70}{Colors.END}")
    print(f"{Colors.HEADER}{Colors.BOLD}{'=' * 70}{Colors.END}\n")


def print_success(text: str):
    """Print success message"""
    print(f"{Colors.GREEN}✓ {text}{Colors.END}")


def print_error(text: str):
    """Print error message"""
    print(f"{Colors.RED}✗ {text}{Colors.END}")


def print_info(text: str):
    """Print info message"""
    print(f"{Colors.CYAN}ℹ {text}{Colors.END}")


def print_warning(text: str):
    """Print warning message"""
    print(f"{Colors.YELLOW}⚠ {text}{Colors.END}")


def check_server_health() -> bool:
    """Check if the backend server is running"""
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=5)
        if response.status_code == 200:
            print_success("Backend server is running")
            return True
        else:
            print_error(f"Backend server returned status code {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print_error("Cannot connect to backend server. Is it running?")
        print_info("Start the server with: python main.py")
        return False
    except Exception as e:
        print_error(f"Error checking server health: {e}")
        return False


def create_test_job(name: str, environment: str = "CartPole-v1", algorithm: str = "PPO",
                   episodes: int = 10, priority: str = "normal") -> Dict[str, Any]:
    """Create a test job"""
    job_data = {
        "name": name,
        "environment": environment,
        "algorithm": algorithm,
        "episodes": episodes,
        "priority": priority,
        "hyperparameters": {}
    }

    try:
        response = requests.post(JOBS_ENDPOINT, json=job_data, timeout=10)
        if response.status_code == 200:
            job = response.json()
            print_success(f"Created job: {job['id']} - {name}")
            return job
        else:
            print_error(f"Failed to create job: {response.status_code} - {response.text}")
            return None
    except Exception as e:
        print_error(f"Error creating job: {e}")
        return None


def get_all_jobs() -> List[Dict[str, Any]]:
    """Get all jobs from the queue"""
    try:
        response = requests.get(JOBS_ENDPOINT, timeout=10)
        if response.status_code == 200:
            data = response.json()
            return data.get('jobs', [])
        else:
            print_error(f"Failed to get jobs: {response.status_code}")
            return []
    except Exception as e:
        print_error(f"Error getting jobs: {e}")
        return []


def get_job(job_id: str) -> Dict[str, Any]:
    """Get a specific job by ID"""
    try:
        response = requests.get(f"{JOBS_ENDPOINT}/{job_id}", timeout=10)
        if response.status_code == 200:
            return response.json()
        else:
            print_error(f"Failed to get job {job_id}: {response.status_code}")
            return None
    except Exception as e:
        print_error(f"Error getting job: {e}")
        return None


def get_queue_stats() -> Dict[str, Any]:
    """Get queue statistics"""
    try:
        response = requests.get(QUEUE_STATS_ENDPOINT, timeout=10)
        if response.status_code == 200:
            return response.json()
        else:
            print_error(f"Failed to get queue stats: {response.status_code}")
            return None
    except Exception as e:
        print_error(f"Error getting queue stats: {e}")
        return None


def delete_job(job_id: str) -> bool:
    """Delete a job"""
    try:
        response = requests.delete(f"{JOBS_ENDPOINT}/{job_id}", timeout=10)
        if response.status_code == 200:
            print_success(f"Deleted job: {job_id}")
            return True
        else:
            print_error(f"Failed to delete job: {response.status_code}")
            return False
    except Exception as e:
        print_error(f"Error deleting job: {e}")
        return False


def pause_job(job_id: str) -> bool:
    """Pause a running job"""
    try:
        response = requests.patch(f"{JOBS_ENDPOINT}/{job_id}", json={"action": "pause"}, timeout=10)
        if response.status_code == 200:
            print_success(f"Paused job: {job_id}")
            return True
        else:
            print_error(f"Failed to pause job: {response.status_code}")
            return False
    except Exception as e:
        print_error(f"Error pausing job: {e}")
        return False


def resume_job(job_id: str) -> bool:
    """Resume a paused job"""
    try:
        response = requests.patch(f"{JOBS_ENDPOINT}/{job_id}", json={"action": "resume"}, timeout=10)
        if response.status_code == 200:
            print_success(f"Resumed job: {job_id}")
            return True
        else:
            print_error(f"Failed to resume job: {response.status_code}")
            return False
    except Exception as e:
        print_error(f"Error resuming job: {e}")
        return False


def clear_completed_jobs() -> int:
    """Clear all completed jobs"""
    try:
        response = requests.post(f"{JOBS_ENDPOINT}/clear-completed", timeout=10)
        if response.status_code == 200:
            data = response.json()
            count = data.get('count', 0)
            print_success(f"Cleared {count} completed jobs")
            return count
        else:
            print_error(f"Failed to clear completed jobs: {response.status_code}")
            return 0
    except Exception as e:
        print_error(f"Error clearing completed jobs: {e}")
        return 0


def print_job_summary(job: Dict[str, Any]):
    """Print a summary of a job"""
    print(f"  {Colors.BOLD}ID:{Colors.END} {job['id']}")
    print(f"  {Colors.BOLD}Name:{Colors.END} {job['name']}")
    print(f"  {Colors.BOLD}Status:{Colors.END} {job['status']}")
    print(f"  {Colors.BOLD}Environment:{Colors.END} {job['environment']}")
    print(f"  {Colors.BOLD}Algorithm:{Colors.END} {job['algorithm']}")
    print(f"  {Colors.BOLD}Episodes:{Colors.END} {job['currentEpisode']}/{job['episodes']}")
    print(f"  {Colors.BOLD}Best Reward:{Colors.END} {job['bestReward']:.2f}")
    print(f"  {Colors.BOLD}Avg Reward:{Colors.END} {job['averageReward']:.2f}")
    print(f"  {Colors.BOLD}Time Elapsed:{Colors.END} {job['timeElapsed']}s")


def print_queue_stats(stats: Dict[str, Any]):
    """Print queue statistics"""
    print(f"  {Colors.BOLD}Total Jobs:{Colors.END} {stats['totalJobs']}")
    print(f"  {Colors.BOLD}Queued:{Colors.END} {stats['queuedJobs']} | ", end="")
    print(f"{Colors.BOLD}Running:{Colors.END} {stats['runningJobs']} | ", end="")
    print(f"{Colors.BOLD}Completed:{Colors.END} {stats['completedJobs']} | ", end="")
    print(f"{Colors.BOLD}Failed:{Colors.END} {stats['failedJobs']}")
    print(f"  {Colors.BOLD}Max Concurrent:{Colors.END} {stats['maxConcurrent']}")
    print(f"  {Colors.BOLD}CPU Usage:{Colors.END} {stats['cpuUsage']:.1f}%")
    print(f"  {Colors.BOLD}Memory Usage:{Colors.END} {stats['memoryUsageMB']:.1f} MB")


def test_basic_job_creation():
    """Test basic job creation and lifecycle"""
    print_header("Test 1: Basic Job Creation")

    # Create a simple test job
    job = create_test_job(
        name="Test CartPole Training",
        environment="CartPole-v1",
        algorithm="PPO",
        episodes=5,
        priority="normal"
    )

    if not job:
        print_error("Failed to create test job")
        return False

    job_id = job['id']
    print_info(f"Created job with ID: {job_id}")

    # Wait a moment and check job status
    time.sleep(2)
    updated_job = get_job(job_id)

    if updated_job:
        print_success("Job status retrieved successfully")
        print_job_summary(updated_job)
    else:
        print_error("Failed to retrieve job status")
        return False

    return True


def test_multiple_jobs():
    """Test creating multiple jobs with different priorities"""
    print_header("Test 2: Multiple Jobs with Priorities")

    jobs = []

    # Create high priority job
    job1 = create_test_job(
        name="High Priority - LunarLander",
        environment="LunarLander-v2",
        algorithm="PPO",
        episodes=10,
        priority="high"
    )
    if job1:
        jobs.append(job1)

    # Create normal priority jobs
    for i in range(2):
        job = create_test_job(
            name=f"Normal Priority - CartPole {i+1}",
            environment="CartPole-v1",
            algorithm="A2C",
            episodes=5,
            priority="normal"
        )
        if job:
            jobs.append(job)

    # Create low priority job
    job4 = create_test_job(
        name="Low Priority - Acrobot",
        environment="Acrobot-v1",
        algorithm="DQN",
        episodes=8,
        priority="low"
    )
    if job4:
        jobs.append(job4)

    print_success(f"Created {len(jobs)} jobs")

    # Get queue stats
    time.sleep(1)
    stats = get_queue_stats()
    if stats:
        print_info("Queue Statistics:")
        print_queue_stats(stats)

    return True


def test_job_monitoring():
    """Monitor job execution in real-time"""
    print_header("Test 3: Job Monitoring")

    # Create a test job
    job = create_test_job(
        name="Monitored Training",
        environment="CartPole-v1",
        algorithm="PPO",
        episodes=20,
        priority="high"
    )

    if not job:
        return False

    job_id = job['id']
    print_info(f"Monitoring job {job_id}...")
    print_info("Press Ctrl+C to stop monitoring")

    try:
        while True:
            updated_job = get_job(job_id)
            if updated_job:
                status = updated_job['status']
                episode = updated_job['currentEpisode']
                total = updated_job['episodes']
                avg_reward = updated_job['averageReward']
                best_reward = updated_job['bestReward']

                # Clear line and print status
                print(f"\r{Colors.CYAN}Status: {status} | Episode: {episode}/{total} | "
                      f"Avg Reward: {avg_reward:.2f} | Best: {best_reward:.2f}{Colors.END}", end="")

                if status in ['completed', 'failed', 'stopped']:
                    print()  # New line
                    print_info(f"Job finished with status: {status}")
                    break

            time.sleep(2)

    except KeyboardInterrupt:
        print()
        print_warning("Monitoring stopped by user")

    return True


def stress_test():
    """Create many jobs to stress test the queue"""
    print_header("Stress Test: Creating 10 Jobs")

    environments = ["CartPole-v1", "Acrobot-v1", "MountainCar-v0"]
    algorithms = ["PPO", "A2C", "DQN"]
    priorities = ["high", "normal", "low"]

    jobs = []
    for i in range(10):
        env = environments[i % len(environments)]
        algo = algorithms[i % len(algorithms)]
        priority = priorities[i % len(priorities)]

        job = create_test_job(
            name=f"Stress Test Job {i+1}",
            environment=env,
            algorithm=algo,
            episodes=5,
            priority=priority
        )

        if job:
            jobs.append(job)

        time.sleep(0.5)  # Small delay between creations

    print_success(f"Created {len(jobs)} test jobs")

    # Show queue stats
    time.sleep(2)
    stats = get_queue_stats()
    if stats:
        print_info("Queue Statistics:")
        print_queue_stats(stats)

    return True


def monitor_queue():
    """Continuously monitor queue status"""
    print_header("Queue Monitoring Mode")
    print_info("Press Ctrl+C to stop monitoring")
    print()

    try:
        while True:
            # Clear screen (works on Unix-like systems)
            print("\033[2J\033[H", end="")

            print_header(f"Queue Status - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

            # Get and display stats
            stats = get_queue_stats()
            if stats:
                print_queue_stats(stats)

            # Get and display jobs
            jobs = get_all_jobs()
            if jobs:
                print(f"\n{Colors.BOLD}Active Jobs:{Colors.END}")
                for job in jobs[:10]:  # Show first 10 jobs
                    status_color = {
                        'queued': Colors.YELLOW,
                        'running': Colors.CYAN,
                        'completed': Colors.GREEN,
                        'failed': Colors.RED,
                        'paused': Colors.YELLOW
                    }.get(job['status'], Colors.END)

                    print(f"  {status_color}[{job['status'].upper()}]{Colors.END} "
                          f"{job['name']} - Episode {job['currentEpisode']}/{job['episodes']}")

                if len(jobs) > 10:
                    print(f"  ... and {len(jobs) - 10} more jobs")

            time.sleep(2)

    except KeyboardInterrupt:
        print()
        print_warning("Monitoring stopped by user")


def cleanup_all_jobs():
    """Delete all jobs from the queue"""
    print_header("Cleanup: Removing All Jobs")

    jobs = get_all_jobs()
    if not jobs:
        print_info("No jobs to clean up")
        return

    print_warning(f"Found {len(jobs)} jobs. Deleting...")

    for job in jobs:
        delete_job(job['id'])

    # Also clear completed jobs
    clear_completed_jobs()

    print_success("Cleanup complete")


def main():
    """Main test runner"""
    parser = argparse.ArgumentParser(description="Test the Job Queue System")
    parser.add_argument("--stress", action="store_true", help="Run stress test")
    parser.add_argument("--monitor", action="store_true", help="Monitor queue status")
    parser.add_argument("--cleanup", action="store_true", help="Clean up all jobs")
    args = parser.parse_args()

    print_header("Job Queue System Test Suite")

    # Check server health
    if not check_server_health():
        return

    try:
        if args.cleanup:
            cleanup_all_jobs()
        elif args.monitor:
            monitor_queue()
        elif args.stress:
            stress_test()
        else:
            # Run all basic tests
            test_basic_job_creation()
            time.sleep(2)
            test_multiple_jobs()
            time.sleep(2)

            # Ask if user wants to monitor
            print_info("\nWould you like to monitor job execution? (y/n)")
            response = input().strip().lower()
            if response == 'y':
                test_job_monitoring()

        print_header("Test Suite Complete")

    except KeyboardInterrupt:
        print()
        print_warning("Tests interrupted by user")


def test_job_models_roundtrip():
    """Test round-trip serialization of Job and CreateJobRequest with Forge fields."""
    from jobs.models import Job, CreateJobRequest

    req = CreateJobRequest(
        name="Forge Candidate Test",
        environment="CartPole-v1",
        algorithm="PPO",
        episodes=10,
        rewardPolicyId="pol_12345",
        totalTimesteps=5000,
        seed=42,
        tags={"forge_id": "fg_1", "candidate_id": "c_1", "role": "search"},
    )
    job = req.to_job("test_job_1")
    assert job.rewardPolicyId == "pol_12345"
    assert job.totalTimesteps == 5000
    assert job.seed == 42
    assert job.tags == {"forge_id": "fg_1", "candidate_id": "c_1", "role": "search"}

    job_dict = job.to_dict()
    assert job_dict["rewardPolicyId"] == "pol_12345"
    assert job_dict["totalTimesteps"] == 5000
    assert job_dict["seed"] == 42
    assert job_dict["tags"]["role"] == "search"

    rehydrated = Job.from_dict(job_dict)
    assert rehydrated.rewardPolicyId == "pol_12345"
    assert rehydrated.totalTimesteps == 5000
    assert rehydrated.seed == 42
    assert rehydrated.tags == job.tags


def test_job_models_backward_compatibility():
    """Test deserialization of legacy payloads missing new Forge fields."""
    from jobs.models import Job, CreateJobRequest

    old_req_dict = {
        "name": "Legacy Job",
        "environment": "CartPole-v1",
        "algorithm": "PPO",
        "episodes": 20,
    }
    req = CreateJobRequest.from_dict(old_req_dict)
    assert req.rewardPolicyId is None
    assert req.totalTimesteps is None
    assert req.seed is None
    assert req.tags == {}

    old_job_dict = {
        "id": "job_old",
        "name": "Legacy Job",
        "environment": "CartPole-v1",
        "algorithm": "PPO",
        "episodes": 20,
        "priority": "normal",
        "status": "queued",
        "createdAt": "2026-03-26T00:00:00",
    }
    job = Job.from_dict(old_job_dict)
    assert job.rewardPolicyId is None
    assert job.totalTimesteps is None
    assert job.seed is None
    assert job.tags == {}


if __name__ == "__main__":
    main()
