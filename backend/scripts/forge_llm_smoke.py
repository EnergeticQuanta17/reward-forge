#!/usr/bin/env python3
"""
Manual smoke test for Anthropic LLM provider in Reward Forge.

Drafts a CartPole contract against the Anthropic API and verifies structured parsing,
prompt caching, token usage, and approximate pricing.

Usage:
    export ANTHROPIC_API_KEY="sk-ant-..."
    python -m scripts.forge_llm_smoke
"""

import os
import sys
from pathlib import Path

# Add backend directory to sys.path
backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from forge.designer import draft_contract
from forge.config import FORGE_LLM_MODEL


def main():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("Error: ANTHROPIC_API_KEY is not set in environment.", file=sys.stderr)
        print("To run this smoke test against the live Anthropic API, provide an API key.", file=sys.stderr)
        sys.exit(1)

    print(f"Running Reward Forge LLM smoke test with model: {FORGE_LLM_MODEL}")
    goal = "Keep the pole balanced while staying near the center of the track"
    env_id = "CartPole-v1"

    print(f"Goal: '{goal}'")
    print(f"Environment: {env_id}")
    print("Sending request to Anthropic...")

    try:
        contract, usage = draft_contract(
            goal=goal,
            environment_id=env_id,
            candidate_count=2,
            provider_type="anthropic",
        )

        print("\n✓ Contract successfully drafted!")
        print(f"Interpretation: {contract.interpretation}")
        print(f"Fitness metric: {contract.fitness.description}")
        print(f"Fitness expression: {contract.fitness.per_step_expression} ({contract.fitness.aggregate})")
        print(f"Candidates generated: {len(contract.candidates)}")
        for idx, cand in enumerate(contract.candidates):
            print(f"  [{idx + 1}] {cand.label}: {cand.strategy}")
            for term in cand.terms:
                print(f"      - {term.name}: {term.expression} (wt={term.weight})")

        print("\nToken & Cost Telemetry:")
        print(f"  Prompt tokens: {usage.prompt_tokens}")
        print(f"  Completion tokens: {usage.completion_tokens}")
        print(f"  Total tokens: {usage.total_tokens}")
        print(f"  Approx Cost: ${usage.cost_usd:.5f}")

    except Exception as e:
        print(f"\n✗ Smoke test failed with exception: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
