# RL Studio Claude Code Integration

Drive [RL Studio](https://github.com/your-repo/rl-studio)'s **Reward Forge** autonomously directly from your Claude Code terminal.

## Installation Options

### Option A: Install as Claude Code Plugin (Recommended)

From within your repository or Claude Code session:
```bash
claude plugin add ./integrations/claude-code
```

This automatically registers the `rl-studio` MCP server and the `/forge` skill.

### Option B: Direct MCP Server Setup (No Plugin)

You can connect Claude Code directly to the standalone MCP server:
```bash
claude mcp add rl-studio -- uv run --directory /ABSOLUTE/PATH/TO/rl-studio/integrations/mcp rl-studio-mcp
```

Verify connection:
```bash
/mcp
```

## How to Use

Once connected, simply talk to Claude in natural language:

> *"Use RL Studio to train CartPole to balance while staying near the center. Quick preset. Show me the contract before running."*

Or trigger the `/forge` skill:

> *"/forge Train Hopper to hop forward with high speed and upright posture."*

Claude Code will:
1. Initialize the Reward Forge run.
2. Design candidate reward functions matching the goal.
3. Show you the contract draft for approval.
4. Launch training in the background.
5. Review policy keyframes and generation metrics live as the policy trains.
6. Summarize the evaluated results with verified performance numbers and a link to your dashboard.
